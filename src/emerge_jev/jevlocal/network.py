import contextlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from ..io import read_json, write_json
from .schema import validate_prediction

FORMAT = "emerge_jev.local.v1"


def default_model_path():
    if os.environ.get("EMERGE_JEV_MODEL_PATH"):
        return os.environ["EMERGE_JEV_MODEL_PATH"]
    root = Path(__file__).resolve().parents[3]
    config = root/"configs/network-base.json"
    if config.is_file():
        return read_json(config)["model_path"]
    return str(root/"checkpoints/Qwen3-1.7B")


@dataclass
class NetworkConfig:
    model_path: str = field(default_factory=default_model_path)
    checkpoint: str | None = None
    mode: str = "direct"
    readout: str = "single"
    rationales: int = 4
    max_new_tokens: int = 128
    max_context_tokens: int = 4096
    device: str = "cpu"
    dtype: str = "float32"

    def __post_init__(self):
        if self.mode not in ("direct", "rationale") or self.readout not in ("single", "mixture"):
            raise ValueError("invalid network mode/readout")
        if self.mode == "direct" and self.readout != "single":
            raise ValueError("direct mode requires single readout")
        if self.rationales < 1 or self.max_new_tokens < 1 or self.max_context_tokens < 16:
            raise ValueError("invalid token/sample budgets")
        if self.dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError("unsupported dtype")


@dataclass
class Rationale:
    prompt: list[int]
    sampled: list[int]
    forced_marker: list[int]


def encode_decision(decision, tokenizer, config, model_limit, *, compact_history=False):
    active = [i for i, candidate in enumerate(decision.candidates) if candidate.legal]
    options = "\n".join(f"{chr(65 + j)}. {decision.candidates[i].description}" for j, i in enumerate(active))
    ending = ("Answer with the option label only." if config.mode == "direct" else
              "Reason briefly, then end with a newline and Answer:")
    def encode_state(state):
        user = f"STATE:\n{json.dumps(state, ensure_ascii=False, sort_keys=True)}\nQUESTION: {decision.question}\nOPTIONS:\n{options}\n{ending}"
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": "Choose among the supplied legal options using only observable evidence."},
             {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer.encode(prompt, add_special_tokens=False)

    ids = encode_state(decision.state)
    reserve = len(tokenizer.encode("\nAnswer:", add_special_tokens=False))
    if config.mode == "rationale":
        reserve += config.max_new_tokens
    limit = min(config.max_context_tokens, model_limit)
    if len(ids) + reserve > limit and compact_history:
        history = list(decision.state.get("recent_history", []))
        for index, feedback in enumerate(history):
            # Keep action and outcome metadata and shed verbose tool output oldest first.
            if isinstance(feedback, dict) and "result" in feedback:
                history[index] = {key: value for key, value in feedback.items() if key != "result"}
                ids = encode_state({**decision.state, "recent_history": history})
                if len(ids) + reserve <= limit:
                    break
    if len(ids) + reserve > limit:
        raise ValueError(f"input plus reserved output exceeds context limit {limit}")
    return ids, active


class JevNetwork:
    def __init__(self, config: NetworkConfig):
        self.config = config
        path = Path(config.checkpoint or config.model_path).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"local HF model directory not found: {path}")
        self.metadata = read_json(path / "jevlocal.json") if (path / "jevlocal.json").exists() else {}
        if config.checkpoint and self.metadata.get("format") != FORMAT:
            raise ValueError("checkpoint has missing/incompatible jevlocal.json")
        if self.metadata and self.metadata["mode"] != config.mode:
            raise ValueError("checkpoint direct/rationale mode mismatch")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, torch_dtype=getattr(torch, config.dtype),
            attn_implementation="eager").to(config.device)
        if not hasattr(self.model, "model") or not hasattr(self.model, "lm_head"):
            raise ValueError("this implementation needs a Qwen-style .model/.lm_head backbone")
        self.model.eval()
        self.model.config.use_cache = False
        self.label_ids = []
        for label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            ids = self.tokenizer.encode(" " + label, add_special_tokens=False)
            if len(ids) != 1 or ids[0] in self.label_ids:
                raise ValueError("A..Z must be distinct single tokens with leading spaces")
            self.label_ids.append(ids[0])
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.temperature = float(self.metadata.get("temperature", 1.0))
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("invalid saved temperature")
        if self.metadata.get("calibration_protocol") not in (None, self.protocol()):
            raise ValueError("calibrated checkpoint inference protocol changed; recalibrate")

    def protocol(self):
        c = self.config
        return {"mode": c.mode, "readout": c.readout,
                "rationales": c.rationales if c.readout == "mixture" else 1,
                "max_new_tokens": c.max_new_tokens if c.mode == "rationale" else 0,
                "max_context_tokens": c.max_context_tokens, "dtype": c.dtype,
                "device_type": torch.device(c.device).type,
                "compute_dtype": "bfloat16" if c.device.startswith("cuda") and c.dtype == "float32" else c.dtype}

    def autocast(self):
        if self.config.device.startswith("cuda") and self.config.dtype == "float32":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def checkpoint_decoder_layers(self):
        backbone = self.model.model
        modules = (backbone, *backbone.layers)
        training_modes = [module.training for module in modules]
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            # Transformers gates checkpointing on training mode. Keep each
            # layer's submodules in eval mode to preserve the training objective.
            for module in modules:
                module.training = True
            yield
        finally:
            for module, training in zip(modules, training_modes):
                module.training = training
            self.model.gradient_checkpointing_disable()

    def encode(self, decision, *, compact_history=False):
        return encode_decision(decision, self.tokenizer, self.config,
                               getattr(self.model.config, "max_position_embeddings", 10**9),
                               compact_history=compact_history)

    @torch.no_grad()
    def sample(self, decision, *, count=None, compact_history=False):
        prompt, active = self.encode(decision, compact_history=compact_history)
        marker = self.tokenizer.encode("\nAnswer:", add_special_tokens=False)
        if self.config.mode == "direct":
            return [Rationale(prompt, [], marker)], active
        count = self.config.rationales if count is None else count
        tokenizer = self.tokenizer
        start = len(prompt)

        class StopAtAnswer(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return tokenizer.decode(input_ids[0, start:], skip_special_tokens=False).rstrip().endswith("Answer:")

        groups = []
        for _ in range(count):
            ids = torch.tensor([prompt], device=self.config.device)
            with self.autocast():
                output = self.model.generate(
                    ids, attention_mask=torch.ones_like(ids), do_sample=True,
                    temperature=1.0, top_p=1.0, top_k=0,
                    max_new_tokens=self.config.max_new_tokens, use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([StopAtAnswer()]))
            sampled = output[0, start:].tolist()
            natural = tokenizer.decode(sampled, skip_special_tokens=False).rstrip().endswith("Answer:")
            groups.append(Rationale(prompt, sampled, [] if natural else marker))
        return groups, active

    def forward(self, groups, k, *, need_logp=True, checkpoint_backbone=False,
                return_log_probs=False):
        from torch.utils.checkpoint import checkpoint

        us, logps = [], []
        for group in groups:
            tokens = group.prompt + group.sampled + group.forced_marker
            ids = torch.tensor([tokens], device=self.config.device)
            with self.autocast():
                inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
                if checkpoint_backbone and torch.is_grad_enabled():
                    with self.checkpoint_decoder_layers():
                        output = self.model.model(**inputs)
                else:
                    output = self.model.model(**inputs)
                hidden = output.last_hidden_state[0]
                logits = self.model.lm_head(hidden[-1])[self.label_ids[:k]].float()
                us.append(logits.log_softmax(-1) if return_log_probs else logits.softmax(-1))
                logp = hidden.sum() * 0
                if need_logp and group.sampled:
                    # Score only sampled tokens, including sampled EOS/marker. Never score the forced suffix.
                    offset = len(group.prompt) - 1
                    for start in range(0, len(group.sampled), 128):
                        h = hidden[offset+start:offset+start+128][:len(group.sampled)-start]
                        target = ids[0, offset+start+1:offset+start+1+len(h)]

                        def token_loss(hs, ys):
                            return -F.cross_entropy(self.model.lm_head(hs).float(), ys, reduction="sum")

                        if torch.is_grad_enabled():
                            logp = logp + checkpoint(token_loss, h, target, use_reentrant=False)
                        else:
                            logp = logp + token_loss(h, target)
            logps.append(logp)
        return torch.stack(us), torch.stack(logps)

    @torch.no_grad()
    def predict(self, decision, *, apply_temperature=True):
        started = time.perf_counter()
        count = self.config.rationales if self.config.readout == "mixture" else 1
        # Plus and Pro use the same bounded tool history as LIBERO, including verbose localization results.
        compact_history = (isinstance(decision.state, dict)
                           and decision.state.get("benchmark") in ("libero", "libero-plus", "libero-pro"))
        groups, active = self.sample(decision, count=count, compact_history=compact_history)
        u, _ = self.forward(groups, len(active), need_logp=False)
        p = u.mean(0)
        if apply_temperature:
            p = (p.clamp_min(1e-30).log() / self.temperature).softmax(-1)
        probabilities = {c.id: 0.0 for c in decision.candidates}
        probabilities.update({decision.candidates[i].id: float(p[j]) for j,i in enumerate(active)})
        result = {"choice": max(probabilities, key=probabilities.__getitem__), "probabilities": probabilities,
                  "latency_s": time.perf_counter()-started, "rationale_tokens": sum(len(g.sampled) for g in groups),
                  "forced_marker_rate": sum(bool(g.forced_marker) for g in groups)/len(groups) if self.config.mode == "rationale" else 0,
                  "protocol": self.protocol(), "temperature": self.temperature,
                  "model": str(Path(self.config.checkpoint or self.config.model_path).resolve()), "format": FORMAT}
        return validate_prediction(decision, result)

    def save(self, path, **metadata):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
        value = {**self.metadata, **metadata, "format": FORMAT, "mode": self.config.mode,
                 "temperature": self.temperature, "network": asdict(self.config)}
        write_json(path / "jevlocal.json", value)
