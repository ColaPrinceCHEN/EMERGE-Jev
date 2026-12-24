from contextlib import nullcontext
import copy
import json
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from ..io import file_hash, read_json, write_json
from .data import assert_disjoint, read_rows
from .metrics import decision_metrics, metrics
from .network import JevNetwork, NetworkConfig
from .objectives import proper_score, rlcd_loss
from .schema import Decision, target_values
from .stream import DecisionStream, PlannedSplits


@dataclass
class TrainingConfig:
    train: str
    dev: str
    out: str
    network: NetworkConfig = field(default_factory=NetworkConfig)
    mode: str = "sft"
    steps: int = 400
    batch_size: int = 4
    learning_rate: float = 1e-5
    grad_clip: float = 1.0
    seed: int = 42
    sf_coef: float = .3
    kl_beta: float = .04
    diversity_weight: float = 0.0
    eval_every: int = 100
    save_every: int = 100
    eval_limit: int = 128
    checkpoint_backbone: bool = False
    resume: str | None = None
    stream_passes: int | None = None
    stream_step_limit: int | None = None
    stream_manifest: str | None = None
    stream_wait_seconds: int = 300
    keep_stream_checkpoints: int | None = None
    weighted_sampling: bool = False
    stage1_ce_weight: float = 0.0
    stage1_skill_ce_weight: float = 0.0

    def ce_weight(self, node):
        return self.stage1_ce_weight + (self.stage1_skill_ce_weight if node == "skill_selection" else 0.0)

    def __post_init__(self):
        if isinstance(self.network, dict):
            self.network = NetworkConfig(**self.network)
        if self.mode not in ("sft", "stage1", "rlcd"):
            raise ValueError("invalid training mode")
        if self.network.dtype != "float32":
            raise ValueError("full-parameter training requires float32 master parameters")
        if min(self.steps, self.batch_size, self.eval_every, self.save_every, self.eval_limit) < 1:
            raise ValueError("training budgets must be positive")
        if self.stream_manifest and self.stream_passes is None:
            raise ValueError("a split manifest requires streaming training")
        if self.stream_step_limit is not None and (self.stream_passes is None or self.stream_step_limit < 1):
            raise ValueError("step limit requires a stream and a positive absolute step")
        if self.stream_wait_seconds < 1 or (self.stream_passes is not None and self.stream_passes < 1):
            raise ValueError("stream passes and wait time must be positive")
        if self.keep_stream_checkpoints is not None and (self.stream_passes is None or self.keep_stream_checkpoints < 1):
            raise ValueError("retaining a fixed number of checkpoints requires a positive count in streaming mode")
        if self.weighted_sampling and self.stream_passes is not None:
            raise ValueError("weighted sampling requires a fixed training dataset")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0 or self.grad_clip <= 0:
            raise ValueError("invalid learning rate or gradient clip")
        if self.mode in ("stage1", "rlcd") and self.network.mode != "rationale":
            raise ValueError("stage1/rlcd require rationale mode")
        for field in ("stage1_ce_weight", "stage1_skill_ce_weight"):
            weight = getattr(self, field)
            if not math.isfinite(weight) or weight < 0 or (weight and self.mode != "stage1"):
                raise ValueError(f"{field} requires Stage 1 and a nonnegative finite value")
        if self.mode == "rlcd":
            if self.network.rationales < 2 or self.sf_coef <= 0 or not (self.network.checkpoint or self.resume):
                raise ValueError("RLCD requires a stage1 checkpoint/resume, M>=2 and sf_coef>0")
        if not 0 <= self.diversity_weight <= 1 or self.kl_beta < 0:
            raise ValueError("invalid objective coefficients")
        if self.diversity_weight and (self.network.rationales < 3 or self.network.readout != "mixture"):
            raise ValueError("mixture training requires M>=3 and mixture deployment")
        if not self.diversity_weight and self.network.readout != "single":
            raise ValueError("single objective requires single readout")


def evaluate_network(net, rows):
    samples, forced, tokens = [], [], []
    probabilities, targets, nodes = [], [], {}
    for row in rows:
        d = Decision.from_dict(row)
        prediction = net.predict(d)
        p = prediction["probabilities"]
        if "forced_marker_rate" in prediction:
            forced.append(prediction["forced_marker_rate"])
        if "rationale_tokens" in prediction:
            tokens.append(prediction["rationale_tokens"])
        samples.append((row, p))
        ps = [p[c.id] for c in d.candidates if c.legal]
        q = target_values(row, d)
        probabilities.append(ps)
        targets.append(q)
        group = nodes.setdefault(row["node"], ([], []))
        group[0].append(ps)
        group[1].append(q)
    return {**metrics(probabilities, targets), "decisions": decision_metrics(samples),
            "mean_confidence": sum(map(max, probabilities)) / len(samples),
            "forced_marker_rate": sum(forced) / len(forced) if forced else None,
            "mean_rationale_tokens": sum(tokens) / len(tokens) if tokens else None,
            "by_node": {k: metrics(*v) for k,v in nodes.items()}}


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}


def _sum_gradients(model, device):
    parameters = [p for p in model.parameters() if p.requires_grad]
    used = torch.tensor([p.grad is not None for p in parameters], dtype=torch.int32, device=device)
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    for parameter, has_grad in zip(parameters, used.tolist()):
        if has_grad:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            dist.all_reduce(parameter.grad)


def fit(config, *, distributed=False, resume_on_single_gpu=False):
    if resume_on_single_gpu and (distributed or not config.resume):
        raise ValueError("--resume-on-single-gpu requires a resume checkpoint and one worker")
    if not distributed:
        return _fit(config, rank=0, world_size=1, device=config.network.device,
                    resume_on_single_gpu=resume_on_single_gpu)

    world_size = int(os.environ["WORLD_SIZE"])
    if not 1 < world_size <= config.batch_size:
        raise ValueError("distributed training needs at least one example per worker in the global batch")
    device = torch.device(config.network.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        if config.stream_passes is not None:
            dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=2))
        else:
            dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    try:
        return _fit(config, rank=dist.get_rank(), world_size=world_size, device=str(device))
    finally:
        dist.destroy_process_group()


def _initial_state_key(row):
    identity = row.get("initial_state_id")
    state = row.get("state")
    if identity and isinstance(state, dict):
        return state.get("suite"), state.get("task_id"), identity
    return None


def _fit(config, *, rank, world_size, device, resume_on_single_gpu=False):
    plan = PlannedSplits(config.stream_manifest) if config.stream_manifest else None
    dev = [] if plan else read_rows(config.dev)
    dev_ids = {r["uid"] for r in dev}
    dev_episodes = {r["episode_id"] for r in dev}
    dev_states = {_initial_state_key(r) for r in dev} - {None}
    stream = DecisionStream(config.train) if config.stream_passes is not None else None
    if stream is None:
        train = read_rows(config.train)
        assert_disjoint(train, dev)
        train_identity = file_hash(config.train)
        trained_episodes = {r["episode_id"] for r in train}
    else:
        train_identity = stream.identity
        trained_episodes = set()
    hashes = {"train": train_identity}
    if plan:
        hashes["split_manifest"] = plan.identity
    else:
        hashes["dev"] = file_hash(config.dev)
    weights = None
    if config.weighted_sampling:
        weights = [float(row["sample_weight"]) for row in train]
        if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
            raise ValueError("sample weights must be finite and positive")
    out = Path(config.out)
    if rank == 0 and out.exists():
        raise FileExistsError(f"training output must be a new directory: {out}")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    saved = None
    net_cfg = copy.deepcopy(config.network)
    net_cfg.device = device
    if config.resume:
        # Training state files are local, self-produced PyTorch artifacts.
        saved = torch.load(Path(config.resume)/"training.pt", map_location="cpu", weights_only=False)
        ignored = {"out", "steps", "resume", "stream_step_limit"}
        current, previous = asdict(config), dict(saved["config"])
        previous.setdefault("checkpoint_backbone", False)
        previous.setdefault("stream_passes", None)
        previous.setdefault("stream_manifest", None)
        previous.setdefault("stream_wait_seconds", 300)
        previous.setdefault("keep_stream_checkpoints", None)
        previous.setdefault("weighted_sampling", False)
        previous.setdefault("stage1_ce_weight", 0.0)
        previous.setdefault("stage1_skill_ce_weight", 0.0)
        if {k:v for k,v in current.items() if k not in ignored} != {k:v for k,v in previous.items() if k not in ignored}:
            raise ValueError("resume permits changing only out, steps, resume")
        if saved["hashes"] != hashes or (stream is None and config.steps <= saved["step"]):
            raise ValueError("resume data changed or total steps did not increase")
        saved_world_size = saved.get("world_size", 1)
        if saved_world_size != world_size and not (
                resume_on_single_gpu and saved_world_size > 1 and world_size == 1):
            raise ValueError("resume must use the same worker count, or opt in to a single worker")
        net_cfg.checkpoint = config.resume
        if stream is not None:
            trained_episodes.update(saved["stream_episodes"])
    net = JevNetwork(net_cfg)
    if net.metadata.get("calibration_protocol"):
        raise ValueError("start training from an uncalibrated checkpoint")
    anchor = None
    if config.mode == "rlcd" and config.kl_beta:
        anchor = copy.deepcopy(net)
        anchor.model.requires_grad_(False)
    optimizer = torch.optim.AdamW(net.model.parameters(), lr=config.learning_rate)
    start = 0
    cuda = device.startswith("cuda")
    if world_size > 1:
        # Load identical weights first, then give each worker its own sampling stream.
        torch.manual_seed(config.seed + rank)
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for key,value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        if anchor:
            anchor.model.load_state_dict(saved["anchor"])
        rng.setstate(saved["python_rng"])
        # The optimizer and weights were synchronized across ranks. A single
        # worker can reuse rank 0's stream, with a different sample draw order.
        rng_state = saved["worker_rng"][rank] if saved_world_size > 1 else saved
        torch.set_rng_state(rng_state["torch_rng"])
        if cuda:
            torch.cuda.set_rng_state(rng_state["cuda_rng"], device=device)
        start = saved["step"]
    if rank == 0:
        out.mkdir(parents=True)
        write_json(out/"config.json", asdict(config))
    if world_size > 1:
        dist.barrier()
    intermediates = []

    def save(step, name):
        rng_state = {"torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None}
        worker_state = {}
        if world_size > 1:
            worker_rng = [None] * world_size
            dist.all_gather_object(worker_rng, rng_state)
            worker_state = {"world_size": world_size, "worker_rng": worker_rng}
        if rank != 0:
            return
        target = out / name
        with TemporaryDirectory(prefix=".checkpoint-", dir=out) as temporary:
            path = Path(temporary) / name
            net.save(path, training_mode=config.mode, step=step, hashes=hashes,
                     train_episodes=sorted(trained_episodes),
                     gradient_estimator={"sf_coef": config.sf_coef if config.mode == "rlcd" else 0,
                                         "diversity_weight": config.diversity_weight,
                                         "stage1_ce_weight": config.stage1_ce_weight,
                                         "stage1_skill_ce_weight": config.stage1_skill_ce_weight})
            torch.save({"config": asdict(config), "step": step, "hashes": hashes,
                        "optimizer": optimizer.state_dict(), "anchor": _cpu_state(anchor.model) if anchor else None,
                        "python_rng": rng.getstate(), "stream_episodes": sorted(trained_episodes) if stream else None,
                        **rng_state, **worker_state},
                       path / "training.pt")
            path.rename(target)
        # A capped segment's final save replaces its own rolling recovery copy.
        # The list only contains paths created by this invocation.
        if config.keep_stream_checkpoints is not None and (name.startswith("checkpoint-")
                                                           or config.stream_step_limit is not None):
            intermediates.append(target)
            if len(intermediates) > config.keep_stream_checkpoints:
                shutil.rmtree(intermediates.pop(0))

    final_stream_step = None
    with ((out/"updates.jsonl").open("x", encoding="utf-8") if rank == 0 else nullcontext()) as log:
        last_step = start
        steps = count(start + 1) if stream else range(start + 1, config.steps + 1)
        for step in steps:
            if config.stream_step_limit and step > config.stream_step_limit:
                break
            if stream:
                batch = stream.batch(step, config.batch_size, config.stream_passes,
                                     config.seed, config.stream_wait_seconds)
                if batch is None:
                    break
                if plan:
                    plan.check("train", batch)
                if any(r["uid"] in dev_ids or r["episode_id"] in dev_episodes
                       or _initial_state_key(r) in dev_states for r in batch):
                    raise ValueError("streaming training data overlaps frozen validation data")
                trained_episodes.update(r["episode_id"] for r in batch)
            elif weights is not None:
                batch = rng.choices(train, weights=weights, k=config.batch_size)
            else:
                # Every worker draws the same global batch and processes a distinct slice.
                batch = [rng.choice(train) for _ in range(config.batch_size)]
            optimizer.zero_grad(set_to_none=True)
            loss_total, score_total = 0.0, 0.0
            for row in batch[rank::world_size]:
                decision = Decision.from_dict(row)
                groups, active = net.sample(decision)
                ce_weight = config.ce_weight(row["node"])
                use_log_probs = config.mode == "sft" or ce_weight > 0
                u, logp = net.forward(groups, len(active), need_logp=config.mode == "rlcd",
                                      checkpoint_backbone=config.checkpoint_backbone,
                                      return_log_probs=use_log_probs)
                target = torch.tensor(target_values(row, decision), device=u.device, dtype=u.dtype)
                if use_log_probs:
                    # Compute directly from log-softmax so saturated wrong choices retain a gradient.
                    cross_entropy = -(target * u).sum(-1).mean()
                    u = u.exp()
                if config.mode == "sft":
                    loss = cross_entropy
                else:
                    reference = None
                    if anchor:
                        with torch.no_grad():
                            _, reference = anchor.forward(groups, len(active), need_logp=True)
                    loss = rlcd_loss(u, logp, target, reference_logp=reference,
                                     kl_beta=config.kl_beta if anchor else 0,
                                     sf_coef=config.sf_coef if config.mode == "rlcd" else 0,
                                     diversity_weight=config.diversity_weight)
                    if ce_weight:
                        loss = loss + ce_weight * cross_entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite loss")
                (loss/config.batch_size).backward()
                loss_total += float(loss.detach()) / config.batch_size
                score_total += float(proper_score(u, target).mean().detach()) / config.batch_size
            if world_size > 1:
                # Each backward has already divided by the global batch size.
                _sum_gradients(net.model, device)
                totals = torch.tensor([loss_total, score_total], dtype=torch.float64, device=device)
                dist.all_reduce(totals)
                loss_total, score_total = totals.tolist()
            grad = torch.nn.utils.clip_grad_norm_(net.model.parameters(), config.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            if rank == 0:
                record = {"step": step, "surrogate_loss": loss_total, "proper_score": score_total, "grad_norm": float(grad)}
                if plan and final_stream_step is None:
                    length, sealed = stream.status()
                    if sealed:
                        final_stream_step = math.ceil(length / config.batch_size) * config.stream_passes
                if step % config.eval_every == 0 or step in (config.stream_step_limit, final_stream_step):
                    if plan:
                        record["validation_status"], dev = plan.validation(config.dev, config.eval_limit)
                    if dev:
                        record["dev"] = evaluate_network(net, dev[:config.eval_limit])
                        record["validation_loss"] = record["dev"]["nll"]
                log.write(json.dumps(record, allow_nan=False)+"\n")
                log.flush()
            if step % config.save_every == 0 and step != config.stream_step_limit:
                save(step, f"checkpoint-{step:06d}")
            last_step = step
        if last_step == start:
            raise ValueError("no remaining training steps in this run")
        save(last_step, "checkpoint")
    if rank == 0:
        return {"checkpoint": str(out/"checkpoint"), "steps": last_step}


def calibrate(net, rows, out, *, split):
    if split not in ("dev", "calibration"):
        raise ValueError("temperature fitting requires a dev/calibration split")
    if set(net.metadata.get("train_episodes", [])) & {r["episode_id"] for r in rows}:
        raise ValueError("calibration episodes overlap training episodes")
    cached, targets = [], []
    for row in rows:
        d = Decision.from_dict(row)
        p = net.predict(d, apply_temperature=False)["probabilities"]
        cached.append(torch.tensor([p[c.id] for c in d.candidates if c.legal], dtype=torch.float64).clamp_min(1e-30).log())
        targets.append(torch.tensor(target_values(row, d), dtype=torch.float64))
    best, best_loss = None, float("inf")
    for temperature in torch.logspace(math.log10(.05), math.log10(50), 301, dtype=torch.float64):
        loss = sum(float(-(q * (p/temperature).log_softmax(-1)).sum()) for p,q in zip(cached, targets))/len(rows)
        if loss < best_loss:
            best, best_loss = float(temperature), loss
    net.temperature = best
    net.save(out, calibration_protocol=net.protocol(), calibration_split=split,
             calibration_episodes=sorted({r["episode_id"] for r in rows}), calibration_nll=best_loss)
    return {"temperature": best, "nll": best_loss, "checkpoint": str(out)}
