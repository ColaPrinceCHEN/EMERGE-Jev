"""Frozen LeRobot π0.5 process. The only IPC channel is an inherited local socket."""

import argparse
from io import BytesIO
from multiprocessing.connection import Connection
from pathlib import Path
import os

import numpy as np

from .robotwin2 import CAMERAS, LOCK, verify
from ..io import read_json


class LocalTokenizer:
    """PaliGemma SentencePiece with a BOS token, right padding, and no network dependency."""

    def __init__(self, path):
        import sentencepiece
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(path))

    def __call__(self, text, *, max_length, padding_side, **kwargs):
        import torch
        if padding_side != "right":
            raise ValueError("Expected right padding")
        tokens = torch.full((len(text), max_length), self.sp.pad_id(), dtype=torch.long)
        mask = torch.zeros_like(tokens)
        for row, sentence in enumerate(text):
            ids = self.sp.encode(sentence, add_bos=True)[:max_length]
            tokens[row, :len(ids)] = torch.tensor(ids)
            mask[row, :len(ids)] = 1
        return {"input_ids": tokens, "attention_mask": mask}


def processors(path, device):
    import draccus
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05 import PI05Config

    from lerobot.processor.pipeline import ProcessorStepRegistry
    from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep

    # This checkpoint uses the newer spelling for LeRobot 0.5.1's delta_actions_processor.
    try:
        ProcessorStepRegistry.get("relative_actions_processor")
    except KeyError:
        ProcessorStepRegistry.register("relative_actions_processor")(RelativeActionsProcessorStep)
    raw = read_json(path / "config.json")
    if raw.pop("type") != "pi05" or raw.pop("pretrained_revision", None) is not None:
        raise ValueError("Expected the pinned LeRobot PI05 checkpoint")
    raw.update(device=device, compile_model=False, gradient_checkpointing=False)
    cfg = draccus.decode(PI05Config, raw)
    if (cfg.chunk_size != 50 or cfg.use_relative_actions or tuple(cfg.output_features["action"].shape) != (14,)
            or tuple(cfg.input_features["observation.state"].shape) != (14,)):
        raise ValueError("This adapter requires absolute Aloha joint targets (50 x 14)")
    tok = path / "paligemma_tokenizer.model"
    verify(tok, LOCK["tokenizer"])
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(path), preprocessor_overrides={
        "device_processor": {"device": device}, "tokenizer_processor": {"tokenizer": LocalTokenizer(tok)}})
    return cfg, pre, post


def batch(joints, images, instruction):
    import torch

    value = {"task": instruction, "observation.state": torch.as_tensor(joints, dtype=torch.float32)}
    for name in CAMERAS:
        destination = "cam_high" if name == "cam_head" else name
        image = torch.from_numpy(np.ascontiguousarray(images[name]))
        value["observation.images." + destination] = image.permute(2, 0, 1).float() / 255.
    return value


def serve(path, fd):
    import torch
    from lerobot.policies.pi05 import PI05Policy
    from safetensors.torch import load_file
    from transformers.initialization import no_init_weights

    with Connection(fd) as pipe:
        config, pre, post = processors(path, "cuda:0")
        print("Building π0.5 and loading all checkpoint tensors.", flush=True)
        with no_init_weights():
            model = PI05Policy(config)
        # Fail closed: LeRobot 0.5.1 from_pretrained can return a random model on load errors.
        model.load_state_dict(load_file(path / "model.safetensors"), strict=True)
        model.eval().requires_grad_(False)
        print("Frozen π0.5 ready.", flush=True)
        pipe.send_bytes(b"ready")
        with torch.inference_mode():
            while True:
                try:
                    payload = pipe.recv_bytes()
                except EOFError:
                    return
                with np.load(BytesIO(payload), allow_pickle=False) as obs:
                    if bool(obs["reset"]):
                        torch.manual_seed(int(obs["seed"]))
                        model.reset()
                    inputs = pre(batch(obs["joints"], obs, str(obs["instruction"])))
                    actions = post(model.predict_action_chunk(inputs))[0].float().cpu().numpy()
                if actions.shape != (50, 14) or not np.isfinite(actions).all():
                    raise ValueError("Non-finite or malformed policy action")
                pipe.send_bytes(actions.astype("<f4").tobytes())


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--fd", type=int)
    args = parser.parse_args()
    if args.fd is None:
        import torch
        _, pre, post = processors(args.policy, "cpu")
        images = {name: np.zeros((480, 640, 3), dtype=np.uint8) for name in CAMERAS}
        sample = pre(batch(np.zeros(14), images, "pick up the bottle"))
        if sample["observation.language.tokens"].shape != (1, 200) or post(torch.zeros(1, 50, 14)).shape != (1, 50, 14):
            raise ValueError("Unexpected LeRobot processor output")
        print("Verified policy preprocessing, tokenizer and action denormalization.")
    else:
        serve(args.policy, args.fd)
