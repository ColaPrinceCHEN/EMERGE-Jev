import copy
from dataclasses import asdict, replace
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from emerge_jev.io import write_json, write_jsonl
from emerge_jev.jevlocal.data import read_rows
from emerge_jev.jevlocal.network import JevNetwork, NetworkConfig, Rationale
from emerge_jev.jevlocal.schema import Decision
from emerge_jev.jevlocal.trainer import TrainingConfig, calibrate, fit


@pytest.fixture
def tiny(tmp_path):
    path = tmp_path/"tiny"
    vocab = {s:i for i,s in enumerate(["<unk>","<pad>","<eos>","Answer:","Yes","No",*"ABCDEFGHIJKLMNOPQRSTUVWXYZ"])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>",pad_token="<pad>",eos_token="<eos>")
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] + '\n' }}{% endfor %}"
    torch.manual_seed(9)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=512, eos_token_id=2, pad_token_id=1))
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def test_real_qwen_readout_mask_save_and_calibration(tiny, tmp_path):
    config = NetworkConfig(model_path=str(tiny), max_context_tokens=512)
    net = JevNetwork(config)
    d = Decision.from_dict({"state":{},"question":"next?", "candidates":[
        {"id":"a","description":"A"}, {"id":"b","description":"B","legal":False}, {"id":"c","description":"C"}]})
    p = net.predict(d)
    assert p["probabilities"]["b"] == 0
    assert sum(p["probabilities"].values()) == pytest.approx(1)
    saved = tmp_path/"saved"
    net.save(saved, train_episodes=["train"])
    reloaded = JevNetwork(NetworkConfig(**{**asdict(config), "checkpoint":str(saved)}))
    assert reloaded.predict(d)["probabilities"] == p["probabilities"]
    rows = [{**d.to_dict(),"uid":"u", "episode_id":"dev", "node":"skill", "label":"a"}]
    weights = copy.deepcopy(net.model.state_dict())
    with pytest.raises(ValueError):
        calibrate(net, rows, tmp_path/"test-cal", split="test")
    calibrate(net, rows, tmp_path/"cal", split="dev")
    for k,v in weights.items():
        torch.testing.assert_close(v, net.model.state_dict()[k], rtol=0, atol=0)
    with pytest.raises(ValueError, match="protocol"):
        JevNetwork(NetworkConfig(**{**asdict(config), "checkpoint":str(tmp_path/"cal"),"max_context_tokens":500}))


def test_forced_suffix_is_not_policy_log_probability(tiny):
    net = JevNetwork(NetworkConfig(model_path=str(tiny), mode="rationale", max_context_tokens=512, max_new_tokens=2))
    group = Rationale([0,4], [5,2], [3])
    _, logp = net.forward([group], 2)
    ids = torch.tensor([[0,4,5,2,3]])
    with torch.no_grad():
        logits = net.model(ids).logits[0]
        expected = logits[1].log_softmax(-1)[5]+logits[2].log_softmax(-1)[2]
    torch.testing.assert_close(logp[0], expected)


@pytest.mark.parametrize("benchmark", ["libero", "libero-plus", "libero-pro"])
def test_libero_prediction_compacts_old_tool_feedback_only_on_overflow(tiny, benchmark):
    net = JevNetwork(NetworkConfig(model_path=str(tiny), mode="rationale",
                                   max_context_tokens=96, max_new_tokens=2))
    old = {"action": "object_location", "location_outcome": "found", "result": "detail " * 120}
    recent = {"action": "execute_policy", "result": "moved arm"}
    decision = Decision.from_dict({"type": "binary", "question": "Done?", "state": {
        "benchmark": benchmark, "instruction": "put mug on plate", "recent_history": [old, recent]}})
    compact = replace(decision, state={**decision.state, "recent_history": [
        {"action": "object_location", "location_outcome": "found"}, recent]})
    expected = net.encode(compact)
    with pytest.raises(ValueError, match="context limit"):
        net.encode(decision)
    assert net.encode(decision, compact_history=True) == expected
    assert net.encode(compact, compact_history=True) == expected
    assert net.predict(decision)["choice"] in ("true", "false")
    assert "result" in decision.state["recent_history"][0]


def training_rows(eid):
    return [{"uid":eid+":1","episode_id":eid,"node":"completion","state":{},"question":"done?","type":"binary","label":"false"}]


def test_weighted_rationale_sft_saves_a_real_checkpoint(tiny, tmp_path):
    train, dev = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    yes = {**training_rows("train-yes")[0], "label": "true", "sample_weight": 3}
    no = {**training_rows("train-no")[0], "sample_weight": 1}
    write_jsonl(train, [yes, no])
    write_jsonl(dev, training_rows("dev"))
    out = tmp_path / "repair"
    cfg = TrainingConfig(train=str(train), dev=str(dev), out=str(out), mode="sft",
                         steps=1, batch_size=2, eval_every=1, save_every=1, weighted_sampling=True,
                         network=NetworkConfig(model_path=str(tiny), mode="rationale", rationales=2,
                                               max_new_tokens=2, max_context_tokens=512))
    baseline = JevNetwork(cfg.network)
    fit(cfg)
    updated = JevNetwork(NetworkConfig(**{**asdict(cfg.network), "checkpoint": str(out / "checkpoint")}))
    assert any(not torch.equal(a, b) for a, b in zip(baseline.model.parameters(), updated.model.parameters()))


def test_training_resume_matches_uninterrupted_and_rlcd_updates(tiny, tmp_path):
    train, dev = tmp_path/"train.jsonl", tmp_path/"dev.jsonl"
    write_jsonl(train, training_rows("train"))
    write_jsonl(dev, training_rows("dev"))
    cfg = TrainingConfig(train=str(train), dev=str(dev), out=str(tmp_path/"full"),
        network=NetworkConfig(model_path=str(tiny), mode="rationale", rationales=2, max_new_tokens=2, max_context_tokens=512),
        mode="stage1", steps=2, batch_size=1, eval_every=1, save_every=1)
    fit(cfg)
    resumed = copy.deepcopy(cfg)
    resumed.out = str(tmp_path/"resumed")
    resumed.resume = str(tmp_path/"full/checkpoint-000001")
    fit(resumed)
    a = JevNetwork(NetworkConfig(**{**asdict(cfg.network),"checkpoint":str(tmp_path/"full/checkpoint")}))
    b = JevNetwork(NetworkConfig(**{**asdict(cfg.network),"checkpoint":str(tmp_path/"resumed/checkpoint")}))
    for k,v in a.model.state_dict().items():
        torch.testing.assert_close(v,b.model.state_dict()[k],rtol=0,atol=0)
    rlcd = copy.deepcopy(cfg)
    rlcd.mode, rlcd.steps, rlcd.out = "rlcd", 1, str(tmp_path/"rlcd")
    rlcd.network.checkpoint = str(tmp_path/"full/checkpoint")
    fit(rlcd)
    c = JevNetwork(NetworkConfig(**{**asdict(cfg.network),"checkpoint":str(tmp_path/"rlcd/checkpoint")}))
    assert any(not torch.equal(v,c.model.state_dict()[k]) for k,v in a.model.state_dict().items())
    state = torch.load(tmp_path/"rlcd/checkpoint/training.pt", weights_only=False)
    assert state["anchor"] is not None


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires the CPU collective backend")
def test_distributed_training_resumes_with_uneven_global_batch(tiny, tmp_path):
    train, dev = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    yes = training_rows("train-yes")[0]
    yes["label"] = "true"
    write_jsonl(train, [*training_rows("train-no"), yes])
    write_jsonl(dev, training_rows("dev"))
    cfg = TrainingConfig(train=str(train), dev=str(dev), out=str(tmp_path / "distributed"),
        network=NetworkConfig(model_path=str(tiny), mode="rationale", rationales=2,
                              max_new_tokens=2, max_context_tokens=512),
        mode="stage1", steps=2, batch_size=3, eval_every=1, save_every=1, checkpoint_backbone=True)
    config_path = tmp_path / "config.json"
    write_json(config_path, asdict(cfg))
    source = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=str(source), OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
               "--module", "emerge_jev", "fit", "--distributed", "--config", str(config_path)]
    subprocess.run(command, env=env, check=True, timeout=120)
    checkpoint = Path(cfg.out) / "checkpoint-000001"
    state = torch.load(checkpoint / "training.pt", weights_only=False)
    assert state["world_size"] == len(state["worker_rng"]) == 2
    output = tmp_path / "distributed-resumed"
    subprocess.run([*command, "--resume", str(checkpoint), "--out", str(output)],
                   env=env, check=True, timeout=120)
    uninterrupted = JevNetwork(NetworkConfig(**{**asdict(cfg.network), "checkpoint": str(Path(cfg.out) / "checkpoint")}))
    resumed = JevNetwork(NetworkConfig(**{**asdict(cfg.network), "checkpoint": str(output / "checkpoint")}))
    for key, value in uninterrupted.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], rtol=0, atol=0)

    single = copy.deepcopy(cfg)
    single.resume = str(checkpoint)
    single.out = str(tmp_path / "single-resumed")
    with pytest.raises(ValueError, match="same worker count"):
        fit(single)
    fit(single, resume_on_single_gpu=True)
    state_single = torch.load(Path(single.out) / "checkpoint/training.pt", weights_only=False)
    assert state_single["step"] == 2 and state_single.get("world_size", 1) == 1
    original_steps = [p["step"].item() for p in state["optimizer"]["state"].values()]
    single_steps = [p["step"].item() for p in state_single["optimizer"]["state"].values()]
    assert max(single_steps) == max(original_steps) + 1


def test_stage1_optional_log_score(tiny, tmp_path):
    train, dev = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    write_jsonl(train, training_rows("train"))
    write_jsonl(dev, training_rows("dev"))
    cfg = TrainingConfig(train=str(train), dev=str(dev), out=str(tmp_path / "baseline"),
                         network=NetworkConfig(model_path=str(tiny), mode="rationale", rationales=2,
                                               max_new_tokens=2, max_context_tokens=512),
                         mode="stage1", steps=1, batch_size=1)
    assert cfg.stage1_ce_weight == 0
    with pytest.raises(ValueError, match="stage1_ce_weight"):
        replace(cfg, mode="sft", stage1_ce_weight=.1)
    fit(cfg)
    other = replace(cfg, out=str(tmp_path / "mixed"), stage1_ce_weight=.1)
    fit(other)
    from emerge_jev.io import jsonl
    before, after = [next(jsonl(Path(c.out) / "updates.jsonl")) for c in (cfg, other)]
    assert before["proper_score"] == after["proper_score"]
    assert before["surrogate_loss"] < after["surrogate_loss"]
    assert before["grad_norm"] < after["grad_norm"]


def test_stream_step_limit_resume_preserves_stage1(tiny, tmp_path):
    from emerge_jev.jevlocal.stream import DecisionStream
    database, dev = tmp_path / "train.sqlite", tmp_path / "dev.jsonl"
    DecisionStream.create(database)
    DecisionStream(database).publish(training_rows("train"), seal=True)
    write_jsonl(dev, training_rows("dev"))
    cfg = TrainingConfig(train=str(database), dev=str(dev), out=str(tmp_path / "first"),
                         network=NetworkConfig(model_path=str(tiny), mode="rationale", rationales=2,
                                               max_new_tokens=2, max_context_tokens=512),
                         mode="stage1", stream_passes=2, stage1_ce_weight=.05, batch_size=1,
                         stream_step_limit=1, checkpoint_backbone=True, eval_every=1,
                         keep_stream_checkpoints=1, save_every=1)
    first = fit(cfg)
    assert first["steps"] == 1
    resumed = fit(replace(cfg, out=str(tmp_path / "resumed"), resume=first["checkpoint"], stream_step_limit=2))
    full = fit(replace(cfg, out=str(tmp_path / "full"), stream_step_limit=2))
    assert full["steps"] == resumed["steps"] == 2
    assert not (tmp_path / "full/checkpoint-000001").exists()
    assert (tmp_path / "first/checkpoint/training.pt").exists()
    a, b = [JevNetwork(replace(cfg.network, checkpoint=r["checkpoint"])) for r in (resumed, full)]
    for x, y in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(x, y)
