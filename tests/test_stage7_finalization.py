"""Stage 7 finalization: model snapshot provenance and the long-context probe.

No model, GPU or network: fake counters/providers and a fake HF cache layout.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os

import pytest

from projecttrans_rl.config import ProjectConfig
from projecttrans_rl.experiments.context_feasibility import (
    build_probe_messages,
    filler_corpus,
    run_context_feasibility,
)
from projecttrans_rl.translator.hf_qwen import build_generation_kwargs, model_snapshot_identity
from projecttrans_rl.translator.provider import GenerationResult, GenerationSettings, ProviderError

REV = "b968826d9c46dd6066d109eabc6255188de91218"


# -- model snapshot identity --------------------------------------------------


def fake_snapshot(tmp_path, *, rev=REV, corrupt=False, extra_shard=False):
    repo = tmp_path / "models--Qwen--Qwen3-8B"
    blobs, snap = repo / "blobs", repo / "snapshots" / rev
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    shards = {"model-00001-of-00002.safetensors": b"weights-1", "model-00002-of-00002.safetensors": b"weights-2"}
    index = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
    files = {**shards, "config.json": b'{"model_type": "qwen3"}',
             "model.safetensors.index.json": json.dumps(index).encode()}
    if extra_shard:
        files["model-00003-of-00002.safetensors"] = b"stray"
    for name, data in files.items():
        blob_id = hashlib.sha256(data).hexdigest() if name.endswith(".safetensors") else "a" * 40 + name[:3]
        (blobs / blob_id).write_bytes(b"tampered" if corrupt and name.startswith("model-00001") else data)
        os.symlink(os.path.relpath(blobs / blob_id, snap), snap / name)
    return snap


def test_snapshot_identity_records_resolved_revision_and_verifies_weights(tmp_path):
    ident = model_snapshot_identity(fake_snapshot(tmp_path), REV, verify_weights=True)
    assert ident["resolved_revision"] == REV and ident["revision_matches_request"] is True
    assert ident["hub_cache_layout"] is True and ident["index_matches_weight_files"] is True
    assert ident["weights_sha256_verified"] is True
    assert ident["weight_files"] == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    assert len(ident["snapshot_fingerprint_sha256"]) == 64
    unverified = model_snapshot_identity(fake_snapshot(tmp_path / "b"), REV)
    assert unverified["weights_sha256_verified"] is None
    assert unverified["snapshot_fingerprint_sha256"] == ident["snapshot_fingerprint_sha256"]


def test_snapshot_identity_detects_tampering_mismatch_and_non_cache_dirs(tmp_path):
    assert model_snapshot_identity(fake_snapshot(tmp_path / "c", corrupt=True), REV,
                                   verify_weights=True)["weights_sha256_verified"] is False
    other = model_snapshot_identity(fake_snapshot(tmp_path / "d", rev="0" * 40), REV)
    assert other["revision_matches_request"] is False
    assert model_snapshot_identity(fake_snapshot(tmp_path / "e", extra_shard=True), REV)[
        "index_matches_weight_files"] is False
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "model.safetensors").write_bytes(b"x")
    ident = model_snapshot_identity(plain, REV)
    assert ident["resolved_revision"] is None and "not verified" in ident["revision_evidence"]


def test_min_new_tokens_only_when_requested():
    base = GenerationSettings.from_config(ProjectConfig().generation, ProjectConfig().model)
    assert "min_new_tokens" not in build_generation_kwargs(base, [1], 0)
    forced = dataclasses.replace(base, max_new_tokens=64, min_new_tokens=64)
    assert build_generation_kwargs(forced, [1], 0)["min_new_tokens"] == 64


# -- long-context probe -------------------------------------------------------


class WordCounter:
    """Exact-by-construction fake tokenizer: one token per word."""

    exact = True
    name = "words"

    def encode(self, text):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)

    def count(self, text):
        return len(text.split())

    def count_chat(self, messages, *, enable_thinking):
        return sum(self.count(m["content"]) for m in messages) + 7


class FakeGPUProvider:
    can_generate = True
    name = "fake-gpu"

    def __init__(self, oom_at=None):
        self.counter = WordCounter()
        self.oom_at = oom_at
        self.calls = []

    def metadata(self):
        return {"kind": "fake", "name": self.name, "device": {"name": "FakeT4", "total_bytes": 16 * 2**30}}

    def generate(self, messages, settings):
        n = self.counter.count_chat(messages, enable_thinking=False)
        self.calls.append((n, settings))
        if self.oom_at is not None and n >= self.oom_at:
            err = ProviderError(f"cuda_oom during generation (prompt {n} tokens): out of memory")
            err.extra = {"prompt_tokens": n, "peak_allocated_bytes": 14 * 2**30, "peak_reserved_bytes": 15 * 2**30}
            raise err
        return GenerationResult("summary", "length", n, settings.max_new_tokens, 2.0,
                                {"prefill_seconds": 1.5, "decode_seconds": 0.5, "peak_allocated_bytes": n * 1000,
                                 "peak_reserved_bytes": n * 1200, "decode_tokens_per_second": 126.0})


def test_probe_messages_hit_target_token_count():
    corpus, info = filler_corpus()
    assert info["files"] > 10 and len(info["sha256"]) == 64
    msgs, n = build_probe_messages(WordCounter(), 3000, corpus, enable_thinking=False)
    assert abs(n - 3000) <= 8 and msgs[0]["role"] == "system" and msgs[1]["content"].endswith("?")
    with pytest.raises(ValueError, match="overhead"):
        build_probe_messages(WordCounter(), 10, corpus, enable_thinking=False)


def test_feasibility_runs_ascending_and_records_measurements(tmp_path):
    p = FakeGPUProvider()
    res = run_context_feasibility(p, ProjectConfig(), tmp_path / "f", targets=(16000, 8000), max_new_tokens=16)
    assert [pt["target_prompt_tokens"] for pt in res["points"]] == [8000, 16000]
    assert all(pt["status"] == "ok" for pt in res["points"])
    assert all(s.min_new_tokens == s.max_new_tokens == 16 and s.do_sample is False for _, s in p.calls)
    pt = res["points"][0]
    assert abs(pt["prompt_tokens"] - 8000) <= 8 and pt["prefill_seconds"] == 1.5 and pt["peak_reserved_bytes"]
    report = (tmp_path / "f" / "report.md").read_text()
    assert "Feasibility only" in report and "FakeT4" in report
    assert json.loads((tmp_path / "f" / "feasibility.json").read_text())["kind"] == "projecttrans_rl.context_feasibility"


def test_feasibility_stops_after_oom_and_respects_window(tmp_path):
    res = run_context_feasibility(FakeGPUProvider(oom_at=15000), ProjectConfig(), tmp_path / "f",
                                  targets=(8000, 16000, 32000), max_new_tokens=8)
    assert [pt["status"] for pt in res["points"]] == ["ok", "cuda_oom", "not_run_after_oom"]
    oom = res["points"][1]
    assert oom["peak_reserved_bytes"] == 15 * 2**30 and abs(oom["prompt_tokens"] - 16000) <= 8
    assert oom["target_prompt_tokens"] == 16000  # never silently reduced
    res = run_context_feasibility(FakeGPUProvider(), ProjectConfig(), tmp_path / "g", targets=(40960,),
                                  max_new_tokens=8)
    assert res["points"][0]["status"] == "exceeds_context_window"


def test_feasibility_never_overwrites_and_needs_exact_generating_provider(tmp_path):
    (tmp_path / "f").mkdir()
    (tmp_path / "f" / "keep").write_text("x")
    with pytest.raises(FileExistsError):
        run_context_feasibility(FakeGPUProvider(), ProjectConfig(), tmp_path / "f")
    p = FakeGPUProvider()
    p.can_generate = False
    with pytest.raises(ValueError, match="generating provider"):
        run_context_feasibility(p, ProjectConfig(), tmp_path / "g")
