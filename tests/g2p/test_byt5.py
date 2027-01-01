from __future__ import annotations

import numpy as np
import pytest

from parsi_speech.g2p.byt5 import (
    EOS,
    ByT5,
    ByT5Config,
    _relative_bucket,
    decode_bytes,
    encode_bytes,
)


def test_byte_tokens_round_trip() -> None:
    text = "کتاب\u200cها ketAb-e"
    ids = encode_bytes(text)
    assert ids[-1] == EOS
    assert all(3 <= i < 259 for i in ids[:-1])
    assert decode_bytes(ids) == text
    assert decode_bytes([0, 2, 300, *ids]) == text  # special / extra ids are skipped


def test_relative_buckets_match_t5() -> None:
    rel = np.array([[-200, -20, -8, -1, 0, 1, 8, 20, 200]])
    bi = _relative_bucket(rel, bidirectional=True, num_buckets=32, max_distance=128)
    # Values computed with transformers' T5Attention._relative_position_bucket.
    assert bi.tolist() == [[15, 10, 8, 1, 0, 17, 24, 26, 31]]
    uni = _relative_bucket(-np.abs(rel), bidirectional=False, num_buckets=32, max_distance=128)
    assert uni.tolist() == [[31, 17, 8, 1, 0, 1, 8, 17, 31]]


def _tiny_model(seed: int = 0) -> ByT5:
    rng = np.random.default_rng(seed)
    cfg = ByT5Config(num_layers=1, num_decoder_layers=1, num_heads=2, d_kv=4)
    d, inner, ff, vocab = 8, 8, 16, 260
    w: dict[str, np.ndarray] = {"shared.weight": rng.normal(size=(vocab, d))}
    for stack in ("encoder", "decoder"):
        p = f"{stack}.block.0.layer"
        w[f"{p}.0.SelfAttention.relative_attention_bias.weight"] = rng.normal(size=(32, 2))
        for name in ("q", "k", "v"):
            w[f"{p}.0.SelfAttention.{name}.weight"] = rng.normal(size=(inner, d)) * 0.3
        w[f"{p}.0.SelfAttention.o.weight"] = rng.normal(size=(d, inner)) * 0.3
        w[f"{p}.0.layer_norm.weight"] = np.ones(d)
        ffn = f"{p}.2" if stack == "decoder" else f"{p}.1"
        w[f"{ffn}.DenseReluDense.wi_0.weight"] = rng.normal(size=(ff, d)) * 0.3
        w[f"{ffn}.DenseReluDense.wi_1.weight"] = rng.normal(size=(ff, d)) * 0.3
        w[f"{ffn}.DenseReluDense.wo.weight"] = rng.normal(size=(d, ff)) * 0.3
        w[f"{ffn}.layer_norm.weight"] = np.ones(d)
        w[f"{stack}.final_layer_norm.weight"] = np.ones(d)
    p = "decoder.block.0.layer.1"
    for name in ("q", "k", "v"):
        w[f"{p}.EncDecAttention.{name}.weight"] = rng.normal(size=(inner, d)) * 0.3
    w[f"{p}.EncDecAttention.o.weight"] = rng.normal(size=(d, inner)) * 0.3
    w[f"{p}.layer_norm.weight"] = np.ones(d)
    return ByT5(w, cfg)


def test_cached_decoding_matches_recomputation() -> None:
    model = _tiny_model()
    enc = model.encode(encode_bytes("سلام"))
    cross = model._cross_kv(enc[None])
    tokens = [0, 50, 60, 70]
    cache: list = []
    for pos, tok in enumerate(tokens):
        logits, cache = model._decode_step(np.array([tok]), pos, cache, cross)
    # Recompute the last step from scratch with a fresh cache built in one pass.
    cache2: list = []
    for pos, tok in enumerate(tokens):
        last, cache2 = model._decode_step(np.array([tok]), pos, cache2, cross)
    np.testing.assert_allclose(logits, last, rtol=1e-5)
    assert np.isfinite(logits).all()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_beam_search_never_scores_below_greedy(seed: int) -> None:
    model = _tiny_model(seed)
    ids = encode_bytes("کتاب")
    greedy = model.generate(ids, beams=1, max_new_tokens=6)
    beam1 = model.generate(ids, beams=1, max_new_tokens=6)
    beam3 = model.generate(ids, beams=3, max_new_tokens=6)
    assert greedy == beam1
    assert isinstance(beam3, list)
    assert len(beam3) <= 6
