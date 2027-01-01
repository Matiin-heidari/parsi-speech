"""ByT5 inference in plain numpy.

The default G2P model (``mehdi-hf/persian-g2p-tiny``) is an 8M-parameter
ByT5 with two encoder and two decoder layers. At that size numpy is fast enough,
so the default install needs neither PyTorch nor onnxruntime for G2P, and the
weights load straight from the upstream ``.safetensors`` file.

This mirrors ``transformers.T5ForConditionalGeneration``: RMS layer norm,
unscaled attention, a bucketed relative position bias in the first layer of each
stack, gated-GELU feed-forward, and byte-level tokens (byte + 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float32]

PAD, EOS, UNK = 0, 1, 2
_BYTE_OFFSET = 3


def encode_bytes(text: str) -> list[int]:
    """ByT5 token ids for ``text``: one id per UTF-8 byte, then end-of-sequence.

    >>> encode_bytes("آ")
    [219, 165, 1]
    """
    return [b + _BYTE_OFFSET for b in text.encode("utf-8")] + [EOS]


def decode_bytes(ids: list[int]) -> str:
    """Text for ByT5 token ids, skipping special and extra tokens.

    >>> decode_bytes(encode_bytes("ketAb-e xub"))
    'ketAb-e xub'
    """
    raw = bytes(i - _BYTE_OFFSET for i in ids if _BYTE_OFFSET <= i < 256 + _BYTE_OFFSET)
    return raw.decode("utf-8", errors="ignore")


def _relative_bucket(
    relative: npt.NDArray[np.int64], *, bidirectional: bool, num_buckets: int, max_distance: int
) -> npt.NDArray[np.int64]:
    buckets = np.zeros_like(relative)
    if bidirectional:
        num_buckets //= 2
        buckets += (relative > 0).astype(np.int64) * num_buckets
        n = np.abs(relative)
    else:
        n = -np.minimum(relative, 0)
    max_exact = num_buckets // 2
    with np.errstate(divide="ignore"):
        large = max_exact + (
            np.log(n.astype(np.float32) / np.float32(max_exact))
            / np.float32(math.log(max_distance / max_exact))
            * np.float32(num_buckets - max_exact)
        )
    large_i = np.minimum(np.where(n < max_exact, 0, large).astype(np.int64), num_buckets - 1)
    return buckets + np.where(n < max_exact, n, large_i)


def _rms_norm(x: Array, weight: Array, eps: float) -> Array:
    variance = np.mean(np.square(x), axis=-1, keepdims=True)
    normed: Array = (x / np.sqrt(variance + eps) * weight).astype(np.float32)
    return normed


def _gelu_new(x: Array) -> Array:
    return (0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))).astype(
        np.float32
    )


def _softmax(x: Array) -> Array:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def _log_softmax(x: Array) -> Array:
    x = x - np.max(x, axis=-1, keepdims=True)
    return (x - np.log(np.sum(np.exp(x), axis=-1, keepdims=True))).astype(np.float32)


@dataclass(frozen=True)
class ByT5Config:
    """The architecture numbers of a T5/ByT5 checkpoint (from its ``config.json``)."""

    num_layers: int = 2
    num_decoder_layers: int = 2
    num_heads: int = 6
    d_kv: int = 64
    num_buckets: int = 32
    max_distance: int = 128
    eps: float = 1e-6
    scale_decoder_outputs: bool = False


class ByT5:
    """A T5 encoder-decoder over byte tokens, run with numpy.

    ``weights`` uses the Hugging Face tensor names, as read by
    :func:`parsi_speech.g2p.safetensors.load_safetensors`.
    """

    def __init__(self, weights: dict[str, npt.NDArray[np.generic]], config: ByT5Config) -> None:
        self.cfg = config
        self.w = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in weights.items()}
        self.lm_head = self.w.get("lm_head.weight", self.w["shared.weight"])

    # ------------------------------------------------------------ helpers

    def _heads(self, x: Array) -> Array:
        """(..., T, H*d) -> (..., H, T, d)."""
        *lead, t, _ = x.shape
        y = x.reshape(*lead, t, self.cfg.num_heads, self.cfg.d_kv)
        return np.swapaxes(y, -2, -3)

    def _merge(self, x: Array) -> Array:
        """(..., H, T, d) -> (..., T, H*d)."""
        y = np.swapaxes(x, -2, -3)
        return y.reshape(*y.shape[:-2], self.cfg.num_heads * self.cfg.d_kv)

    def _linear(self, x: Array, name: str) -> Array:
        y: Array = x @ self.w[name].T
        return y

    def _ffn(self, x: Array, prefix: str) -> Array:
        h = _rms_norm(x, self.w[f"{prefix}.layer_norm.weight"], self.cfg.eps)
        gate = _gelu_new(self._linear(h, f"{prefix}.DenseReluDense.wi_0.weight"))
        up = self._linear(h, f"{prefix}.DenseReluDense.wi_1.weight")
        return x + self._linear(gate * up, f"{prefix}.DenseReluDense.wo.weight")

    def _bias(self, stack: str, query_pos: npt.NDArray[np.int64], key_len: int) -> Array:
        rel = np.arange(key_len, dtype=np.int64)[None, :] - query_pos[:, None]
        buckets = _relative_bucket(
            rel,
            bidirectional=stack == "encoder",
            num_buckets=self.cfg.num_buckets,
            max_distance=self.cfg.max_distance,
        )
        table = self.w[f"{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
        return np.transpose(table[buckets], (2, 0, 1))  # (H, Tq, Tk)

    # ------------------------------------------------------------ encoder

    def encode(self, ids: list[int]) -> Array:
        """Encoder hidden states for one sequence of token ids, shape (T, d_model)."""
        x = self.w["shared.weight"][np.asarray(ids)]
        bias = self._bias("encoder", np.arange(len(ids), dtype=np.int64), len(ids))
        for i in range(self.cfg.num_layers):
            p = f"encoder.block.{i}.layer"
            h = _rms_norm(x, self.w[f"{p}.0.layer_norm.weight"], self.cfg.eps)
            q = self._heads(self._linear(h, f"{p}.0.SelfAttention.q.weight"))
            k = self._heads(self._linear(h, f"{p}.0.SelfAttention.k.weight"))
            v = self._heads(self._linear(h, f"{p}.0.SelfAttention.v.weight"))
            attn = _softmax(q @ np.swapaxes(k, -1, -2) + bias) @ v
            x = x + self._linear(self._merge(attn), f"{p}.0.SelfAttention.o.weight")
            x = self._ffn(x, f"{p}.1")
        return _rms_norm(x, self.w["encoder.final_layer_norm.weight"], self.cfg.eps)

    # ------------------------------------------------------------ decoder

    def _cross_kv(self, enc: Array) -> list[tuple[Array, Array]]:
        out = []
        for i in range(self.cfg.num_decoder_layers):
            p = f"decoder.block.{i}.layer.1.EncDecAttention"
            out.append(
                (
                    self._heads(self._linear(enc, f"{p}.k.weight")),
                    self._heads(self._linear(enc, f"{p}.v.weight")),
                )
            )
        return out

    def _decode_step(
        self,
        tokens: npt.NDArray[np.int64],
        pos: int,
        cache: list[tuple[Array, Array]],
        cross: list[tuple[Array, Array]],
    ) -> tuple[Array, list[tuple[Array, Array]]]:
        """Logits for the next token of each beam. ``tokens`` has shape (B,)."""
        x = self.w["shared.weight"][tokens][:, None, :]  # (B, 1, D)
        bias = self._bias("decoder", np.array([pos], dtype=np.int64), pos + 1)[None]
        new_cache = []
        for i in range(self.cfg.num_decoder_layers):
            p = f"decoder.block.{i}.layer"
            h = _rms_norm(x, self.w[f"{p}.0.layer_norm.weight"], self.cfg.eps)
            q = self._heads(self._linear(h, f"{p}.0.SelfAttention.q.weight"))
            k = self._heads(self._linear(h, f"{p}.0.SelfAttention.k.weight"))
            v = self._heads(self._linear(h, f"{p}.0.SelfAttention.v.weight"))
            if cache:
                k = np.concatenate([cache[i][0], k], axis=2)
                v = np.concatenate([cache[i][1], v], axis=2)
            new_cache.append((k, v))
            attn = _softmax(q @ np.swapaxes(k, -1, -2) + bias) @ v
            x = x + self._linear(self._merge(attn), f"{p}.0.SelfAttention.o.weight")

            h = _rms_norm(x, self.w[f"{p}.1.layer_norm.weight"], self.cfg.eps)
            q = self._heads(self._linear(h, f"{p}.1.EncDecAttention.q.weight"))
            ck, cv = cross[i]
            attn = _softmax(q @ np.swapaxes(ck, -1, -2)) @ cv
            x = x + self._linear(self._merge(attn), f"{p}.1.EncDecAttention.o.weight")
            x = self._ffn(x, f"{p}.2")
        x = _rms_norm(x, self.w["decoder.final_layer_norm.weight"], self.cfg.eps)
        if self.cfg.scale_decoder_outputs:
            x = x * np.float32(x.shape[-1] ** -0.5)
        return (x[:, 0, :] @ self.lm_head.T).astype(np.float32), new_cache

    # ------------------------------------------------------------ generation

    def generate(self, ids: list[int], *, beams: int = 1, max_new_tokens: int = 384) -> list[int]:
        """Decode output token ids for input ``ids`` with greedy (beams=1) or beam search."""
        enc = self.encode(ids)
        cross = self._cross_kv(enc[None])
        if beams <= 1:
            return self._greedy(cross, max_new_tokens)
        return self._beam(cross, beams, max_new_tokens)

    def _greedy(self, cross: list[tuple[Array, Array]], max_new: int) -> list[int]:
        out: list[int] = []
        token = PAD  # decoder_start_token_id
        cache: list[tuple[Array, Array]] = []
        for pos in range(max_new):
            logits, cache = self._decode_step(np.array([token]), pos, cache, cross)
            token = int(np.argmax(logits[0]))
            if token == EOS:
                break
            out.append(token)
        return out

    def _beam(self, cross: list[tuple[Array, Array]], k: int, max_new: int) -> list[int]:
        """Beam search like ``transformers`` (length_penalty=1, early_stopping=False)."""
        seqs: list[list[int]] = [[]]
        scores = np.zeros(1, dtype=np.float32)
        tokens = np.array([PAD])
        cache: list[tuple[Array, Array]] = []
        finished: list[tuple[float, list[int]]] = []
        for pos in range(max_new):
            b = len(seqs)
            cross_b = [(np.repeat(ck, b, axis=0), np.repeat(cv, b, axis=0)) for ck, cv in cross]
            logits, cache = self._decode_step(tokens, pos, cache, cross_b)
            cand = (scores[:, None] + _log_softmax(logits)).reshape(-1)
            vocab = logits.shape[-1]
            order = np.argsort(-cand, kind="stable")[: 2 * k]
            next_seqs, next_scores, next_beams, next_tokens = [], [], [], []
            for idx in order:
                beam, tok = divmod(int(idx), vocab)
                score = float(cand[idx])
                if tok == EOS:
                    finished.append((score / (len(seqs[beam]) + 1), seqs[beam]))
                    continue
                next_seqs.append([*seqs[beam], tok])
                next_scores.append(score)
                next_beams.append(beam)
                next_tokens.append(tok)
                if len(next_seqs) == k:
                    break
            finished.sort(key=lambda f: -f[0])
            finished = finished[:k]
            if len(finished) == k and max(next_scores) / (pos + 2) <= finished[-1][0]:
                break
            seqs = next_seqs
            scores = np.array(next_scores, dtype=np.float32)
            tokens = np.array(next_tokens)
            sel = np.array(next_beams)
            cache = [(ck[sel], cv[sel]) for ck, cv in cache]
        if not finished:
            return seqs[0]
        return max(finished, key=lambda f: f[0])[1]
