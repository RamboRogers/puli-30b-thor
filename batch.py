"""Lockstep hybrid sliding/full-attention cache up to 131,072 tokens with chunked prefill."""

import torch
import torch.nn.functional as F


def _apply_rope_bshd(q, k, cos, sin):
    # q: [B, S, 32, 128], k: [B, S, 2, 128], cos/sin: [1, S, 1, 128]
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q = q * cos + torch.cat((-q2, q1), dim=-1) * sin
    k = k * cos + torch.cat((-k2, k1), dim=-1) * sin
    return q, k


class Batch:
    """Hybrid KV cache matching Muse Glimmer's 39 sliding (2K) + 13 full (up to 128K) layers."""

    def __init__(self, model, head, size, limit, *, prefill_chunk=2048):
        self.model, self.head = model, head
        self.size, self.limit = size, limit
        self.pos = 0
        self.slide_pos = 0
        self.hidden = None
        self.hidden_start = 0
        config = model.config
        if not 1 <= limit <= config.max_position_embeddings:
            raise ValueError(f"limit {limit} exceeds max_position_embeddings {config.max_position_embeddings}")
        self.window = config.sliding_window
        self.prefill_chunk = prefill_chunk
        self.layer_types = tuple(config.layer_types)
        self.rope_flags = tuple(bool(t) for t in config.layer_rope_theta)
        self.layers = tuple(model.layers)

        # Sliding layers only store the active sliding window + chunk headroom (max ~4K slots even at 128K!).
        self.slide_cap = min(limit, self.window + max(prefill_chunk, 1024) + 32)
        self.slide_shift_at = self.window + 1024

        # Store KV in native FlashAttention [B, S, H, D] layout to avoid transposes.
        self.k_cache = []
        self.v_cache = []
        for lt in self.layer_types:
            cap = self.slide_cap if lt == "sliding_attention" else limit
            self.k_cache.append(torch.empty((size, cap, 2, 128), device="cuda", dtype=torch.bfloat16))
            self.v_cache.append(torch.empty((size, cap, 2, 128), device="cuda", dtype=torch.bfloat16))

        # Precompute RoPE tables for [0..limit-1] in [1, limit, 1, 128] layout.
        dummy = torch.empty((1, limit, 1), device="cuda", dtype=torch.bfloat16)
        pos_all = torch.arange(limit, device="cuda")[None]
        cos, sin = model.rotary_emb(dummy, pos_all)
        self.cos = cos.unsqueeze(2).contiguous()
        self.sin = sin.unsqueeze(2).contiguous()

    def _maybe_compact_sliding(self):
        """Compact committed sliding buffers back to the last (window - 1) tokens."""
        if self.slide_pos < self.slide_shift_at:
            return
        keep = self.window - 1
        src_start = self.slide_pos - keep
        for i, lt in enumerate(self.layer_types):
            if lt == "sliding_attention":
                self.k_cache[i][:, :keep].copy_(self.k_cache[i][:, src_start : self.slide_pos].clone())
                self.v_cache[i][:, :keep].copy_(self.v_cache[i][:, src_start : self.slide_pos].clone())
        self.slide_pos = keep

    def rewind(self, rejected):
        """Rewind rejected speculative tokens without corrupting sliding/full caches."""
        if rejected:
            self.pos -= rejected
            self.slide_pos -= rejected
        self._maybe_compact_sliding()

    def prefill(self, ids, *, taps=(), chunk=None):
        """Chunked prefill up to 131,072 tokens; only captures trailing 2K taps for DFlash 2."""
        chunk = chunk or self.prefill_chunk
        total = ids.size(1)
        if total <= chunk:
            return self.step(ids, taps=taps)
        # DFlash 2 only uses a 2,048-token sliding window; skip tap capture on earlier prefix chunks.
        tap_keep = self.window - 1
        tap_start = max(0, total - tap_keep)
        tap_chunks = []
        out = None
        for start in range(0, total, chunk):
            end = min(start + chunk, total)
            part = ids[:, start:end]
            need_taps = bool(taps) and end > tap_start
            is_last = end == total
            out = self.step(part, taps=taps if need_taps else (), compute_logits=is_last)
            if need_taps and self.hidden is not None:
                skip = max(0, tap_start - start)
                tap_chunks.append(self.hidden[:, skip:])
            self._maybe_compact_sliding()
        if taps and tap_chunks:
            self.hidden = torch.cat(tap_chunks, dim=1) if len(tap_chunks) > 1 else tap_chunks[0]
            self.hidden_start = tap_start
        return out

    def step(self, ids, *, taps=(), verify=False, compute_logits=True):
        batch, length = ids.shape
        end = self.pos + length
        if (
            batch != self.size
            or end > self.limit
            or (self.pos and length != 1 and not verify and compute_logits and length <= 16 and not taps)
        ):
            if batch != self.size or end > self.limit:
                raise ValueError("Invalid decode shape or cache overflow")
        if self.slide_pos + length > self.slide_cap:
            self._maybe_compact_sliding()
            if self.slide_pos + length > self.slide_cap:
                raise ValueError("Sliding cache overflow")

        x = self.model.embed_tokens(ids)
        cos = self.cos[:, self.pos : end]
        sin = self.sin[:, self.pos : end]
        states = []
        pos = self.pos
        s_pos = self.slide_pos
        s_end = s_pos + length
        win_left = self.window - 1
        rope_flags = self.rope_flags
        layer_types = self.layer_types
        k_cache = self.k_cache
        v_cache = self.v_cache

        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_proj(h).view(batch, length, 32, 128)
            k = a.k_proj(h).view(batch, length, 2, 128)
            v = a.v_proj(h).view(batch, length, 2, 128)
            q = a.qk_norm(q, a.qk_scale_factor) if hasattr(a.qk_norm, "_lib") else (a.qk_norm(q) * a.qk_scale_factor)
            k = a.qk_norm(k)
            if rope_flags[i]:
                q, k = _apply_rope_bshd(q, k, cos, sin)

            if layer_types[i] == "sliding_attention":
                kc, vc = k_cache[i], v_cache[i]
                kc[:, s_pos:s_end].copy_(k)
                vc[:, s_pos:s_end].copy_(v)
                k_view = kc[:, :s_end]
                v_view = vc[:, :s_end]
                kv_len = s_end
                w = win_left
            else:
                kc, vc = k_cache[i], v_cache[i]
                kc[:, pos:end].copy_(k)
                vc[:, pos:end].copy_(v)
                k_view = kc[:, :end]
                v_view = vc[:, :end]
                kv_len = end
                w = -1

            # Native FlashAttention supports bottom-right causal offset + sliding window with zero mask allocation.
            y = torch.ops.aten._flash_attention_forward(
                q, k_view, v_view, None, None, length, kv_len, 0.0, True, False,
                window_size_left=w, window_size_right=0,
            )[0]
            y = y.reshape(batch, length, -1)
            x = x + layer.post_attention_layernorm(
                a.o_proj(y * torch.sigmoid(a.gate_proj(h)))
            )
            mlp = layer.mlp
            m = layer.pre_feedforward_layernorm(x)
            dp = mlp.down_proj
            if hasattr(dp, "forward_silu_mul"):
                mlp_out = dp.forward_silu_mul(mlp.gate_proj(m), mlp.up_proj(m))
            else:
                mlp_out = dp(F.silu(mlp.gate_proj(m)) * mlp.up_proj(m))
            x = x + layer.post_feedforward_layernorm(mlp_out)
            if i in taps:
                states.append(x)

        self.hidden = torch.cat(states, dim=-1) if states else None
        self.hidden_start = pos
        self.pos = end
        self.slide_pos = s_end
        if not verify:
            self._maybe_compact_sliding()
        if not compute_logits:
            return None
        return self.head(self.model.norm(x if verify else x[:, -1:])).argmax(-1)
