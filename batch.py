"""Lockstep prefill and greedy decode for equal-length tokenized prompts."""

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer.modeling_muse_glimmer import apply_rotary_pos_emb


class Batch:
    def __init__(self, model, head, size, limit):
        self.model, self.head = model, head
        self.size, self.limit, self.pos = size, limit, 0
        config = model.config
        if not 1 <= limit <= config.sliding_window:
            raise ValueError("Batch must fit in a single attention window")
        self.cache = torch.empty(
            len(model.layers),
            2,
            size,
            2,
            limit,
            128,
            device="cuda",
            dtype=torch.bfloat16,
        )
        # Precompute RoPE tables once for the entire sliding window.
        dummy = torch.empty((1, limit, 1), device="cuda", dtype=torch.bfloat16)
        pos_all = torch.arange(limit, device="cuda")[None]
        self.cos, self.sin = model.rotary_emb(dummy, pos_all)
        self.rope_flags = tuple(bool(t) for t in config.layer_rope_theta)
        self.layers = tuple(model.layers)

    def step(self, ids, *, taps=(), verify=False):
        batch, length = ids.shape
        end = self.pos + length
        if (
            batch != self.size
            or end > self.limit
            or (self.pos and length != 1 and not verify)
        ):
            raise ValueError("Invalid decode shape or cache overflow")
        x = self.model.embed_tokens(ids)
        cos = self.cos[:, self.pos : end]
        sin = self.sin[:, self.pos : end]
        states = []
        mask = None
        if self.pos and length > 1:
            positions = torch.arange(self.pos, end, device=x.device)[None]
            mask = torch.arange(end, device=x.device)[None, :] <= positions.T
        is_causal = length > 1 and mask is None
        pos = self.pos
        cache = self.cache
        rope_flags = self.rope_flags
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_proj(h).view(batch, length, 32, 128).transpose(1, 2)
            k = a.k_proj(h).view(batch, length, 2, 128).transpose(1, 2)
            v = a.v_proj(h).view(batch, length, 2, 128).transpose(1, 2)
            q = a.qk_norm(q) * a.qk_scale_factor
            k = a.qk_norm(k)
            if rope_flags[i]:
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keys, values = cache[i]
            keys[:, :, pos:end].copy_(k)
            values[:, :, pos:end].copy_(v)
            y = F.scaled_dot_product_attention(
                q,
                keys[:, :, :end],
                values[:, :, :end],
                enable_gqa=True,
                attn_mask=mask,
                is_causal=is_causal,
                scale=a.scaling,
            )
            y = y.transpose(1, 2).reshape(batch, length, -1)
            x = x + layer.post_attention_layernorm(
                a.o_proj(y * torch.sigmoid(a.gate_proj(h)))
            )
            mlp = layer.mlp
            m = layer.pre_feedforward_layernorm(x)
            x = x + layer.post_feedforward_layernorm(
                mlp.down_proj(F.silu(mlp.gate_proj(m)) * mlp.up_proj(m))
            )
            if i in taps:
                states.append(x)
        self.hidden = torch.cat(states, dim=-1) if states else None
        self.pos = end
        return self.head(self.model.norm(x if verify else x[:, -1:])).argmax(-1)
