"""PyTorch DFlash 2 proposals for Puli, adapted from Z Lab's dflash_mlx.py.

MIT License

Copyright (c) 2026 Z Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from codec import unpack
from safetensors import safe_open


def _conv(x, dynamic, base):
    # Two causal taps. Each dynamic correction is shared by 16 channels.
    blocks = x.unflatten(-1, (-1, 16))
    kernels = base.unflatten(-1, (-1, 16)) + dynamic.unsqueeze(-1)
    out = blocks * kernels[:, :, 0]
    out[:, 1:] += blocks[:, :-1] * kernels[:, 1:, 1]
    return out.flatten(-2)


def _rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Draft:
    """Stateful greedy proposal generator for the pinned Glimmer DFlash 2 checkpoint (up to 128K)."""

    taps = (1, 13, 25, 37, 49)

    def __init__(self, model, head, path="/draft", fp4=False, max_pos=131072):
        cfg = json.loads((Path(path) / "config.json").read_text())
        self.spec = cfg["dflash_config"]
        if tuple(self.spec["target_layer_ids"]) != self.taps or cfg["is_causal"]:
            raise ValueError("Expected the pinned Muse Glimmer DFlash 2 checkpoint")
        self.embedding = model.embed_tokens.d
        self.head = head
        self.fp4 = fp4
        self.window = cfg.get("sliding_window", 2048)
        self.max_pos = min(max_pos, cfg.get("max_position_embeddings", 131072))
        self.buf_cap = self.window + 2048  # 4096 slots -> 84 MB total across all 5 layers!
        self._ops = None
        if fp4:
            import vllm._custom_ops as ops

            self._ops = ops
        self.weights = {}
        self.fp4_weights = {}
        # Copy one tensor at a time to bound host staging on unified memory.
        with safe_open(
            str(Path(path) / "model.safetensors"), framework="pt", backend="pread"
        ) as f:
            for name in sorted(f.keys()):
                t = f.get_tensor(name).to("cuda")
                if (
                    fp4
                    and name.endswith(".weight")
                    and t.ndim == 2
                    and t.size(0) >= 256
                    and t.size(0) % 16 == 0
                    and t.size(1) % 16 == 0
                    and "codebook" not in name
                    and "kernel_projection" not in name
                ):
                    w_gs = (2688.0 / t.abs().amax().float().clamp(min=1e-12)).reshape(1)
                    wq, ws = self._ops.scaled_fp4_quant(t.bfloat16().contiguous(), w_gs)
                    self.fp4_weights[name] = (wq, ws, (1.0 / w_gs).reshape(1))
                    del t
                else:
                    self.weights[name] = t
        theta = cfg["rope_parameters"]["rope_theta"]
        freq = theta ** (-torch.arange(64, device="cuda").float() / 64)
        angles = torch.outer(torch.arange(self.max_pos, device="cuda").float(), freq).repeat(
            1, 2
        )
        self.cos, self.sin = angles.cos().bfloat16(), angles.sin().bfloat16()
        self.reset()

    def reset(self):
        self.pos = 0
        self.buf_pos = 0
        self.cache = [None] * 5

    def _compact_cache(self):
        keep = self.window - 1
        if self.buf_pos <= keep:
            return
        src = self.buf_pos - keep
        for i in range(5):
            if self.cache[i] is not None:
                self.cache[i][:, :, :, :keep].copy_(self.cache[i][:, :, :, src : self.buf_pos].clone())
        self.buf_pos = keep

    def _linear(self, x, name):
        key = name + ".weight"
        if key in self.fp4_weights:
            wq, ws, inv_w_gs = self.fp4_weights[key]
            orig_shape = x.shape[:-1]
            x2d = x.reshape(-1, x.shape[-1]).bfloat16().contiguous()
            x_gs = (2688.0 / x2d.abs().amax().float().clamp(min=1e-12)).reshape(1)
            xq, xs = self._ops.scaled_fp4_quant(x2d, x_gs)
            alpha = inv_w_gs / x_gs
            y = self._ops.cutlass_scaled_fp4_mm(xq, wq, xs, ws, alpha, torch.bfloat16)
            return y.view(*orig_shape, -1)
        return F.linear(x, self.weights[key])

    def _norm(self, x, name):
        return F.rms_norm(x, (x.shape[-1],), self.weights[name + ".weight"], 1e-5)

    def _prepare(self, x, prefix):
        kernel = self._linear(x, prefix + ".kernel_projection")
        kernel = kernel.view(*x.shape[:2], 2, 2, -1)
        base = self.weights[prefix + ".base_kernel"]
        return _conv(x, kernel[:, :, 0], base[0]), kernel[:, :, 1], base[1]

    def _attention(self, x, ctx, i, prefix):
        # Only committed target features persist (bounded to sliding_window). All proposed tokens
        # attend bidirectionally inside their block and never enter the committed draft cache.
        batch, length, _ = x.shape
        ctx_len = ctx.size(1)
        end = self.pos + ctx_len
        b_end = self.buf_pos + ctx_len
        cos = self.cos[self.pos : end + length]
        sin = self.sin[self.pos : end + length]
        q = self._linear(x, prefix + ".q_proj").view(batch, length, 32, 128)
        q = self._norm(q, prefix + ".q_norm").transpose(1, 2)
        q = _rotate(q, cos[-length:], sin[-length:])
        joint = torch.cat((ctx, x), 1)
        k = self._linear(joint, prefix + ".k_proj").view(batch, -1, 8, 128)
        k = self._norm(k, prefix + ".k_norm").transpose(1, 2)
        k = _rotate(k, cos, sin)
        v = (
            self._linear(joint, prefix + ".v_proj")
            .view(batch, -1, 8, 128)
            .transpose(1, 2)
        )
        if self.cache[i] is None:
            self.cache[i] = x.new_empty(2, batch, 8, self.buf_cap, 128)
        keys, vals = self.cache[i]
        keys[:, :, self.buf_pos : b_end + length].copy_(k)
        vals[:, :, self.buf_pos : b_end + length].copy_(v)
        # Attend over at most sliding_window committed tokens + current proposal block.
        win_start = max(0, b_end - (self.window - 1))
        y = F.scaled_dot_product_attention(
            q,
            keys[:, :, win_start : b_end + length],
            vals[:, :, win_start : b_end + length],
            enable_gqa=True,
        )
        return self._linear(
            y.transpose(1, 2).reshape(batch, length, -1), prefix + ".o_proj"
        )

    def _select(self, x, last):
        prefix = "candidate_selector."
        # Monotone softcap can be deferred until after top-k.
        values, ids = self.head(x).float().topk(self.spec["selector_top_k"], dim=-1)
        cap = self.spec["final_logit_softcapping"]
        unary = cap * torch.tanh(values * self.spec["output_multiplier"] / cap)
        projection = self._linear(x, prefix + "hidden_projection")
        successors = self.weights[prefix + "successor_codebook"][
            ids
        ] * projection.unsqueeze(2)
        predecessors = self.weights[prefix + "predecessor_codebook"]
        path = []
        for j in range(x.size(1)):
            edges = (predecessors[last] * successors[:, j]).float().sum(-1)
            choice = (unary[:, j] + edges).argmax(-1, keepdim=True)
            last = ids[:, j].gather(1, choice)
            path.append(last)
        return torch.cat(path, 1)

    @torch.inference_mode()
    def propose(self, last, hidden, guesses=7, hidden_start=None):
        """Consume new accepted tap states and predict tokens after the anchor."""
        if hidden_start is not None and hidden_start != self.pos:
            # First step after a >2K chunked prefill: align draft RoPE to trailing tap window.
            self.pos = hidden_start
            self.buf_pos = 0
        ctx_len = hidden.size(1)
        end = self.pos + ctx_len
        if not 1 <= guesses < self.spec["block_size"] or end + guesses + 1 > self.max_pos:
            raise ValueError("Invalid proposal length or draft context overflow")
        if self.buf_pos + ctx_len + guesses + 1 > self.buf_cap:
            self._compact_cache()
        last = last.reshape(-1, 1)
        masked = last.new_full((last.size(0), guesses), self.spec["mask_token_id"])
        ids = torch.cat((last, masked), dim=1)
        # Draft shares pre-normalization embeddings with the target.
        rows = {
            k: v[ids.flatten()] if v.ndim > 1 else v for k, v in self.embedding.items()
        }
        x = unpack(rows, "model.language_model.embed_tokens.weight").view(
            *ids.shape, -1
        )
        ctx = self._norm(self._linear(hidden.bfloat16(), "fc"), "hidden_norm")
        for i in range(5):
            p = f"layers.{i}."
            a, dyn, base = self._prepare(
                self._norm(x, p + "input_layernorm"), p + "attention_conv"
            )
            x = x + _conv(self._attention(a, ctx, i, p + "self_attn"), dyn, base)
            h, dyn, base = self._prepare(
                self._norm(x, p + "post_attention_layernorm"), p + "mlp_conv"
            )
            h = F.silu(self._linear(h, p + "mlp.gate_proj")) * self._linear(
                h, p + "mlp.up_proj"
            )
            x = x + _conv(self._linear(h, p + "mlp.down_proj"), dyn, base)
        self.pos = end
        self.buf_pos += ctx_len
        return self._select(self._norm(x[:, 1:], "norm"), last)
