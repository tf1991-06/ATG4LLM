"""One Qwen3.5 dense text decoder block, FP32, for short forward-only fits.

All sequences start at position zero. Sequences may be right padded. Read
only non-padding rows. Keys in w are relative to model.language_model.layers.i.
No model code is loaded. The only library dependency is PyTorch.
"""
import torch
import torch.nn.functional as F


class BlockRunner:
    def __init__(self, cfg: dict):
        c = cfg.get("text_config", cfg)
        if c.get("attention_bias") or not c.get("attn_output_gate", True):
            raise ValueError("Expected bias-free, output-gated attention.")
        if c.get("hidden_act", "silu") != "silu" or c.get("num_experts", 0):
            raise ValueError("Only dense SiLU models are supported.")
        self.hidden = c["hidden_size"]
        self.mid = c["intermediate_size"]
        self.eps = c["rms_norm_eps"]
        n = c["num_hidden_layers"]
        interval = c.get("full_attention_interval", 4)
        self.kinds = c.get("layer_types") or [
            "full_attention" if (i+1) % interval == 0 else "linear_attention"
            for i in range(n)]
        if len(self.kinds) != n:
            raise ValueError("Layer count differs from number of layer types.")
        self.d = c["head_dim"]
        self.nq = c["num_attention_heads"]
        self.nkv = c["num_key_value_heads"]
        self.n_k = c["linear_num_key_heads"]
        self.n_v = c["linear_num_value_heads"]
        self.d_k = c["linear_key_head_dim"]
        self.d_v = c["linear_value_head_dim"]
        self.conv = c["linear_conv_kernel_dim"]
        if self.nq % self.nkv or self.n_v % self.n_k:
            raise ValueError("Expected integral head repetition factors.")
        rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Only default Qwen3.5 rotary frequencies are supported.")
        self.theta = float(rope.get("rope_theta", c.get("rope_theta", 1e7)))
        self.rot = int(self.d*rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 0.25)))
        if self.rot < 2 or self.rot % 2 or self.rot > self.d:
            raise ValueError("Invalid rotary width.")

    def _norm(self, x, w):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * (1 + w)

    def _full(self, a, w):
        b, t = a.shape[:2]
        def weight(name):
            return w["self_attn." + name + ".weight"]
        q, gate = F.linear(a, weight("q_proj")).view(b, t, self.nq, self.d*2).chunk(2, -1)
        k = F.linear(a, weight("k_proj")).view(b, t, self.nkv, self.d)
        v = F.linear(a, weight("v_proj")).view(b, t, self.nkv, self.d)
        q = self._norm(q, weight("q_norm"))
        k = self._norm(k, weight("k_norm"))
        # For text, all three MRoPE position indices coincide.
        inv = 1.0 / (self.theta ** (torch.arange(0, self.rot, 2, device=a.device).float()/self.rot))
        ang = torch.outer(torch.arange(t, device=a.device).float(), inv).repeat(1, 2)[:, None]
        cos, sin = ang.cos(), ang.sin()
        for x in (q, k):
            part = x[..., :self.rot]
            first, second = part.chunk(2, -1)
            x[..., :self.rot] = part*cos + torch.cat((-second, first), dim=-1)*sin
        r = self.nq // self.nkv
        q = q.transpose(1, 2)
        k = k.transpose(1, 2).repeat_interleave(r, dim=1)
        v = v.transpose(1, 2).repeat_interleave(r, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = out.transpose(1, 2) * gate.sigmoid()
        return F.linear(h.reshape(b, t, -1), weight("o_proj"))

    def _delta(self, q, k, v, beta, g):
        # Gated DeltaNet, zero initial state. Solve the short-sequence
        # lower-triangular system for all innovations in one batch.
        def unit(z):
            return z * torch.rsqrt(z.square().sum(-1, keepdim=True) + 1e-6)
        q = unit(q).transpose(1, 2) * (self.d_k**-0.5)
        k = unit(k).transpose(1, 2)
        if self.n_v != self.n_k:
            r = self.n_v // self.n_k
            q, k = (a.repeat_interleave(r, dim=1) for a in (q, k))
        v = v.transpose(1, 2)
        beta = beta.transpose(1, 2).unsqueeze(-1)
        cs = g.transpose(1, 2).cumsum(-1)
        decay = (cs.unsqueeze(-1) - cs.unsqueeze(-2)).tril_().exp_().tril_()
        kt = k.transpose(-1, -2)
        lower = ((k * beta) @ kt).mul_(decay)
        u = torch.linalg.solve_triangular(lower, beta*v, upper=False, unitriangular=True)
        return (((q @ kt).mul_(decay)) @ u).transpose(1, 2)

    def _linear(self, a, w):
        b, t = a.shape[:2]
        def weight(name):
            return w["linear_attn." + name]
        def proj(name):
            return F.linear(a, weight("in_proj_" + name + ".weight"))
        raw = proj("qkv")
        kernel = weight("conv1d.weight")[:, 0]
        if kernel.shape != (raw.size(-1), self.conv):
            raise ValueError("Unexpected depthwise convolution weight.")
        # Direct causal convolution avoids a long padded intermediate.
        mixed = raw * kernel[:, -1]
        for lag in range(1, min(t, self.conv)):
            mixed[:, lag:].addcmul_(raw[:, :-lag], kernel[:, -1-lag])
        del raw
        kw, vw = self.n_k*self.d_k, self.n_v*self.d_v
        q, k, v = F.silu(mixed, inplace=True).split((kw, kw, vw), -1)
        beta = proj("b").sigmoid()
        g = -weight("A_log").exp() * F.softplus(proj("a") + weight("dt_bias"))
        h = self._delta(q.view(b,t,self.n_k,self.d_k), k.view(b,t,self.n_k,self.d_k),
                        v.view(b,t,self.n_v,self.d_v), beta, g)
        del q, k, v, mixed
        # Gated norm uses an absolute gain, unlike ordinary Qwen3.5 RMSNorm.
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)
        h = (h * weight("norm.weight")).reshape(b,t,vw)
        h.mul_(F.silu(proj("z"), inplace=True))
        return F.linear(h, weight("out_proj.weight"))

    @torch.inference_mode()
    def __call__(self, x, w, i):
        """Return down_proj inputs [B,T,I] and residual outputs [B,T,H]."""
        if x.dtype != torch.float32 or x.ndim != 3 or x.shape[-1] != self.hidden:
            raise ValueError("Expected float32 input [batch,time,hidden].")
        if not 0 <= i < len(self.kinds):
            raise IndexError(i)
        a = self._norm(x, w["input_layernorm.weight"])
        if self.kinds[i] == "linear_attention":
            h = self._linear(a, w)
        elif self.kinds[i] == "full_attention":
            h = self._full(a, w)
        else:
            raise ValueError("Unexpected layer type " + str(self.kinds[i]))
        h.add_(x)
        a = self._norm(h, w["post_attention_layernorm.weight"])
        v = F.silu(F.linear(a, w["mlp.gate_proj.weight"]), inplace=True)
        v.mul_(F.linear(a, w["mlp.up_proj.weight"]))
        if v.shape[-1] != self.mid:
            raise ValueError("Unexpected MLP width.")
        h.flatten(0,1).addmm_(v.flatten(0,1), w["mlp.down_proj.weight"].T)
        return v, h
