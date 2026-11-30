"""
物理增强 GPT-2 主干（严格对齐方法文档 3.2 节的"LLM 内部"融合）
================================================================
核心：不把 GPT-2 当黑盒调用，而是**逐层手动**跑 GPT-2 的每个 block，
在每层用 GPT-2 自己的预训练 Q/K 算出内容注意力权重
        P^content_ℓ = Softmax(QK^T / sqrt(d))
然后在**概率空间**用**逐层可学习门控**把物理一致性矩阵混进去，
**替代** GPT-2 原生的注意力权重计算：

  时间 LLM（3.2.2）:   P_ℓ = (1-g_ℓ) P^content_ℓ + g_ℓ A^T
  空间 LLM（3.2.3）:   P^space_ℓ = (1-g_ℓ) A^learn + g_ℓ A^road
                       P̂_ℓ      = (1-β_ℓ) P^content_ℓ + β_ℓ P^space_ℓ

其中 g_ℓ = σ(w_ℓ)、β_ℓ = σ(v_ℓ) 每层独立可学习，落在 (0,1)，训练完可直接
读出"每层对物理先验/路网约束的信任程度"。GPT-2 预训练主体(c_attn/c_proj/mlp)
默认冻结，只训练 LayerNorm、位置编码与门控参数。

若 transformers 不可用或权重加载失败，退化为随机初始化的 transformer 堆叠
（同样走上面这套物理融合逻辑，机制不变，只是没有预训练知识），并大声告警。
"""

import logging
import math
import warnings

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)

try:
    from transformers import GPT2Model
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False


# --------------------------------------------------------------------------- #
#  Fallback block: 结构与 GPT-2 block 对齐(ln_1 / attn.c_attn / attn.c_proj /
#  ln_2 / mlp)，这样上面那套"逐层手动注意力"的代码对真假 backbone 完全统一。
# --------------------------------------------------------------------------- #
class _FallbackAttn(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.c_attn = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)


class _FallbackBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.attn = _FallbackAttn(hidden_dim)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )


class _PhysicsTransformerBase(nn.Module):
    """真/假 backbone 共用的"逐层手动 + 概率空间物理融合"前向。"""

    def __init__(
        self,
        gpt2_path=None,
        num_layers=6,
        fallback_hidden_dim=256,
        fallback_heads=8,
        use_grad_checkpoint=False,
        num_last_u_layers=0,
        use_position=True,
    ):
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        self.use_position = use_position
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.using_real_gpt2 = False
        self.wpe = None
        self.ln_f = None
        self.blocks = None
        self.hidden_dim = fallback_hidden_dim
        self.n_head = fallback_heads

        if gpt2_path and TRANSFORMERS_AVAILABLE:
            try:
                full = GPT2Model.from_pretrained(gpt2_path)
                keep = min(self.num_layers, len(full.h))
                self.blocks = nn.ModuleList(list(full.h[:keep]))
                self.wpe = full.wpe                 # 位置编码(可训练)
                self.ln_f = full.ln_f               # 末层 LayerNorm(可训练)
                self.hidden_dim = full.config.n_embd
                self.n_head = full.config.n_head
                self.num_layers = keep
                self.using_real_gpt2 = True
                logger.info(f"[PhysicsGPT2] REAL GPT-2 from '{gpt2_path}', "
                            f"{keep}/{len(full.h)} layers, hidden={self.hidden_dim}, "
                            f"heads={self.n_head}")
            except Exception as e:
                msg = (f"[PhysicsGPT2] Failed to load GPT-2 from '{gpt2_path}': {e!r}. "
                       f"Falling back to random transformer (NO pretrained knowledge!).")
                raise RuntimeError(msg) from e
        elif gpt2_path and not TRANSFORMERS_AVAILABLE:
            msg = ("[PhysicsGPT2] 'transformers' not installed; cannot load real "
                   "GPT-2. Using random transformer fallback (NO pretrained knowledge!).")
            raise RuntimeError(msg)

        if self.blocks is None:
            # ---- 随机初始化 fallback ----
            self.blocks = nn.ModuleList(
                [_FallbackBlock(self.hidden_dim) for _ in range(self.num_layers)]
            )
            self.ln_f = nn.LayerNorm(self.hidden_dim)
            if self.use_position:
                # 简单可训练位置编码(仅时间分支需要)
                self.wpe = nn.Embedding(512, self.hidden_dim)
                nn.init.normal_(self.wpe.weight, std=0.02)
            logger.info(f"[PhysicsGPT2] fallback transformer: {self.num_layers} layers, "
                        f"hidden={self.hidden_dim}, heads={self.n_head}")

        assert self.hidden_dim % self.n_head == 0, \
            f"hidden_dim {self.hidden_dim} not divisible by heads {self.n_head}"
        self.head_dim = self.hidden_dim // self.n_head
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # 只有真 GPT-2 才做"冻结主体、放开 LayerNorm/位置编码/门控"；
        # fallback 是随机初始化的，全部放开才能学。
        if self.using_real_gpt2:
            self._freeze_body(num_last_u_layers)

    # ---- 冻结：主体(c_attn/c_proj/mlp)冻结，LayerNorm/位置编码/门控放开 ----
    def _freeze_body(self, num_last_u_layers):
        n = len(self.blocks)
        u = max(0, min(int(num_last_u_layers), n))
        for i, block in enumerate(self.blocks):
            full_trainable = (i >= n - u)   # 最后 U 层整块放开(可选)
            for name, p in block.named_parameters():
                p.requires_grad = full_trainable or ('ln_1' in name) or ('ln_2' in name)
        # wpe / ln_f 保持可训练(方法要求训练位置编码与 LayerNorm)
        for p in self.ln_f.parameters():
            p.requires_grad = True
        if self.wpe is not None:
            for p in self.wpe.parameters():
                p.requires_grad = True
        logger.info(f"[PhysicsGPT2] froze body of first {n-u}/{n} blocks; "
                    f"kept LayerNorms + position emb + gates trainable")

    # ---- 多头切分/合并 ----
    def _split(self, x):    # (B,L,H) -> (B,heads,L,hd)
        B, L, H = x.shape
        return x.reshape(B, L, self.n_head, self.head_dim).permute(0, 2, 1, 3)

    def _merge(self, x):    # (B,heads,L,hd) -> (B,L,H)
        B, nh, L, hd = x.shape
        return x.permute(0, 2, 1, 3).reshape(B, L, nh * hd)

    def _get_causal_mask(self, L, device, dtype):
        """【★加速】缓存因果 mask，别每次 forward 都重新构造 (L,L) 的 -inf 张量。
        缓存维护策略：需要更大的 L 或者 device/dtype 变了就重建，否则直接切片返回。"""
        cache = getattr(self, '_causal_mask_cache', None)
        if (cache is None
                or cache.size(-1) < L
                or cache.device != device
                or cache.dtype != dtype):
            cache = torch.triu(
                torch.full((L, L), float('-inf'), device=device, dtype=dtype), 1
            )
            self._causal_mask_cache = cache
        return cache[:L, :L]

    def _content_probs(self, q, k, causal):
        """P^content = Softmax(QK^T/sqrt(d))，需要因果时先加下三角掩码。"""
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale   # (B,heads,L,L)
        if causal:
            scores = scores + self._get_causal_mask(scores.size(-1),
                                                    scores.device, scores.dtype)
        return torch.softmax(scores, dim=-1)

    def _attn(self, block, h_norm, layer_idx, causal, physics):
        # 用 GPT-2 自己的预训练 c_attn 投影出 Q/K/V
        qkv = block.attn.c_attn(h_norm)              # (B,L,3H)
        q, k, v = qkv.split(self.hidden_dim, dim=2)
        q, k, v = self._split(q), self._split(k), self._split(v)
        Pc = self._content_probs(q, k, causal)       # (B,heads,L,L)
        P = self._mix(Pc, layer_idx, physics)         # 概率空间融合物理先验(子类实现)
        ctx = torch.matmul(P, v)                     # (B,heads,L,hd)
        ctx = self._merge(ctx)                       # (B,L,H)
        return block.attn.c_proj(ctx)                # 用 GPT-2 自己的输出投影

    def _block_forward(self, block, h, layer_idx, causal, physics):
        h = h + self._attn(block, block.ln_1(h), layer_idx, causal, physics)   # 残差
        h = h + block.mlp(block.ln_2(h))                              # 残差
        return h

    def _add_position(self, h):
        if not self.use_position or self.wpe is None:
            return h
        L = h.size(1)
        if L > self.wpe.weight.size(0):     # 序列超出位置表(极少见)，跳过
            return h
        pos = torch.arange(L, device=h.device)
        return h + self.wpe(pos).unsqueeze(0)

    @staticmethod
    def _ckpt(fn, x):
        # torch>=1.11 支持 use_reentrant；更老版本回退到不带该参数的调用
        try:
            return checkpoint(fn, x, use_reentrant=False)
        except TypeError:
            return checkpoint(fn, x)

    def _run(self, inputs_embeds, causal, physics):
        # physics 通过函数参数显式传入、并在下面用 lambda 默认参数
        # (phys=physics) 在“创建 lambda 的那一刻”把值绑定进闭包——
        # 而不是像之前那样读 self._A 这种模块级可变属性。
        #
        # 这个区别很关键：本模块（temporal_llm / spatial_llm）在一次训练
        # 前向里可能被调用不止一次——例如 physt_llm.py 的 _run_temporal()
        # 会把 B*N 这个维度分块（chunk），在一个 for 循环里反复调用
        # 同一个 self.temporal_llm 实例。如果 physics 存在 self._A 这种
        # 共享属性上，等所有块都跑完、backward() 触发 checkpoint 去
        # 重新计算"第一块"的中间激活时，self._A 早被"最后一块"覆盖掉了，
        # 形状对不上就会报错（RuntimeError: size mismatch ...）——这正是
        # 你上一次实际跑遇到的问题。
        #
        # 用 lambda 默认参数绑定则没有这个风险：每次调用 _run() 时，
        # for 循环里创建的每个 lambda 都在创建瞬间把当前这次调用的
        # physics 张量"复制"进自己独立的默认参数里，之后不管 self 上
        # 的任何属性怎么变、这个模块被调用多少次，这个 lambda 内部看到
        # 的 physics 永远是它自己创建时那个值——recompute 时自然和
        # 当初正向完全一致。
        h = self._add_position(inputs_embeds)
        for i, block in enumerate(self.blocks):
            if self.use_grad_checkpoint and self.training and h.requires_grad:
                h = self._ckpt(
                    lambda x, b=block, idx=i, phys=physics:
                        self._block_forward(b, x, idx, causal, phys), h)
            else:
                h = self._block_forward(block, h, i, causal, physics)
        return self.ln_f(h)

    def _mix(self, P_content, layer_idx, physics):
        raise NotImplementedError


# --------------------------------------------------------------------------- #
#  物理增强时间 LLM（3.2.2）
# --------------------------------------------------------------------------- #
class TemporalPhysicsLLM(_PhysicsTransformerBase):
    def __init__(self, gate_floor: float = 0.0, **kw):
        kw.setdefault('use_position', True)     # 时间有序，用位置编码
        super().__init__(**kw)
        # 逐层门控 g_ℓ = σ(w_ℓ)；init≈σ(-1.5)=0.18，初始更信任内容注意力(保护预训练知识)。
        # 之前 init=-1.0(σ=0.27) 一上来物理占比就近1/3，会稀释 GPT-2 内容注意力；
        # 改成 -1.5 让训练前期先充分用 GPT-2 预训练知识，再逐层学出真正需要物理的层。
        self.gate_w = nn.Parameter(torch.full((self.num_layers,), -1.5))
        # ★gate_floor：物理先验混合比例的下限。之前训练完发现 g 会被优化到 ~0.12，
        # 几乎把物理先验压没了；如果想强制模型至少留一点物理信号(便于验证物理模块
        # 到底有没有用，或者相信物理先验被低估了)，可以设一个下限：
        #     g_eff = floor + (1-floor) * σ(w)   ∈ [floor, 1)
        # floor=0(默认) 与旧版完全一致、不改变任何行为。
        assert 0.0 <= gate_floor < 1.0, "gate_floor 必须在 [0,1) 区间"
        self.gate_floor = float(gate_floor)

    def _effective_gate(self, i):
        return self.gate_floor + (1.0 - self.gate_floor) * torch.sigmoid(self.gate_w[i])

    def _mix(self, Pc, i, physics):
        A_time = physics
        if A_time is None:                       # no_physics_attn / no_koopman：纯内容注意力
            return Pc
        g = self._effective_gate(i)
        # A_time 现在总是已经在 _run_temporal 里被 repeat_interleave 成
        # 与 Pc 的 batch 维(B*N，或当前 chunk 大小)完全一致的形状 (B',T,T)，
        # 这里只需要在多头维(dim=1)广播即可，不需要再做任何 batch 维度判断。
        A = A_time.unsqueeze(1)                  # (B',1,T,T) 在多头维广播
        return (1.0 - g) * Pc + g * A           # 概率空间凸组合

    def forward(self, inputs_embeds, A_time=None):
        """
        inputs_embeds: (B', T, d)   B' = B*N（逐节点，节点作 batch 维）
        A_time:        (B', T, T)   时间物理一致性矩阵(因果+行归一化)，或 None

        注意：A_time 直接作为参数传给 _run()，不再存成 self._A 这种模块级
        属性。原因见 _run() 里的详细注释——本模块可能在一次前向里被
        _run_temporal() 分块循环调用多次，共享的可变属性在 checkpoint
        的 backward-recompute 阶段会串数据，显式传参从根上避免这个问题。
        """
        return self._run(inputs_embeds, causal=True, physics=A_time)

    def gate_values(self):
        with torch.no_grad():
            return self.gate_floor + (1.0 - self.gate_floor) * torch.sigmoid(self.gate_w)


# --------------------------------------------------------------------------- #
#  物理增强空间 LLM（3.2.3）：双层门控 g_ℓ(学习图vs路网) 与 β_ℓ(内容vs物理)
# --------------------------------------------------------------------------- #
class SpatialPhysicsLLM(_PhysicsTransformerBase):
    def __init__(self, beta_floor: float = 0.0, **kw):
        kw.setdefault('use_position', False)    # 节点无固有顺序，不加位置编码
        super().__init__(**kw)
        # g_ℓ：学习图 vs 路网图，init≈σ(-0.85)=0.30(初始偏向学习图 A_learn)
        self.gate_g = nn.Parameter(torch.full((self.num_layers,), -0.847))
        # β_ℓ：内容 vs 物理，init=σ(-1.5)≈0.18(初始更信任 GPT-2 内容注意力)
        # 之前 init=σ(0)=0.5 一上来就50/50，等于一半的注意力权重被物理先验(此时还是噪声)覆盖，
        # 直接稀释了 GPT-2 的预训练知识。改成 σ(-1.5)≈0.18 让训练前期 GPT-2 先站稳，
        # 后期再由数据自适应决定 β 应该升到多少。
        self.gate_beta = nn.Parameter(torch.full((self.num_layers,), -1.5))
        # ★beta_floor：物理先验(空间图)混合比例的下限，同 TemporalPhysicsLLM.gate_floor。
        # β_eff = floor + (1-floor) * σ(v)  ∈ [floor, 1)；floor=0(默认) 与旧版完全一致。
        assert 0.0 <= beta_floor < 1.0, "beta_floor 必须在 [0,1) 区间"
        self.beta_floor = float(beta_floor)

    def _mix(self, Pc, i, physics):
        A_learn, A_road = physics
        if A_learn is None:                     # no_physics_attn / no_koopman：纯内容注意力
            return Pc
        g = torch.sigmoid(self.gate_g[i])
        if A_road is not None:
            P_space = (1.0 - g) * A_learn + g * A_road   # (N,N)
        else:
            P_space = A_learn
        beta = self.beta_floor + (1.0 - self.beta_floor) * torch.sigmoid(self.gate_beta[i])
        P_space = P_space.unsqueeze(0).unsqueeze(0)                  # (1,1,N,N) 广播
        return (1.0 - beta) * Pc + beta * P_space                   # 概率空间凸组合

    def forward(self, inputs_embeds, A_learn=None, A_road=None):
        """
        inputs_embeds: (B, N, d)
        A_learn:       (N, N) 学习空间图(行归一化)，或 None
        A_road:        (N, N) 路网图(行归一化)，或 None

        同 TemporalPhysicsLLM.forward：直接把 (A_learn, A_road) 作为参数
        传给 _run()，不再存成 self._A_learn / self._A_road。
        """
        return self._run(inputs_embeds, causal=False, physics=(A_learn, A_road))

    def gate_values(self):
        with torch.no_grad():
            beta_eff = self.beta_floor + (1.0 - self.beta_floor) * torch.sigmoid(self.gate_beta)
            return torch.sigmoid(self.gate_g), beta_eff
