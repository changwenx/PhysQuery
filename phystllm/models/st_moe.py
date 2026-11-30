"""
物理感知时空混合专家 ST-MoE（改进版，对齐方法文档 3.3 节）
=========================================================
相较旧版的 **六项关键改进**（解决"门控退化为近均匀 → 不如简单平均"的根本原因）：

  ① 逐节点门控 (per-node routing)
     旧版：phi_last (B,K) → gate (B,4)，同一样本所有节点共享同一组专家权重。
     新版：gate 的输入 = 每个节点自己的时间/空间特征拼接 + 全局物理先验，
           产出 (B,N,4)，不同节点可以选不同的专家组合。
           例：拥堵路段更依赖空间传播(SS/TS)，畅通路段更依赖时间趋势(TT)。

  ② 负载均衡辅助损失 (load balancing loss)
     来自 Switch Transformer / ST-MoE 原论文(Zoph et al., 2022)。
     如果没有这个损失，所有节点会被路由到同一个或两个专家，其余专家得不到
     梯度更新 → 门控坍缩 → 退化为固定权重 ≈ 简单平均。
     L_bal = N_experts · Σ_e (f_e · p_e)
     其中 f_e = 分配到专家 e 的 token 比例，p_e = 路由概率均值。

  ③ Router z-loss（路由稳定正则）
     来自 ST-MoE 原论文：L_z = (1/B) Σ (log Σ exp(router_logits))²
     防止路由 logits 的绝对值爆炸导致训练不稳定。

  ④ 残差连接 + LayerNorm (pre-norm)
     H_out = LayerNorm(H_in + MoE(H_in))
     标准 Transformer 实践，让梯度流更稳定，MoE 层可以专注于学习"修正量"。

  ⑤ TS 专家改为逐节点交叉注意力
     旧版：全局时间 mean-pool → 单向量广播 → 所有节点看到完全相同的信息。
     新版：每个节点的时间特征作 Query，空间特征作 K/V，保留空间多样性。

  ⑥ 物理先验作为路由偏置 (routing bias)
     phi_last 和 regime 不再是门控的唯一输入，而是作为"软偏置"加到
     基于节点特征计算的 routing logits 上。这样：
       - 即使 Koopman 信息弱/关闭，节点特征本身也能驱动路由；
       - Koopman 信息强时，它能提供有意义的先验引导。

门控输入除了潜在物理状态 φ_T，还可拼接 Koopman 给出的交通状态 P_R(regime)：
  "当前处于自由流/轻度/严重拥堵/恢复"是选择时空专家的强先验。
  regime_dim=0 或 regime=None 时退化为纯特征门控（仍然是逐节点的）。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# 优先用 PyTorch 2.0+ 的 scaled_dot_product_attention
_HAS_SDPA = hasattr(F, 'scaled_dot_product_attention')


def _sdpa(q, k, v, scale):
    """单头缩放点积注意力。q/k/v: (B, L, d)。"""
    if _HAS_SDPA:
        return F.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)
        ).squeeze(1)
    attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
    return torch.matmul(attn, v)


class STMoE(nn.Module):
    """改进版物理感知时空混合专家。

    Args:
        dim:          特征维度 d（H_T 和 H_S 的最后一维）
        koopman_dim:  Koopman 潜在维度 K（phi_last 的维度）
        regime_dim:   交通状态维度 R（0 表示不用 regime）
        top_k:        每个节点选几个专家（默认 2，soft top-k routing）
        balance_coef: 负载均衡损失权重（默认 0.01）
        z_loss_coef:  Router z-loss 权重（默认 0.001）
        dropout:      专家输出 dropout（默认 0.1）
    """

    def __init__(self, dim, koopman_dim, regime_dim=0,
                 top_k=2, balance_coef=0.01, z_loss_coef=0.001, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.koopman_dim = int(koopman_dim)
        self.regime_dim = int(regime_dim)
        self.num_experts = 4   # TT, SS, ST, TS — 语义固定
        self.top_k = min(top_k, self.num_experts)
        self.balance_coef = float(balance_coef)
        self.z_loss_coef = float(z_loss_coef)
        self.scale = 1.0 / math.sqrt(dim)

        # ---- 四个语义专家的 Q/K/V 投影 ----
        # TT: 时间—时间，节点维自注意力
        self.tt_q = nn.Linear(dim, dim)
        self.tt_k = nn.Linear(dim, dim)
        self.tt_v = nn.Linear(dim, dim)
        # SS: 空间—空间，节点维自注意力
        self.ss_q = nn.Linear(dim, dim)
        self.ss_k = nn.Linear(dim, dim)
        self.ss_v = nn.Linear(dim, dim)
        # ST: 空间→时间，交叉注意力
        self.st_q = nn.Linear(dim, dim)
        self.st_k = nn.Linear(dim, dim)
        self.st_v = nn.Linear(dim, dim)
        # TS: 时间→空间，逐节点交叉注意力（改进⑤）
        self.ts_q = nn.Linear(dim, dim)
        self.ts_k = nn.Linear(dim, dim)
        self.ts_v = nn.Linear(dim, dim)

        # ---- 逐节点路由器（改进①）----
        # 输入 = concat(H_T[n], H_S[n]) → (B, N, 2d)
        # 输出 = routing logits (B, N, 4)
        self.router = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, self.num_experts),
        )

        # ---- 物理先验路由偏置（改进⑥）----
        # phi_last (B, K) + regime (B, R) → bias (B, 4)，广播到节点维
        phys_input_dim = self.koopman_dim + self.regime_dim
        if phys_input_dim > 0:
            self.phys_bias = nn.Linear(phys_input_dim, self.num_experts)
        else:
            self.phys_bias = None

        # ---- 专家输出投影 + Dropout ----
        self.expert_out_proj = nn.Linear(dim, dim)
        self.expert_dropout = nn.Dropout(dropout)

        # ---- 残差 + LayerNorm（改进④）----
        self.norm = nn.LayerNorm(dim)

    def _compute_experts(self, H_T, H_S):
        """计算四个专家的输出。

        Returns:
            expert_outputs: (4, B, N, d) — 堆叠的四个专家输出
        """
        # TT：时间特征节点维自注意力
        H_TT = _sdpa(self.tt_q(H_T), self.tt_k(H_T), self.tt_v(H_T), self.scale)

        # SS：空间特征节点维自注意力
        H_SS = _sdpa(self.ss_q(H_S), self.ss_k(H_S), self.ss_v(H_S), self.scale)

        # ST：空间作 Query 引导时间
        H_ST = _sdpa(self.st_q(H_S), self.st_k(H_T), self.st_v(H_T), self.scale)

        # TS（改进⑤）：时间作 Query，空间作 K/V — 逐节点交叉注意力
        # 每个节点的时间表示去查询所有节点的空间表示，保留空间多样性
        H_TS = _sdpa(self.ts_q(H_T), self.ts_k(H_S), self.ts_v(H_S), self.scale)

        return torch.stack([H_TT, H_SS, H_ST, H_TS], dim=0)  # (4, B, N, d)

    def _compute_routing(self, H_T, H_S, phi_last, regime):
        """计算逐节点路由权重和辅助损失。

        Returns:
            weights:  (B, N, top_k) — top-k 路由权重（softmax 归一化）
            indices:  (B, N, top_k) — top-k 专家索引
            aux_loss: 标量 — 负载均衡 + z-loss
            full_probs: (B, N, 4) — 完整路由概率（用于可解释性）
        """
        B, N, d = H_T.shape

        # 逐节点路由 logits：基于该节点的时间 + 空间特征
        node_features = torch.cat([H_T, H_S], dim=-1)   # (B, N, 2d)
        logits = self.router(node_features)               # (B, N, 4)

        # 加上物理先验偏置（改进⑥）
        if self.phys_bias is not None:
            gate_in = phi_last  # (B, K)
            if self.regime_dim > 0:
                if regime is None:
                    regime = phi_last.new_zeros(B, self.regime_dim)
                gate_in = torch.cat([phi_last, regime.to(phi_last.dtype)], dim=-1)
            phys_b = self.phys_bias(gate_in)  # (B, 4)
            logits = logits + phys_b.unsqueeze(1)  # 广播到节点维

        # ---- 辅助损失（改进②③）----
        aux_loss = logits.new_zeros(())

        # Router z-loss（改进③）：防止 logits 爆炸
        # L_z = mean( (log sum_e exp(logits_e))^2 )
        if self.z_loss_coef > 0:
            log_sum_exp = torch.logsumexp(logits, dim=-1)  # (B, N)
            z_loss = (log_sum_exp ** 2).mean()
            aux_loss = aux_loss + self.z_loss_coef * z_loss

        # 完整路由概率（用于可解释性和负载均衡计算）
        full_probs = torch.softmax(logits, dim=-1)  # (B, N, 4)

        # 负载均衡损失（改进②）
        # L_bal = num_experts · Σ_e (f_e · p_e)
        # f_e = 被选为 top-k 的 token 比例，p_e = 路由概率均值
        if self.balance_coef > 0:
            # p_e: 每个专家的平均路由概率
            p_e = full_probs.mean(dim=[0, 1])  # (4,)

            if self.top_k < self.num_experts:
                # Sparse routing: f_e = fraction of tokens routed to expert e
                _, top_indices = torch.topk(logits, self.top_k, dim=-1)
                # one-hot 标记哪些 token 被分配到哪些专家
                mask = torch.zeros_like(full_probs)
                mask.scatter_(-1, top_indices, 1.0)
                f_e = mask.mean(dim=[0, 1])  # (4,)
            else:
                # Dense routing: 所有专家都参与，f_e = 1/num_experts (均匀)
                f_e = p_e  # 此时 L_bal 仍能防止概率集中到少数专家

            balance_loss = self.num_experts * (f_e * p_e).sum()
            aux_loss = aux_loss + self.balance_coef * balance_loss

        # ---- Top-k 路由 ----
        if self.top_k < self.num_experts:
            # Sparse: 只保留 top-k 专家，其余权重归零后重新归一化
            top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
            weights = torch.softmax(top_k_logits, dim=-1)  # (B, N, top_k)
        else:
            # Dense: 使用所有专家
            weights = full_probs  # (B, N, 4)
            top_k_indices = torch.arange(self.num_experts, device=logits.device)
            top_k_indices = top_k_indices.unsqueeze(0).unsqueeze(0).expand(B, N, -1)

        return weights, top_k_indices, aux_loss, full_probs

    def forward(self, H_T, H_S, phi_last, regime=None):
        """
        H_T:      (B, N, d)  时间分支输出
        H_S:      (B, N, d)  空间分支输出
        phi_last: (B, K)     末时刻潜在物理状态 φ_T
        regime:   (B, R) 或 None  交通状态 P_R

        Returns:
            H_fused:  (B, N, d)  融合输出（含残差 + LayerNorm）
            aux_loss: 标量       辅助损失（负载均衡 + z-loss，需加到总损失里）
            routing_info: dict   路由信息（用于可解释性/日志）
        """
        B, N, d = H_T.shape

        # 残差基准 = 0.5 * (H_T + H_S)（与"无 ST-MoE"时完全一致的初始化点）
        H_residual = 0.5 * (H_T + H_S)

        # 计算四个专家的输出
        expert_outputs = self._compute_experts(H_T, H_S)  # (4, B, N, d)

        # 计算逐节点路由
        weights, indices, aux_loss, full_probs = self._compute_routing(
            H_T, H_S, phi_last, regime
        )  # weights: (B,N,top_k), indices: (B,N,top_k)

        # ---- 加权融合 top-k 专家输出 ----
        if self.top_k < self.num_experts:
            # Sparse: 只融合被选中的 top-k 专家
            # expert_outputs: (4, B, N, d) → 转为 (B, N, 4, d)
            all_experts = expert_outputs.permute(1, 2, 0, 3)  # (B, N, 4, d)
            # 用 indices 从 4 个专家中选出 top_k 个
            # indices: (B, N, top_k) → expand to (B, N, top_k, d)
            idx_expanded = indices.unsqueeze(-1).expand(-1, -1, -1, d)
            selected = torch.gather(all_experts, 2, idx_expanded)  # (B, N, top_k, d)
            # 加权求和
            H_moe = (weights.unsqueeze(-1) * selected).sum(dim=2)  # (B, N, d)
        else:
            # Dense: 所有 4 个专家加权
            # weights: (B, N, 4) → (B, N, 4, 1)
            H_moe = (weights.unsqueeze(-1) * expert_outputs.permute(1, 2, 0, 3)).sum(dim=2)

        # 专家输出投影 + Dropout
        H_moe = self.expert_dropout(self.expert_out_proj(H_moe))

        # 残差 + LayerNorm（改进④）
        H_fused = self.norm(H_residual + H_moe)

        # ---- 路由可解释性信息 ----
        with torch.no_grad():
            # 每个专家的平均路由概率
            avg_probs = full_probs.mean(dim=[0, 1])  # (4,)
            # 兼容旧接口：生成 (B, 4) 的 gate 权重（对节点维取均值）
            gate_compat = full_probs.mean(dim=1)  # (B, 4)

        routing_info = {
            'gate': gate_compat,           # (B, 4) 兼容旧接口
            'expert_avg_prob': avg_probs,   # (4,) 每专家平均概率
            'full_routing': full_probs,     # (B, N, 4) 完整路由概率
        }

        return H_fused, aux_loss, routing_info


if __name__ == "__main__":
    B, N, d, K, R = 4, 20, 64, 16, 4

    print("=" * 60)
    print("测试改进版 ST-MoE")
    print("=" * 60)

    # 测试 1：带 regime 的 top-2 sparse routing
    moe = STMoE(d, K, regime_dim=R, top_k=2)
    reg = torch.softmax(torch.randn(B, R), dim=-1)
    H_T = torch.randn(B, N, d)
    H_S = torch.randn(B, N, d)
    phi = torch.randn(B, K)
    out, aux, info = moe(H_T, H_S, phi, regime=reg)
    print(f"[top-2 + regime] H_fused={tuple(out.shape)}, aux_loss={aux.item():.6f}")
    print(f"  expert_avg_prob={[f'{v:.3f}' for v in info['expert_avg_prob'].tolist()]}")
    print(f"  gate(B,4) row sum={info['gate'].sum(-1)[0].item():.4f}")

    # 测试 2：regime=None
    out2, aux2, info2 = moe(H_T, H_S, phi, regime=None)
    print(f"[regime=None] aux_loss={aux2.item():.6f}")

    # 测试 3：dense routing (top_k=4)
    moe_dense = STMoE(d, K, regime_dim=R, top_k=4)
    out3, aux3, info3 = moe_dense(H_T, H_S, phi, regime=reg)
    print(f"[dense top-4] H_fused={tuple(out3.shape)}, aux_loss={aux3.item():.6f}")
    print(f"  expert_avg_prob={[f'{v:.3f}' for v in info3['expert_avg_prob'].tolist()]}")

    # 测试 4：regime_dim=0（纯特征门控）
    moe0 = STMoE(d, K, regime_dim=0, top_k=2)
    out4, aux4, info4 = moe0(H_T, H_S, phi)
    print(f"[regime_dim=0] H_fused={tuple(out4.shape)}, aux_loss={aux4.item():.6f}")

    # 测试 5：梯度流检查
    moe_grad = STMoE(d, K, regime_dim=R, top_k=2)
    H_T_g = torch.randn(B, N, d, requires_grad=True)
    H_S_g = torch.randn(B, N, d, requires_grad=True)
    phi_g = torch.randn(B, K, requires_grad=True)
    out_g, aux_g, _ = moe_grad(H_T_g, H_S_g, phi_g, regime=reg)
    loss = out_g.sum() + aux_g
    loss.backward()
    print(f"[grad check] H_T.grad norm={H_T_g.grad.norm():.4f}, "
          f"H_S.grad norm={H_S_g.grad.norm():.4f}, "
          f"phi.grad norm={phi_g.grad.norm():.4f}")

    # 参数量对比
    old_params = sum(p.numel() for p in STMoE(d, K, regime_dim=R, top_k=2).parameters())
    print(f"\n参数量: {old_params:,}")
