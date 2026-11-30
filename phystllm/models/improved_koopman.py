"""
Koopman 物理信息学习模块（对齐方法文档 3.1 节 —— v3：时间动力学模态）
=====================================================================
【本次改动 = 第一个创新点的重写：从"谱矩阵 Λ"升级为"时间动力学模态 P_T={λ_k, ψ_k}"】

旧版(v2)把时间物理信息定义为 **实对角谱** Λ = diag(λ_1..λ_K)，λ_k ∈ (-1,1)：
    φ_{t+1} ≈ Λ φ_t          （Λ 对角 ⇒ 每维独立、只有衰减、没有振荡）
问题：一个"只有实特征值"的对角算子无法表达交通里最核心的 **周期/振荡** 结构
(日周期、早晚高峰、拥堵的涨落消散)；而且只把 Λ(一串数)当作物理信息，丢掉了
"每个模态长什么样"这一半信息。真正的 Koopman/DMD 物理信息是"特征值 + 模态"一对。

新版(v3) 把 Koopman 算子改为 **实块对角(real Jordan form)**：把 K 维潜在空间
两两配对成 P = K/2 个二维子空间，每个子空间上放一个"旋转-伸缩"块

        B_k = r_k · [ cos ω_k   -sin ω_k ]           k = 1..P
                    [ sin ω_k    cos ω_k ]

它的两个特征值恰好是一对共轭复数
        λ_k = r_k · e^{± j ω_k}                       （复特征值！）
其中
    • r_k  = |λ_k| ∈ (0,1)   —— 该模态的衰减速度(谱半径)；
    • ω_k                    —— 该模态的振荡角频率，周期 = 2π/ω_k(单位:时间步)。
于是同一个算子能同时表达"衰减 + 振荡"：mode 可以是缓变趋势(ω≈0)，也可以是
高频涨落(ω 大)，对应文档里"日周期 / 早晚高峰 / 长期趋势 / 拥堵消散"这些动力学模式。

关键：这套东西 **全程实数**。φ_t 仍是实向量、B_k 是实矩阵、演化 φ_{t+1}=Λφ_t 仍实，
所以下游(PhyTime 一致性注意力、双分支 LLM、ST-MoE)不用改成复数运算——只是把
"逐元素乘 Λ"换成"块对角矩阵作用 Λ^p"。特征值虽是复数，网络里流动的都是实张量。

因此本模块对外交付三部分物理信息  P = { P_T, P_S, P_R }：

  ── P_T：时间动力学模态 = {λ_k, ψ_k}_{k=1}^P  ────────────────────────────
     λ_k = r_k e^{jω_k}(特征值：衰减+频率)；ψ_k = 解码矩阵第 k 对列(模态形状)。
     z_t 在这组模态下展开：z_t = Σ_k a_k ψ_k，a_k 就是潜在坐标(见下 P_R)。
     暴露：eig_r / eig_omega / eig_period / eig_real / eig_imag / Lambda_complex，
           以及模态形状 modes(=decoder) 与逐模态能量 mode_energy。

  ── P_S：空间动力学模态 = 每节点受哪些模态影响  ─────────────────────────
     由解码 x_t ≈ V φ_t 得到，节点 i 的空间模式 p_i = (‖V_{i,:,1}‖,…,‖V_{i,:,K}‖)。
     暴露：spatial_modes → M ∈ R^{N×K}(沿用旧接口名，下游建学习图 A^learn 用它)，
           以及"物理模态粒度"的 mode_spatial ∈ R^{N×P}。

  ── P_R：交通状态(regime) = 由模态振幅判断自由流/轻度/严重拥堵/恢复  ──────
     用各模态的瞬时振幅 a_k(t)=√(φ_{2k}²+φ_{2k+1}²) 的窗口均值做软分类：
        r_t = Softmax(W · a_t)  ∈ Δ^{R-1}（默认 R=4 个状态）。
     暴露：regime_probs ∈ R^{B×R}。可作为下游模块的物理状态先验。

联合优化目标(与文档 3.1.4 一致，多了一项极小的 regime 信息量正则)：
     L_Koop = L_tem + α·L_spa + η·L_spec + ρ·L_reg
       L_tem  = mean_t ‖φ_{t+1} - Λ φ_t‖²                （时间演化一致，Λ 现为块对角）
       L_spa  = mean_{t,n} ‖x_{n,t} - V_n φ_t‖²           （空间重构，真正重构非范数约束）
       L_spec = mean_k relu(r_k - 0.99)²                  （谱稳定：把 |λ_k| 压在 1 以内）
       L_reg  = H(r_t | 单样本) - H(𝔼_batch r_t)          （regime 既自信又不塌缩，权重 ρ 很小）

对外暴露的一切(φ 序列 Φ、φ_T、谱 Λ、复特征值、空间模式 M、regime)都会在
3.2 的双分支 LLM 与 3.3 的 ST-MoE 中作为统一物理先验使用。
"""

import math
import logging
import torch
import torch.nn as nn
from typing import Dict

logger = logging.getLogger(__name__)


class ImprovedKoopmanModule(nn.Module):
    def __init__(
        self,
        input_dim: int = 3,          # C，单节点特征维度
        hidden_dim: int = 64,
        koopman_dim: int = 64,       # K（会被强制为偶数：K=2P，P 个共轭复模态对）
        num_nodes: int = 170,        # N
        constraint_strength: float = 0.1,   # η：谱稳定正则强度(把 |λ_k|=r_k 压在 1 以内)
        alpha: float = 1.0,          # α：L_spa 的权重(3.1.4)
        num_regimes: int = 4,        # R：交通状态数(自由流/轻度/严重拥堵/恢复)
        regime_strength: float = 0.01,   # ρ：regime 信息量正则权重(很小，仅做温和先验)
        periodic_anchor_periods=None,     # ★周期锚定：如 [288, 2016] = 日/周周期(单位:时间步)
        periodic_anchor_strength: float = 0.0,   # ★锚定正则权重 τ；0=关闭(默认关闭，向后兼容)
    ):
        super().__init__()
        # K 必须为偶数：每 2 维凑成一个二维旋转-伸缩块 = 一对共轭复特征值。
        if koopman_dim % 2 != 0:
            new_K = koopman_dim + 1
            logger.warning(
                f"[Koopman] koopman_dim={koopman_dim} 为奇数，块对角复模态要求偶数，"
                f"已自动调整为 {new_K}(= {new_K // 2} 个复模态对)。")
            koopman_dim = new_K

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.koopman_dim = koopman_dim
        self.num_pairs = koopman_dim // 2            # P：复模态对数
        self.num_nodes = num_nodes
        self.constraint_strength = float(constraint_strength)
        self.alpha = float(alpha)
        self.num_regimes = int(num_regimes)
        self.regime_strength = float(regime_strength)

        # ---- 编码网络 f_θ：整套路网状态 x_t ∈ R^{N*C} -> φ_t ∈ R^K ----
        in_features = num_nodes * input_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, koopman_dim),
            # ★BUG-1 修复: 去掉末端 LayerNorm
            # 原来有 nn.LayerNorm(koopman_dim) 在这里,它会把 ‖φ‖² 恒等于 K,
            # 导致 _build_phytime 里 dist²(i≠j) ≈ 100~130,exp(-100)=0,
            # A_time 退化成单位矩阵(numpy 实测偏差 5e-27)。
        )

        # ---- 块对角 Koopman 算子的参数：每对模态一个 (r_k, ω_k) ----
        # r_k = sigmoid(r_raw) ∈ (0,1) 保证谱半径 <1(稳定)；初始 ≈0.9(边缘稳定,模态能持续)。
        # ω_k 是自由参数(有效频带 [0,π])；初始沿 (0,π) 均匀铺开，打破对称、鼓励学到
        # 频率各不相同的模态(慢变趋势↔快速涨落)。
        r_init = math.log(0.9 / (1.0 - 0.9))                    # logit(0.9) ≈ 2.197
        self.r_raw = nn.Parameter(torch.full((self.num_pairs,), r_init)
                                  + 0.01 * torch.randn(self.num_pairs))
        omega_init = torch.linspace(0.05, math.pi - 0.05, self.num_pairs)

        # ★周期锚定（可选）：训练窗口 T 一般很短(如12步=1小时)，φ_{t+1}≈Λφ_t 这条
        # 一致性损失在这么短的窗口里**根本看不到**日/周周期，ω_k 完全靠自由梯度学的话，
        # 大概率会收敛成"要么 ω≈0 的纯衰减趋势、要么 ω 偏大的高频噪声"两簇，
        # 中间的日/周频段是个"识别不出来"的真空带（这不是训练不够，是这条损失本身
        # 没有信息量能约束到那个频段）。
        # 做法：预留最后 len(periodic_anchor_periods) 对模态，把它们的 ω 初始化在
        # 已知的日/周频率上，并在 forward() 里加一条**很软**的锚定正则，把 ω 拉回
        # 附近（不是硬冻结，训练仍可以在锚点附近微调）；同时把这些模态的 r 初始化
        # 得更接近 1（更持久），符合"日/周周期应该长期存在、不会快速衰减"的先验。
        self.periodic_anchor_periods = list(periodic_anchor_periods) if periodic_anchor_periods else []
        self.periodic_anchor_strength = float(periodic_anchor_strength)
        n_anchor = len(self.periodic_anchor_periods)
        if n_anchor > 0:
            if n_anchor > self.num_pairs:
                raise ValueError(
                    f"[Koopman] periodic_anchor_periods 长度({n_anchor}) 不能超过"
                    f"模态对数 num_pairs({self.num_pairs})。")
            anchor_omega = torch.tensor(
                [2.0 * math.pi / p for p in self.periodic_anchor_periods], dtype=torch.float32)
            # 锚定模态放在最后几个下标，其余下标仍按原来的线性铺开（用剩余的自由模态数重铺）。
            # 用 register_buffer 而不是普通属性，保证 .to(device) 时下标张量跟着模型走，
            # 否则 GPU 上用它索引 self.omega 会报设备不匹配。
            self.register_buffer('anchor_idx', torch.arange(self.num_pairs - n_anchor, self.num_pairs))
            free_pairs = self.num_pairs - n_anchor
            if free_pairs > 0:
                omega_init = torch.cat([
                    torch.linspace(0.05, math.pi - 0.05, free_pairs),
                    anchor_omega,
                ])
            else:
                omega_init = anchor_omega
            self.register_buffer('anchor_omega', anchor_omega)
            # 锚定模态的 r 初始化更接近 1（更持久，日/周周期不应快速衰减）。
            r_init_anchor = math.log(0.98 / (1.0 - 0.98))       # logit(0.98) ≈ 3.892
            r_raw_init = torch.full((self.num_pairs,), r_init) + 0.01 * torch.randn(self.num_pairs)
            r_raw_init[self.anchor_idx] = r_init_anchor
            self.r_raw = nn.Parameter(r_raw_init)
        else:
            self.register_buffer('anchor_idx', None)
        self.omega = nn.Parameter(omega_init + 0.01 * torch.randn(self.num_pairs))

        # ---- 每节点解码矩阵 V_n ∈ R^{C×K}，堆叠为 V ∈ R^{N×C×K} ----
        # V 的第 k 列(跨节点) 就是第 k 个 Koopman 模态在观测空间里的"模态形状" ψ_k。
        V = torch.randn(num_nodes, input_dim, koopman_dim) * (1.0 / koopman_dim ** 0.5)
        self.decoder = nn.Parameter(V)

        # ---- P_R：regime 软分类头  r_t = Softmax(W · a_t)，a_t ∈ R^P 为各模态振幅 ----
        self.regime_head = nn.Linear(self.num_pairs, self.num_regimes)

    # ------------------------------------------------------------------ #
    #  Koopman 算子：块对角(旋转-伸缩)，特征值 λ_k = r_k e^{±jω_k}
    # ------------------------------------------------------------------ #
    def _get_r_omega(self):
        """返回 (r, ω)：r=sigmoid(r_raw)∈(0,1) 为谱半径；ω 为角频率。"""
        return torch.sigmoid(self.r_raw), self.omega   # 各 (P,)

    def _one_step(self, phi: torch.Tensor) -> torch.Tensor:
        """
        对潜在状态施加一步 Koopman 演化 Λφ（块对角 ⇒ 每个二维子空间独立旋转+伸缩）。
        phi: (..., K)；返回同形状。B_k φ = r_k · R(ω_k) · [a;b]，即
            new_a = r(cosω·a - sinω·b),  new_b = r(sinω·a + cosω·b)。
        """
        r, omega = self._get_r_omega()                 # (P,)
        cos, sin = torch.cos(omega), torch.sin(omega)  # (P,)
        a = phi[..., 0::2]                             # (..., P) 各对的第 1 维
        b = phi[..., 1::2]                             # (..., P) 各对的第 2 维
        new_a = r * (cos * a - sin * b)
        new_b = r * (sin * a + cos * b)
        # 交错拼回 [a0,b0,a1,b1,...] = 原来的偶/奇排布
        new_pair = torch.stack([new_a, new_b], dim=-1)             # (..., P, 2)
        return new_pair.reshape(*new_a.shape[:-1], self.koopman_dim)

    def koopman_power_matrices(self, max_power: int, device=None, dtype=None) -> torch.Tensor:
        """
        返回 Λ^p 的稠密矩阵堆叠  R_pow ∈ R^{max_power × K × K}，p = 0..max_power-1。
        块对角 ⇒ Λ^p 也是块对角：第 k 块 = r_k^p · R(p·ω_k)。
        供下游 PhyTime 一致性注意力计算 Λ^{|i-j|} φ_i 使用(保持实数)。
        K 一般很小(64)，(T,K,K) 只有几 MB，直接物化最简单也最稳。
        """
        r, omega = self._get_r_omega()
        device = device if device is not None else r.device
        dtype = dtype if dtype is not None else torch.float32
        r = r.to(device=device, dtype=dtype)
        omega = omega.to(device=device, dtype=dtype)
        P, K = self.num_pairs, self.koopman_dim

        p = torch.arange(max_power, device=device, dtype=dtype)     # (T,)
        ang = p[:, None] * omega[None, :]                           # (T,P) = p·ω
        rp = r.clamp_min(1e-8)[None, :] ** p[:, None]               # (T,P) = r^p
        cos, sin = torch.cos(ang), torch.sin(ang)                   # (T,P)
        m00 = rp * cos; m01 = -rp * sin
        m10 = rp * sin; m11 = rp * cos

        mats = torch.zeros(max_power, K, K, device=device, dtype=dtype)
        idx = torch.arange(P, device=device)
        e = 2 * idx        # 每对的偶数(第1维)全局下标 0,2,4,...
        o = e + 1          # 每对的奇数(第2维)全局下标 1,3,5,...
        mats[:, e, e] = m00
        mats[:, e, o] = m01
        mats[:, o, e] = m10
        mats[:, o, o] = m11
        return mats                                                 # (T,K,K)

    # ------------------------------------------------------------------ #
    #  P_T / P_S / P_R 的显式读出
    # ------------------------------------------------------------------ #
    def eigenvalues(self) -> Dict[str, torch.Tensor]:
        """P_T 的特征值部分：λ_k = r_k e^{jω_k}(以及实部/虚部/周期)。"""
        r, omega = self._get_r_omega()
        real = r * torch.cos(omega)
        imag = r * torch.sin(omega)
        period = 2.0 * math.pi / omega.abs().clamp_min(1e-6)   # 振荡周期(时间步)
        return {
            'eig_r': r,                                        # (P,) 谱半径/衰减
            'eig_omega': omega,                                # (P,) 角频率
            'eig_period': period,                              # (P,) 周期=2π/ω
            'eig_real': real,                                  # (P,) Re(λ_k)
            'eig_imag': imag,                                  # (P,) Im(λ_k)
            'Lambda_complex': torch.complex(real, imag),       # (P,) λ_k=r e^{jω}(仅读出用)
        }

    def spatial_modes(self) -> torch.Tensor:
        """P_S(逐潜在维粒度)：M ∈ R^{N×K}，[m_n]_k = ‖V_n[:,k]‖_2。沿用旧接口名。"""
        return torch.linalg.norm(self.decoder, dim=1)          # 对 C 维求范数 -> (N,K)

    def mode_spatial(self) -> torch.Tensor:
        """P_S(物理模态粒度)：Ψ ∈ R^{N×P}，第 k 个复模态在节点 n 的空间足迹幅度。
        对一对列 (2k,2k+1) 取 √(‖V_{n,:,2k}‖²+‖V_{n,:,2k+1}‖²)。"""
        M = self.spatial_modes()                               # (N,K)
        Me, Mo = M[:, 0::2], M[:, 1::2]                         # (N,P) 各
        return torch.sqrt(Me ** 2 + Mo ** 2)                   # (N,P)

    def _regime(self, phi_seq: torch.Tensor):
        """P_R：由各模态窗口平均振幅 a_t 做软分类 r_t = Softmax(W a_t)。
        phi_seq: (B,T,K) -> (regime_probs (B,R), amp (B,P))。"""
        a = phi_seq[..., 0::2]                                 # (B,T,P)
        b = phi_seq[..., 1::2]                                 # (B,T,P)
        amp_t = torch.sqrt(a ** 2 + b ** 2 + 1e-12)            # (B,T,P) 每步各模态瞬时振幅
        amp = amp_t.mean(dim=1)                                # (B,P) 窗口平均振幅
        logits = self.regime_head(amp)                         # (B,R)
        probs = torch.softmax(logits, dim=-1)                  # (B,R)
        return probs, amp

    @staticmethod
    def _regime_infomax_loss(probs: torch.Tensor) -> torch.Tensor:
        """regime 信息量正则： H(单样本) - H(batch 均值)。
        极小化 ⇒ 每个样本分配自信(低条件熵) 且 整体各状态都被用到(高边际熵)，
        避免所有窗口塌缩到同一个 regime。等价于最大化 I(x; regime)(取负)。"""
        eps = 1e-8
        h_ind = -(probs * (probs + eps).log()).sum(-1).mean()      # 单样本熵均值(想小)
        p_bar = probs.mean(0)                                       # (R,) 边际分布
        h_marg = -(p_bar * (p_bar + eps).log()).sum()              # 边际熵(想大)
        return h_ind - h_marg

    # ------------------------------------------------------------------ #
    def forward(self, x_history: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x_history: (B, T, N, C) 历史交通流
        Returns dict（★ 标记为本次新增/变更的输出）:
            phi_seq:  (B, T, K)  潜在物理状态序列 Φ（全局、对所有节点共享）
            phi_last: (B, K)     末时刻潜在物理状态 φ_T
            Lambda:   (K,)       逐潜在维谱半径 |λ|(= r 按对复制)；兼容旧接口/日志
          ★ eig_r/eig_omega/eig_period/eig_real/eig_imag/Lambda_complex: P_T 的特征值部分
          ★ modes:  (N,C,K)     模态形状 ψ_k(即 decoder)；P_T 的模态部分
          ★ mode_energy: (K,)   逐模态全局能量 ‖ψ_k‖
            spatial_modes: (N,K) 空间物理模式 M（P_S，逐潜在维粒度）
          ★ mode_spatial: (N,P) 空间物理模式（P_S，物理模态粒度）
          ★ regime_probs: (B,R) 交通状态软分布 P_R
          ★ regime_amp:   (B,P) 各模态窗口平均振幅（regime 的输入特征）
            decoder:  (N, C, K)  解码矩阵 V
            loss / loss_temporal / loss_spatial / loss_spectral / ★loss_regime
        """
        B, T, N, C = x_history.shape
        K = self.koopman_dim

        # ---- 3.1.1 逐时刻编码得到全局潜在状态序列 Φ = [φ_1..φ_T] ----
        x_flat = x_history.reshape(B * T, N * C)               # (B*T, N*C)
        phi = self.encoder(x_flat).reshape(B, T, K)            # (B, T, K)

        # ---- 3.1.2 时间演化约束 φ_{t+1} ≈ Λ φ_t（Λ 现为块对角：衰减+振荡） ----
        phi_pred_next = self._one_step(phi[:, :-1, :])         # (B,T-1,K)
        loss_temporal = ((phi[:, 1:, :] - phi_pred_next) ** 2).mean()

        # ---- 3.1.3 空间重构约束 x_{n,t} ≈ V_n φ_t（真正重构，非范数约束） ----
        x_hat = torch.einsum('nck,btk->btnc', self.decoder, phi)   # (B,T,N,C)
        loss_spatial = ((x_history - x_hat) ** 2).mean()

        # ---- P_R：交通状态软分类 ----
        regime_probs, regime_amp = self._regime(phi)           # (B,R),(B,P)

        # ---- 3.1.4 联合优化目标 L_Koop = L_tem + α L_spa + η L_spec + ρ L_reg ----
        r, _ = self._get_r_omega()
        loss_spectral = torch.relu(r - 0.99).pow(2).mean()     # 谱稳定：|λ_k|=r_k < 1
        loss_regime = self._regime_infomax_loss(regime_probs)  # regime 既自信又均衡

        # ★周期锚定正则 L_anchor：把预留的日/周模态的 ω 软性拉回已知频率附近。
        # 很软(权重 τ 通常取 0.01~0.05)——只是给模型一个"起点/先验中心"，
        # 训练仍可以在锚点附近微调，而不是强行冻结成常数。
        if self.anchor_idx is not None and self.periodic_anchor_strength > 0:
            omega_anchor_now = self.omega.index_select(0, self.anchor_idx)
            loss_anchor = ((omega_anchor_now - self.anchor_omega) ** 2).mean()
        else:
            loss_anchor = torch.zeros((), device=phi.device, dtype=phi.dtype)

        loss = (loss_temporal
                + self.alpha * loss_spatial
                + self.constraint_strength * loss_spectral
                + self.regime_strength * loss_regime
                + self.periodic_anchor_strength * loss_anchor)

        eig = self.eigenvalues()
        # Lambda(兼容旧接口)：把每对的谱半径 r_k 复制到该对的两维 -> (K,)
        Lambda_mod = r.repeat_interleave(2)                    # (K,)

        out = {
            'phi_seq': phi,                        # (B,T,K)
            'phi_last': phi[:, -1, :],             # (B,K)
            'Lambda': Lambda_mod,                  # (K,) 逐维谱半径(兼容旧日志)
            # ---- P_T ----
            'modes': self.decoder,                 # (N,C,K) 模态形状 ψ_k
            'mode_energy': torch.linalg.norm(self.decoder.reshape(-1, K), dim=0),  # (K,)
            # ---- P_S ----
            'spatial_modes': self.spatial_modes(), # (N,K)
            'mode_spatial': self.mode_spatial(),   # (N,P)
            # ---- P_R ----
            'regime_probs': regime_probs,          # (B,R)
            'regime_amp': regime_amp,              # (B,P)
            # ---- 其它 ----
            'decoder': self.decoder,               # (N,C,K)
            'loss': loss,
            'loss_temporal': loss_temporal,
            'loss_spatial': loss_spatial,
            'loss_spectral': loss_spectral,
            'loss_regime': loss_regime,
            'loss_anchor': loss_anchor,
        }
        out.update(eig)                            # eig_r/eig_omega/.../Lambda_complex
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, N, C, K = 4, 12, 20, 3, 16
    m = ImprovedKoopmanModule(input_dim=C, hidden_dim=32, koopman_dim=K,
                              num_nodes=N, num_regimes=4)
    out = m(torch.randn(B, T, N, C))
    print("=== 输出形状 ===")
    for k in ['phi_seq', 'phi_last', 'Lambda', 'modes', 'mode_energy',
              'spatial_modes', 'mode_spatial', 'regime_probs', 'regime_amp',
              'eig_r', 'eig_omega', 'eig_period', 'eig_real', 'eig_imag']:
        v = out[k]
        print(f"  {k:16s}: {tuple(v.shape)}")
    print(f"  {'Lambda_complex':16s}: {tuple(out['Lambda_complex'].shape)} (complex)")
    print("=== 损失 ===")
    for k in ['loss', 'loss_temporal', 'loss_spatial', 'loss_spectral', 'loss_regime']:
        print(f"  {k:16s}: {float(out[k]):+.5f}")
    print("=== regime 行和(应≈1) ===", float(out['regime_probs'].sum(-1)[0]))

    # 一致性自检：Λ^1(矩阵) 作用 == _one_step
    phi = torch.randn(B, K)
    mats = m.koopman_power_matrices(2, device=phi.device, dtype=phi.dtype)   # (2,K,K)
    via_mat = torch.einsum('mk,bk->bm', mats[1], phi)
    via_step = m._one_step(phi)
    print("=== 矩阵Λ¹ vs _one_step 最大误差 ===",
          float((via_mat - via_step).abs().max()))
