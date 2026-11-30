"""PhysQuery full model: Koopman relations, dual physics-guided branches and ST-MoE."""

import logging
import torch
import torch.nn as nn

from .improved_koopman import ImprovedKoopmanModule
from .physics_gpt2 import TemporalPhysicsLLM, SpatialPhysicsLLM
from .st_moe import STMoE
from .initialization import randomize_pretrained

logger = logging.getLogger(__name__)


class PhySTLLM(nn.Module):
    def __init__(self, model_cfg, data_cfg, num_nodes, num_features, adj_mx=None):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.num_features = int(num_features)
        self.augmented_features = int(num_features) * 2  # 原始值C + 一阶差分C = 2C
        self.output_len = int(data_cfg.get('output_len', 12))
        # ★BUG 修复: 之前 skip 层把 input_len 写死成 12，input_len≠12 时会 shape mismatch。
        #   这里从 data_cfg 读真实的 input_len，和 output_len 同源，彻底解耦。
        self.input_len = int(data_cfg.get('input_len', 12))
        self.query_control_seed = int(model_cfg.get('query_control_seed', 42))

        ab = {}  # This release fixes the complete main-experiment architecture.
        self.no_koopman = bool(ab.get('no_koopman', False))
        self.no_physics_attn = bool(ab.get('no_physics_attn', False))
        no_gpt2 = bool(ab.get('no_gpt2', False))
        use_gpt2 = bool(model_cfg.get('use_gpt2', False)) and not no_gpt2
        gpt2_path = model_cfg.get('gpt2_path') if use_gpt2 else None

        K = int(model_cfg.get('koopman_dim', 64))
        D = int(model_cfg.get('token_embed_dim', 128))          # 子嵌入维度
        fallback_hidden = int(model_cfg.get('hidden_dim', 256))
        self.gamma = float(model_cfg.get('phytime_gamma', 1.0))  # PhyTime 尖锐度 γ
        # ★BUG-1 修复: 把 gamma 从固定值改成可学习参数
        self.log_gamma = nn.Parameter(torch.tensor(0.0))         # exp(0)=1, 可学习
        self.temporal_chunk = int(model_cfg.get('temporal_node_chunk', 2048))
        n_layers = int(model_cfg.get('gpt2_layers', 6))
        num_last_u = int(model_cfg.get('num_last_u_layers', 1))
        grad_ckpt = bool(model_cfg.get('gpt2_grad_checkpoint', False))

        # 时间属性嵌入(ToD/DoW)：数据管线若不提供时间索引则默认关闭(见 forward)
        self.use_time_features = bool(model_cfg.get('use_time_features', False))
        self.steps_per_day = int(model_cfg.get('steps_per_day', 288))

        # ---- 3.1 Koopman 模块（时间动力学模态：复特征值 + 模态 + 交通状态） ----
        # ★周期锚定（可选）：默认关闭(periodic_anchor_strength=0)，与旧版行为完全一致。
        # 想打开时在 yaml 里配 model.koopman_periodic_anchor_periods（单位=时间步，
        # 默认用 [steps_per_day, steps_per_day*7] = 日/周）和
        # model.koopman_periodic_anchor_strength（建议 0.01~0.05，越大锚定越强）。
        _default_anchor_periods = [self.steps_per_day, self.steps_per_day * 7]
        anchor_periods = model_cfg.get('koopman_periodic_anchor_periods', None)
        anchor_strength = float(model_cfg.get('koopman_periodic_anchor_strength', 0.0))
        if anchor_strength > 0 and anchor_periods is None:
            anchor_periods = _default_anchor_periods

        self.koopman = ImprovedKoopmanModule(
            input_dim=num_features,
            hidden_dim=int(model_cfg.get('koopman_hidden_dim', 64)),
            koopman_dim=K,
            num_nodes=num_nodes,
            constraint_strength=float(model_cfg.get('koopman_constraint_strength', 0.1)),
            alpha=float(model_cfg.get('koopman_alpha', 1.0)),
            num_regimes=int(model_cfg.get('koopman_num_regimes', 4)),
            regime_strength=float(model_cfg.get('koopman_regime_strength', 0.01)),
            periodic_anchor_periods=anchor_periods,
            periodic_anchor_strength=anchor_strength,
        )
        # Koopman 内部要求 K 为偶数(每 2 维=一对共轭复模态)，若配置给了奇数会被自动+1；
        # 这里同步回真实的 koopman_dim，保证下面所有 token 投影维度一致。
        K = self.koopman.koopman_dim

        # ---- 3.2 双分支物理增强 GPT-2（分别为时间/空间主干） ----
        common = dict(gpt2_path=gpt2_path, num_layers=n_layers,
                      fallback_hidden_dim=fallback_hidden,
                      use_grad_checkpoint=grad_ckpt, num_last_u_layers=num_last_u)
        # ★门控下限（可选）：默认 0.0，与旧版行为完全一致。诊断发现 g_time 训练后
        # 会被压到 ~0.12（物理先验几乎被关掉），如果想强制模型至少保留一部分物理
        # 先验的混合比例，可以在 yaml 里配 model.temporal_gate_floor /
        # model.spatial_beta_floor（如 0.1~0.2）。
        temporal_gate_floor = float(model_cfg.get('temporal_gate_floor', 0.0))
        spatial_beta_floor = float(model_cfg.get('spatial_beta_floor', 0.0))
        self.temporal_llm = TemporalPhysicsLLM(gate_floor=temporal_gate_floor, **common)
        self.spatial_llm = SpatialPhysicsLLM(beta_floor=spatial_beta_floor, **common)
        d = self.spatial_llm.hidden_dim
        assert self.temporal_llm.hidden_dim == d, "两分支 hidden_dim 需一致"
        self.hidden_dim = d

        # ---- 3.2.1 时间 Token 构建 ----
        self.t_obs = nn.Linear(self.augmented_features, D)   # 2C: 原始值+差分
        self.t_phys = nn.Linear(2 * K, D)               # 输入 [Φ ‖ m_n] = 2K
        if self.use_time_features:
            self.tod_emb = nn.Embedding(self.steps_per_day, D)
            self.dow_emb = nn.Embedding(7, D)
            t_parts = 3
        else:
            t_parts = 2
        self.t_proj = nn.Linear(t_parts * D, d)

        # ---- 3.2.3.6 空间 Token 构建 ----
        # 空间 Token 输入 = [观测窗口特征 ‖ 节点身份 ‖ 空间模式 ‖ 全局窗口物理摘要 φ_T]
        # ★"观测"部分从"末时刻单帧 Linear(C→D)" 改成"整段窗口逐节点过 1 层 GRU 取末位隐状态"，
        #   让空间分支的每个节点向量都已经包含它自己整段 T 步的完整时间信息，
        #   与主流做法(DCRNN / STGCN / GraphWaveNet 一类)"先在时间维聚合、再做空间建模"一致。
        #   这里的 GRU 与 3.2.2 节的时间 LLM 完全独立，双分支仍然并行；
        #   这只是把"观测窗口摘要"这件事从单帧扩展到窗口。
        # ★φ_T (从 Koopman 得到的整段窗口的物理状态摘要) 保留作为空间 Token 的另一路输入，
        #   与"处处以 Koopman 物理状态为统一先验"的叙事一致；节点身份 & 空间模式也保留。
        self.s_window_gru = nn.GRU(input_size=self.augmented_features, hidden_size=D,
                                    num_layers=1, batch_first=True)

        # ★ 可选的空间编码方式: GCN处理全部12步 + 均值池化，完全不用GRU。
        #   在 yaml 里设 model.spatial_encoder_type: gcn_pool 切换，
        self.spatial_encoder_type = str(model_cfg.get('spatial_encoder_type', 'gru')).lower()
        if self.spatial_encoder_type == 'gcn_pool':
            n_gcn_layers = int(model_cfg.get('num_gcn_layers', 3))
            self.gcn_in_proj = nn.Linear(self.augmented_features, D)
            self.gcn_pool_layers = nn.ModuleList([nn.Linear(D, D) for _ in range(n_gcn_layers)])



        self.node_table = nn.Parameter(torch.randn(num_nodes, D) * 0.02)  # 节点身份 σ(表)
        # ★BUG-2 修复: 学习图从 |M·Mᵀ| 改成有符号投影 + top-k
        import math
        _graph_emb = int(model_cfg.get('graph_emb_dim', 32))
        self.graph_topk = int(model_cfg.get('graph_topk', 20))
        self.g_src = nn.Linear(D, _graph_emb, bias=False)
        self.g_dst = nn.Linear(D, _graph_emb, bias=False)
        self.m_src = nn.Linear(K, _graph_emb, bias=False)
        self.m_dst = nn.Linear(K, _graph_emb, bias=False)
        nn.init.normal_(self.m_src.weight, std=0.02)
        nn.init.normal_(self.m_dst.weight, std=0.02)
        self.graph_log_tau = nn.Parameter(torch.zeros(()))
        self._graph_emb = _graph_emb
        self.s_phys = nn.Linear(K, D)
        self.s_traj = nn.Linear(K, D)          # φ_T -> D，窗口物理摘要
        self.s_proj = nn.Linear(4 * D, d)      # 4 = window_obs + node + phys + traj

        # ---- 3.3 ST-MoE 时空混合专家融合（改进版） ----
        self.no_st_moe = bool(ab.get('no_st_moe', False))
        if not self.no_st_moe:
            moe_cfg = model_cfg.get('st_moe', {})
            moe_cfg = moe_cfg if isinstance(moe_cfg, dict) else {}
            self.st_moe = STMoE(
                dim=d,
                koopman_dim=K,
                regime_dim=int(model_cfg.get('koopman_num_regimes', 4)),
                top_k=int(moe_cfg.get('top_k', 2)),
                balance_coef=float(moe_cfg.get('balance_coef', 0.01)),
                z_loss_coef=float(moe_cfg.get('z_loss_coef', 0.001)),
                dropout=float(moe_cfg.get('dropout', 0.1)),
            )
            self.moe_loss_weight = float(moe_cfg.get('loss_weight', 0.01))
            logger.info(f"ST-MoE 已启用: top_k={int(moe_cfg.get('top_k', 2))}, "
                        f"balance_coef={float(moe_cfg.get('balance_coef', 0.01))}, "
                        f"moe_loss_weight={self.moe_loss_weight}")
        else:
            self.st_moe = None
            self.moe_loss_weight = 0.0
            logger.info("ST-MoE 已禁用，使用简单均值融合")

        # ---- 3.4 预测头（两层 MLP：Linear(d,d) + GELU + Dropout + Linear(d, τ*C)） ----
        # 旧版是单层 Linear(d, τ*C)，H_fused 一次性摊成全部 τ 步预测，中间没有
        # 任何非线性，也没有正则化。这里加一层 Linear(d,d)+GELU 给预测头本身
        # 一点非线性容量，再加 Dropout 防止这层新增参数过拟合。
        # head_dropout 可通过 --opts model.head_dropout=xxx 调，默认 0.1。
        head_dropout = float(model_cfg.get('head_dropout', 0.1))
        self.output_proj = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(d, self.output_len * num_features),
        )

        # ★ skip 连接(DLinear 式直连): 从输入直接线性外推到输出，
        #   绕过 Koopman/GPT-2/ST-MoE 主干，初始化为"复制最后一帧"(persistence)。
        #   配合预测头末层的零初始化，训练一开始 pred = skip = persistence，
        #   主干只需要学"跟 persistence 的差"，不需要从零学绝对值。
        #   数据仍然是 main.py 里做好的 z-score 归一化值，skip 全程在这个
        #   归一化空间里操作，跟主干和 loss 的空间完全一致，不需要额外的
        #   反归一化——main.py 在算 metric 时统一做一次反归一化即可。
        self.skip = nn.Linear(self.input_len, self.output_len)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.weight[:, -1] = 1.0
            self.skip.bias.zero_()
        nn.init.zeros_(self.output_proj[-1].weight)
        nn.init.zeros_(self.output_proj[-1].bias)

        # ---- 路网邻接(行归一化，加自环保证行随机) ----
        self.A_road = None
        if adj_mx is not None:
            self.set_road_network(adj_mx)

        # ★ 空间输入级图卷积: 在送进 GRU/GPT-2 之前，先让每个节点的原始观测
        #   融合邻居节点的观测。这跟"物理注意力混入"(A_learn/A_road 加权到
        #   attention 里)是两件不同的事——注意力混入只改了"关注权重"，节点的
        #   表征本身从没真正聚合过邻居信息；这里是显式的一步图卷积，
        #   H' = A_road @ H，让空间 token 从"只看自己"变成"看自己+邻居"。
        #   只加这一层，不叠加其他改动，方便单独判断图卷积本身有没有用。
        self.spatial_gcn = nn.Linear(self.augmented_features, self.augmented_features)
        nn.init.eye_(self.spatial_gcn.weight)          # 初始化成恒等映射
        nn.init.zeros_(self.spatial_gcn.bias)
        if model_cfg.get('randomize_gpt2', False):
            randomize_pretrained(self, self.query_control_seed)

    # --------------------------------------------------------------------- #
    def set_road_network(self, adj_mx):
        """行归一化后的路网邻接(加自环，保证每行为合法概率分布)。"""
        A = torch.as_tensor(adj_mx, dtype=torch.float32)
        A = (A > 0).float() if A.max() <= 1.0 else A       # 二值化连接
        A = A + torch.eye(A.size(0))                        # 自环，避免孤立节点空行
        A = A / A.sum(-1, keepdim=True).clamp_min(1e-8)     # 行归一化 -> 概率分布
        self.A_road = A

    # ---- PhyTime 时间物理一致性矩阵(因果 + softmax 归一化) ----
    def _original_build_phytime(self, phi_seq, Kpow):
        # ★BUG-1 修复(三处):
        #   (a) encoder 末端 LayerNorm 已去掉(见 improved_koopman.py)
        #   (b) dist² 除以 K·E[φ²] 做能量归一化 → 无量纲,对 φ 的尺度免疫
        #   (c) 温度 γ 改为可学习参数 log_gamma
        #   (d) 归一化用 softmax(带 -inf 因果掩码)代替手动 exp+归一化
        B, T, K = phi_seq.shape
        idx = torch.arange(T, device=phi_seq.device)
        power = (idx[:, None] - idx[None, :]).abs()
        ph = phi_seq.float()
        mats = Kpow.to(ph.dtype)
        Mij = mats[power]                                             # (T,T,K,K)
        term = torch.einsum('ijmk,bik->bijm', Mij, ph)               # (B,T,T,K)
        diff = ph.unsqueeze(1) - term
        dist2 = (diff ** 2).sum(-1)                                   # (B,T,T)

        # ★能量归一化: dist² / (K · mean(φ²)) → 无量纲
        energy = ph.pow(2).mean(dim=(1, 2)).clamp_min(1e-6)           # (B,)
        dist2 = dist2 / (K * energy[:, None, None])

        # ★可学习温度 + softmax(带因果掩码)
        gamma = self.log_gamma.exp().clamp(0.05, 50.0)
        logits = -gamma * dist2                                       # (B,T,T)
        causal = torch.ones(T, T, device=ph.device, dtype=torch.bool).tril()
        logits = logits.masked_fill(~causal, float('-inf'))
        return torch.softmax(logits.float(), dim=-1)                  # fp32 softmax 更稳

    # ---- 学习空间图 A^learn ----
    def _original_build_learn_graph(self, M):
        # ★BUG-2 修复: 原来 A_learn = rownorm(|M·Mᵀ|),M 是非负范数,
        #   非负×非负 → 行归一化后 ≈ 1/N(均匀阵,numpy 实测行熵 5.13 vs 均匀 5.14)。
        #   改成: 有符号的 node_table + Koopman 模态做 src/dst 投影 → top-k → softmax。
        import math
        node = torch.sigmoid(self.node_table)                         # (N, D)
        Es = self.g_src(node) + self.m_src(M)                        # (N, e) 有符号
        Ed = self.g_dst(node) + self.m_dst(M)
        e = self._graph_emb
        tau = self.graph_log_tau.exp().clamp(0.2, 5.0)
        logits = (Es @ Ed.transpose(0, 1)) / (math.sqrt(e) * tau)    # (N, N)
        N = logits.size(0)
        k = int(self.graph_topk)
        if 0 < k < N:
            v, idx = torch.topk(logits, k, dim=-1)
            masked = torch.full_like(logits, float('-inf'))
            masked.scatter_(-1, idx, v)
            logits = masked
        return torch.softmax(logits.float(), dim=-1)

    # ---- 时间 Token（逐节点，节点作 batch 维） ----
    def _temporal_tokens(self, x, phi_seq, M, tod=None, dow=None):
        B, T, N, C = x.shape
        obs = self.t_obs(x)                                          # (B,T,N,D)
        phi_b = phi_seq.unsqueeze(2).expand(B, T, N, phi_seq.size(-1))   # Φ 广播到节点
        m_b = M.unsqueeze(0).unsqueeze(0).expand(B, T, N, M.size(-1))    # m_n 广播到 B,T
        phys = self.t_phys(torch.cat([phi_b, m_b], dim=-1))         # (B,T,N,D)
        parts = [obs, phys]
        if self.use_time_features and tod is not None and dow is not None:
            e_time = self.tod_emb(tod) + self.dow_emb(dow)          # (B,T,D)
            # AMP 下 obs/phys 经 Linear 已是 bf16/fp16，而 Embedding 输出仍是 fp32；
            # torch.cat 要求各分量 dtype 一致，这里把时间嵌入对齐到 obs 的 dtype，
            # 避免 use_time_features + amp 同时开启时在下面的 cat 处报 dtype 不匹配。
            # 不开 AMP（全程 fp32）时这行是 no-op。
            e_time = e_time.to(obs.dtype)
            parts.insert(1, e_time.unsqueeze(2).expand(B, T, N, -1))
        Z = self.t_proj(torch.cat(parts, dim=-1))                   # (B,T,N,d)
        return Z.permute(0, 2, 1, 3).reshape(B * N, T, self.hidden_dim)  # (B*N,T,d)

    # ---- 空间 Token（每节点窗口时间聚合 + 静态先验 + 窗口物理摘要 φ_T） ----
    def _spatial_tokens(self, x, M, phi_last):
        B, T, N, C = x.shape

        if self.spatial_encoder_type == 'gcn_pool':
            # ★ GCN 处理全部 12 步 + 均值池化，完全不用 GRU。
            #   跟 gru 路径的核心区别：gru 路径只在"输入级"做一次浅层图卷积
            #   (融合原始观测)，之后交给 GRU 压缩时间；这里是多层图卷积
            #   (堆叠感受野，能看到2跳、3跳邻居)贯穿全部12个时间步，
            #   每一步都做空间聚合，最后对时间维做均值池化压缩成一个向量——
            #   时间维度的压缩方式从"GRU的门控记忆"换成了"简单平均"。
            h = self.gcn_in_proj(x)                                  # (B,T,N,D)
            if self.A_road is not None:
                A = self.A_road.to(x.device)                        # (N,N)
                for layer in self.gcn_pool_layers:
                    h_agg = torch.einsum('nm,btmd->btnd', A, h)      # 空间聚合(每个时刻独立)
                    h = h + torch.relu(layer(h_agg))                 # 残差 + 非线性，逐层堆叠感受野
            window_obs = h.mean(dim=1)                                # (B,N,D) 时间维均值池化
        else:
            # ---- gru 路径: 浅层GCN(C维,快) + GRU(C→D,快) ----
            if self.A_road is not None:
                A = self.A_road.to(x.device)
                x_agg = torch.einsum('nm,btmc->btnc', A, x)
                x_gcn = self.spatial_gcn(x_agg)
                x = x + x_gcn
            x_bn_tc = x.permute(0, 2, 1, 3).reshape(B * N, T, C)
            _, h_last = self.s_window_gru(x_bn_tc)
            window_obs = h_last.squeeze(0).reshape(B, N, -1)

        node = torch.sigmoid(self.node_table).unsqueeze(0).expand(B, N, -1)  # (B,N,D)
        phys = self.s_phys(M).unsqueeze(0).expand(B, N, -1)                  # (B,N,D)
        # φ_T 是整段窗口经 Koopman 演化后的物理状态摘要，广播到所有节点，
        # 与"观测窗口摘要"互补(前者是数据驱动的时序聚合，后者是物理先验的窗口摘要)。
        traj = self.s_traj(phi_last).unsqueeze(1).expand(B, N, -1)           # (B,N,D)
        return self.s_proj(torch.cat([window_obs, node, phys, traj], dim=-1))  # (B,N,d)

    # ---- 时间 LLM 前向(带节点分块，控制显存) ----
    def _run_temporal(self, Z, A_time, B, N):
        # Z: (B*N,T,d)；A_time: (B,T,T) 或 None
        # 这里改回"提前一次性物化 A_exp=(B*N,T,T)，chunk 时直接切片"的写法。
        # 之前想省这一步物化的显存(试图按 batch 边界推算 chunk 对应哪几个 b)，
        # 但 temporal_node_chunk(默认2048) 不一定能整除 N，会导致某个 batch
        # 的 N 个节点被切进两个不同 chunk 里，按 b_start/b_end 反推 batch
        # 索引的算法在这种情况下完全对不上行数，是真实的边界bug。
        # 重新算过：A_exp 物化只有 B*N*T*T*4字节，B=64/N=170/T=12 下约 6MB，
        # 相对于整个模型的激活值显存可以忽略不计，不值得为了省这点显存
        # 承担 chunk 边界不对齐的风险，所以直接物化最简单也最安全。
        BN, T, d = Z.shape
        A_exp = A_time.repeat_interleave(N, dim=0) if A_time is not None else None  # (B*N,T,T)
        chunk = self.temporal_chunk if self.temporal_chunk > 0 else BN
        outs = []
        for s in range(0, BN, chunk):
            e = min(s + chunk, BN)
            a = A_exp[s:e] if A_exp is not None else None    # (chunk,T,T)，与 Z[s:e] 行对齐
            h = self.temporal_llm(Z[s:e], A_time=a)          # (chunk,T,d)
            outs.append(h[:, -1, :])                         # 取末时刻 -> (chunk,d)
        return torch.cat(outs, dim=0)                         # (B*N,d)

    # --------------------------------------------------------------------- #
    def forward(self, x, tod=None, dow=None):
        """
        x:   (B, T, N, C)
        tod/dow: 可选，(B,T) 的一天时间片/星期几索引(仅 use_time_features 时使用)
        返回: pred (B, output_len, N, C), loss_koopman(标量)
        """
        B, T, N, C = x.shape
        d = self.hidden_dim

        # ★ 一阶差分特征: 告诉模型"流量在涨还是在跌"
        diff = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        x_aug = torch.cat([x, diff], dim=-1)       # (B,T,N,2C)

        # ---- 3.1 Koopman ----
        # 谱矩阵 + einsum 重构 + 三个 loss)再把结果全部清零，白算一遍。
        # 现在直接构造零张量、完全跳过 Koopman 前向。
        if self.no_koopman:
            K = self.koopman.koopman_dim
            phi_seq = x.new_zeros(B, T, K)
            phi_last = x.new_zeros(B, K)
            M = x.new_zeros(N, K)
            loss_koopman = x.new_zeros(())
        else:
            ko = self.koopman(x)
            phi_seq = ko['phi_seq']          # (B,T,K)
            phi_last = ko['phi_last']        # (B,K)
            M = ko['spatial_modes']          # (N,K)  空间动力学模态 P_S
            loss_koopman = ko['loss']

        # ---- 物理注意力上下文(no_physics_attn / no_koopman 时置 None -> 纯内容注意力) ----
        use_phys_attn = not (self.no_physics_attn or self.no_koopman)
        # PhyTime 需要块对角 Koopman 幂矩阵 Λ^p（p=0..T-1）来度量时间一致性(见 _build_phytime)
        A_time = None
        if use_phys_attn:
            Kpow = self.koopman.koopman_power_matrices(T, device=x.device, dtype=torch.float32)
            A_time = self._build_phytime(phi_seq, Kpow)
            # A_learn 每次 forward 只用一次，直接算即可。之前那个基于
            # node_table[0,0].item() 的缓存既每步强制 GPU→CPU 同步，又因为
            # 键不含 M/投影权重而有"拿上一步 M 建的旧图"的静默错值风险，去掉更稳。
            A_learn = self._build_learn_graph(M)
            A_road = self.A_road.to(x.device) if self.A_road is not None else None
        else:
            A_learn = A_road = None

        # ---- 3.2 时间分支 ----
        Zt = self._temporal_tokens(x_aug, phi_seq, M, tod=tod, dow=dow)  # 用2C维
        H_T = self._run_temporal(Zt, A_time, B, N).reshape(B, N, d)    # (B,N,d)

        # ---- 3.2 空间分支 ----
        Zs = self._spatial_tokens(x_aug, M, phi_last)                    # 用2C维 现在带 φ_T
        H_S = self.spatial_llm(Zs, A_learn=A_learn, A_road=A_road)     # (B,N,d)

        # ---- 3.3 时空融合 ----
        loss_moe = H_T.new_zeros(())
        if self.st_moe is not None and not self.no_st_moe:
            # 获取 regime 信息（如果 Koopman 提供了的话）
            regime = None
            if not self.no_koopman and 'regime_probs' in ko:
                regime = ko['regime_probs']   # (B, R)
            H_fused, loss_moe, _routing_info = self.st_moe(
                H_T, H_S, phi_last, regime=regime
            )
        else:
            H_fused = 0.5 * (H_T + H_S)                                # (B,N,d)

        # ---- 3.4 预测头 ----
        pred = self.output_proj(H_fused).reshape(B, N, self.output_len, C)
        pred = pred.permute(0, 2, 1, 3).contiguous()                  # (B,τ,N,C)

        # 总辅助损失 = Koopman loss + MoE 辅助损失
        total_aux_loss = loss_koopman + self.moe_loss_weight * loss_moe

        # ★ skip 连接: 主干残差 + persistence 线性外推(都在 z-score 空间)
        skip = self.skip(x.permute(0, 2, 3, 1))          # (B,N,C,T) -> (B,N,C,τ)
        pred = pred + skip.permute(0, 3, 1, 2)            # (B,τ,N,C)

        return pred, total_aux_loss

    # --------------------------------------------------------------------- #
    def param_groups(self, lr_new: float, lr_gpt2: float, weight_decay: float):
        """
        把可训练参数分成 4 组交给 AdamW：{new, gpt2} × {decay, nodecay}。
          - new  : 除 GPT-2 内部外的所有新模块(Koopman、token 投影、预测头、
                   门控、node_table 等)，用较大的 lr_new。
          - gpt2 : GPT-2 主干中解冻的部分(LayerNorm、位置编码 wpe、最后 U 层
                   block)，用较小的 lr_gpt2，避免早期大梯度把预训练权重带偏。
          - decay / nodecay: 1D 参数(bias / LayerNorm / 门控向量 / 标量)和嵌入表
                   不做 weight decay(标准做法)；只有 2D+ 的真实权重矩阵才 decay。
                   —— 之前所有参数一律 decay，会把门控 logit 往 0(σ=0.5)拉、
                   抹平 node_table 身份，属于隐性 bug，这里修正。

        写在模型内部而非 main.py 里，是因为 GPT-2 参数散落在 temporal_llm 和
        spatial_llm 的 blocks/wpe/ln_f 里，从外部区分容易漏。
        """
        # GPT-2 主干里的参数：blocks + wpe + ln_f，这些都在两个 physics-llm 子模块里
        gpt2_param_ids = set()
        for llm in (self.temporal_llm, self.spatial_llm):
            mods = [llm.blocks]
            if llm.wpe is not None:
                mods.append(llm.wpe)
            if llm.ln_f is not None:
                mods.append(llm.ln_f)
            for m in mods:
                for p in m.parameters():
                    gpt2_param_ids.add(id(p))

        def _no_decay(name, p):
            # 1D 参数(bias / LayerNorm 权重 / 逐层门控向量 gate_w·gate_g·gate_beta /
            # 标量 log_gamma·graph_log_tau) 一律不做 weight decay —— 这是标准做法。
            # 之前把 decay 加到门控 logit 上，等于把混合比例往 σ(0)=0.5 拉，
            # 悄悄和精心设的 -1.5 初始化(偏向内容注意力)对着干。
            if p.ndim <= 1:
                return True
            low = name.lower()
            # 嵌入表(节点身份 node_table / 位置编码 wpe / ToD·DoW 嵌入) 也不 decay，
            # 否则把它们往 0 拉会抹平"身份"信息。
            for kw in ('emb', 'wpe', 'node_table'):
                if kw in low:
                    return True
            return False

        groups = {
            'new_decay':    {'params': [], 'lr': lr_new,  'weight_decay': weight_decay, 'name': 'new_decay'},
            'new_nodecay':  {'params': [], 'lr': lr_new,  'weight_decay': 0.0,          'name': 'new_nodecay'},
            'gpt2_decay':   {'params': [], 'lr': lr_gpt2, 'weight_decay': weight_decay, 'name': 'gpt2_decay'},
            'gpt2_nodecay': {'params': [], 'lr': lr_gpt2, 'weight_decay': 0.0,          'name': 'gpt2_nodecay'},
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            prefix = 'gpt2_' if id(p) in gpt2_param_ids else 'new_'
            suffix = 'nodecay' if _no_decay(name, p) else 'decay'
            groups[prefix + suffix]['params'].append(p)
        # 丢掉空组(例如 fallback 模式下没有 gpt2 组)，AdamW 只收到非空组。
        return [g for g in groups.values() if len(g['params']) > 0]

    # --------------------------------------------------------------------- #
    def parameter_summary(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        g_spatial, beta_spatial = self.spatial_llm.gate_values()
        g_temporal = self.temporal_llm.gate_values()
        info = {
            'total_params': total,
            'trainable_params': trainable,
            'using_real_gpt2': bool(self.spatial_llm.using_real_gpt2),
            'hidden_dim': self.hidden_dim,
            # 兼容旧日志字段：报告空间分支逐层门控的均值
            'gate_g_graph': float(g_spatial.mean().item()),
            'gate_beta_content_physics': float(beta_spatial.mean().item()),
            # 额外的逐层可解释性信息(不影响旧代码)
            'spatial_g_per_layer': [round(float(v), 4) for v in g_spatial.tolist()],
            'spatial_beta_per_layer': [round(float(v), 4) for v in beta_spatial.tolist()],
            'temporal_g_per_layer': [round(float(v), 4) for v in g_temporal.tolist()],
            # ST-MoE 信息
            'st_moe_enabled': self.st_moe is not None and not self.no_st_moe,
        }
        if self.st_moe is not None:
            moe_params = sum(p.numel() for p in self.st_moe.parameters())
            info['st_moe_params'] = moe_params
            info['st_moe_top_k'] = self.st_moe.top_k
        return info

    def _build_phytime(self, phi_seq, Kpow):
        return self._original_build_phytime(phi_seq, Kpow)

    def _build_learn_graph(self, modes):
        return self._original_build_learn_graph(modes)
