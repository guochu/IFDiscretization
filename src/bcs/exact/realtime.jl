# =============================================================================
# bcs/exact/realtime.jl —— exact_bcs_Δt：BCS 浴实时 Keldysh 严格 IF 核（粒子字典）
#
# 【消费契约 = 冻结核字面放置语义（= GTEMPO AnomalousPairing 四键消费）】
#   两味 d↑/d↓ 皆物理粒子：ρ₀ 真空、两带门相位 e^{−iε_d·t}；
#   uu → (ā↑, a↑)、dd → (ā↓, a↓)、ud → (ā↑, ā↓)（对产生）、du → (a↓, a↑)（对湮灭）；
#   跨支 Keldysh 负号**构造期收编**（2026-12-04 statistics-parameter plan §3.4：
#   pt 乘 `_keldysh`，容器块 = Keldysh 内嵌形，与费米严格核/冻结核同约定）。
#   下游零特例：PartialIF 装配走冻结核的同一 `_fullfactor` 路由，零符号直读。
#
# 构造（全 Gaussian，闭式——对 Fock 精确提取机器精度，金标准「闭式 cell / 结构化↔稠密」）：
#   ① cell：物理变量的相干态重叠 ⟨−γ̄'|e^{−iδt·H_cell}|γ⟩ = c₀·exp(Q)，
#      Q = γ̄'uγ + ½γ̄'vγ̄' + ½γwγ（闭式见 exactif_util.jl `_formb_gauss_cell`）；
#      H_cell = 星形耦合（杂质槽 ε=0）+ 浴 Σ_k[ε_k(n_P+n_Q) + Δ(P†Q† + QP)]。
#      ⚠️ 实时轴上该重叠是 Gaussian（虚时 e^{−βH} 的不是）。
#   ② 热边：配对浴 Gibbs 态的 double overlap ⟨−κ̄|e^{−βH_B}|κ⟩ **是** Gaussian，
#      逐对取其二次部分置于 (前向首位置 outs × 后向首位置 ins)，无需辅助模式。
#      2026-12-12 起按**配平写法**装配（`_bcs_pair_edge`：权重相对偶宇称基态、热边腿对角
#      合同）——β = Inf 与任意大的有限 β 都不出 Inf / NaN。
#   ③ 浴块沿轮廓 = 块三对角（轮廓位置块：outs 2K + ins 2K）+ 热边角块：
#      `_formb_chain_schur`（逐块部分主元 LU + Woodbury，O(N·K³)；配平模式 = 满测度链 +
#      4nb 列 Woodbury）。
#   ④ 接口 Schur 消浴：G = antisym(E + C·B⁻¹·Cᵀ)，核 = −antisym(G⁻¹) 逐块读出
#      （conj ↔ eta、plain ↔ bar——与费米 FormB 核同一套读出规则）。
#
# 契约三件套（族标准 = fermions/exact/real.jl exact_fermionic_Δt docstring）：
#   ① 纯耦合项 ✓（H_cell 无 ε_d；μ≠0 拒绝）；
#   ② 严格性：冻结核字面放置消费的轮廓收缩 == 同调度直接 Trotter 离散链的迹
#      （ED 端到端证书 = 金标准 bcs_realtime.jl：Z≡1、n̄↑、n̄↓、⟨d↓d↑⟩、
#      ⟨d†↑d†↓⟩ 对 Fock ED，一般谱 × 实/复 Δ × orders 1/2）；
#   ③ 归一：Z = 轮廓收缩 × normdelta，normdelta = ν·Pf(G)，
#      ν = |c₀|^{2N}·a_edge·|Pf(B)|/Z_B（= 离散链浴配分函数 / 精确浴配分函数；
#      a_edge = Π_k⟨00|e^{−βH_k}|00⟩，Z_B = Π_k Tr e^{−βH_k}）；配平写法下恒等于
#      ν = |c₀|^{2N}·|Pf(B̃)|·∏_k f_k（对数相加，见 exact_bcs_Δt 函数体注释）。
#      Δ=0 锚：uu == dd == 费米核（谱 ε）逐位、ud = du ≡ 0、ν = ν_ferm²；
#      V→0 极限：核平凡、ν → 1。
#
# 历史：2026-11-25 的 Nambu 翻倍链版本（↓ 味 = 空穴模式 X，只可按 X 契约消费）
# 经用户裁决于 2026-11-26 退役——下游需要冻结核式直接消费；旧实现 @ git 82a2368。
# =============================================================================

"BCS 接口槽（c = 1..N × 支 × 味(1=↑,2=↓) × (out, in)，1-based 局部索引）：
前向槽 out = 级 c 的 bra、in = 级 c−1 的 ket；后向槽对调层级。"
_ifslot2(c::Int, br::Symbol, fl::Int, io::Symbol) =
    8 * (c - 1) + (br === :+ ? 1 : 5) + (fl === 1 ? 0 : 2) + (io === :out ? 0 : 1)

"谱离散（与费米严格核同源）：K 个离散浴模 (εs, Vs)——连续谱 GL-M 求积节点、
离散谱物理模式直取、死模剔除。μ≠0 拒绝（BCS 只支持 μ=0）。"
function _bcs_modes(f::AbstractBoundedFunction; μ::Real=0, gfsolver::ToulouseSolver=EDToulouseSolver(64))
    iszero(μ) || throw(ArgumentError("BCS 浴只支持 μ=0（μ = $μ）"))
    Es, Vsq, wΓ = _quad_nodes(f, μ, _nbath(gfsolver))
    keep = wΓ .> 0
    εs = Es[keep]
    Vs = Vsq[keep]
    K = length(εs)
    K >= 1 || throw(ArgumentError("谱在支撑上的积分为零（或非正）"))
    return εs, Vs
end

"cell 二次型与真空振幅：cell 模式（交错）1 = d↑、2 = d↓、2k+1 = P_k、2k+2 = Q_k。
δt < 0 即后向 cell ⟨−γ̄'|U†|γ⟩。|c₀|² → 0 = 相干态图表奇异（孤立 δt），拒绝。"
function _bcs_cell(εs::AbstractVector, Vs::AbstractVector, Δ::Number, δt::Real)
    K = length(εs)
    M = 2K + 2
    h = zeros(ComplexF64, M, M)
    D = zeros(ComplexF64, M, M)
    for k in 1:K
        h[1, 2k+1] = h[2k+1, 1] = Vs[k]                 # d↑ ↔ P_k
        h[2, 2k+2] = h[2k+2, 2] = Vs[k]                 # d↓ ↔ Q_k
        h[2k+1, 2k+1] = h[2k+2, 2k+2] = εs[k]
        D[2k+1, 2k+2] = Δ                               # 配对 P_k†Q_k†（D 反对称）
        D[2k+2, 2k+1] = -Δ
    end
    u, v, w, c0sq = try
        _formb_gauss_cell(h, D, δt)
    catch e
        e isa SingularException || rethrow()
        throw(ArgumentError("cell 相干态图表奇异（Bogoliubov 块不可逆）：δt = $δt 落在真空振幅零点附近，请换 N/δt"))
    end
    (isfinite(c0sq) && c0sq > 1e-13) || throw(ArgumentError(
        "cell 真空振幅 |c₀|² = $c0sq 过小（相干态图表奇异）：请换 N/δt"))
    return u, v, w, c0sq
end

"单对 (P,Q) 的 Gibbs 指数 e^{−βH_k}（基 |00⟩,|P⟩,|Q⟩,|11⟩；
H_k = ε(n_P+n_Q) + ΔP†Q† + Δ̄QP，偶宇称块 = ε·I + T，T = [[−ε, Δ̄],[Δ, ε]]，T² = E²·I，
E = √(ε² + |Δ|²)）。谱投影子形式（数值稳定，见函数体注释）。

**未配平写法**（未除真空权重，但 e^{−βε}、e^{βE} 在低温下溢出：β|ε| ≳ 709）——`exact_bcs_Δt`
自 2026-12-12 起改走配平的 `_bcs_pair_edge`；本函数保留作它的测试锚（bcs_realtime.jl T0 对
Fock 矩阵指数、lowtemp_realtime.jl L7 逐对比值），只在小 / 中等 β 下使用。"
function _bcs_pair_gibbs(ε::Real, Δ::Number, β::Real)
    E = sqrt(ε^2 + abs(Δ)^2)
    x = β * E
    # 谱投影子形式：e^{−β·T} = e^{−x}·P₊ + e^{x}·P₋，P± = (I ± T/E)/2——系数恒正，
    # 负能量模（ε < 0）下 cosh + (ε/E)·sinh 形式的灾难性抵消在此消失
    T = E == 0 ? zeros(ComplexF64, 2, 2) : ComplexF64[-ε conj(Δ); Δ ε] ./ E
    Pp = (Matrix{ComplexF64}(I, 2, 2) .+ T) ./ 2
    Pm = (Matrix{ComplexF64}(I, 2, 2) .- T) ./ 2
    ev = exp(-β * ε) .* (exp(-x) .* Pp .+ exp(x) .* Pm)
    g = zeros(ComplexF64, 4, 4)
    g[1, 1] = ev[1, 1]; g[1, 4] = ev[1, 2]; g[4, 1] = ev[2, 1]; g[4, 4] = ev[2, 2]
    g[2, 2] = g[3, 3] = exp(-β * ε)
    return g
end

"""
    _bcs_pair_edge(ε, Δ, β) -> (s2, corner, vout, win, f)

单个 BCS 对 (P, Q) 的热边在**配平写法**下的条目（2026-12-12；`exact_bcs_Δt` 的热边，机制与费米核
`exact_fermionic_Δt` 同款，见 `_formb_chain_schur_batched` docstring）。未配平写法把 Gibbs double
overlap 除以真空权重 a = ⟨00|e^{−βH_k}|00⟩：低温下 a ≪ 其它权重（Δ = 0、ε < 0 时 a = 1 而 g₂₂ = e^{|βε|}），
角块 g₂₂/a 与反常项 g₄₁/a 发散，配分因子的 a_edge、Z_B、|Pf(B)| 各自溢出；β = Inf 时 e^{−βH_k} 是 Inf/NaN。

这里把该对的四条热边腿（首位置 out 的 P、Q 与末位置 in 的 P、Q）按 s = √s2 做对角合同，并把全部权重
换成**相对偶宇称基态**的值（奇态权重 t = e^{−βE}，β = Inf 给 0）——整体标度在全部返回量里相消：

| 返回量 | 取值 | 去向 |
|---|---|---|
| `s2` | a/N，N = a + g₂₂ + abs(g₄₁) | 热边腿缩放的平方（两端测度条目 −1 → −√s2） |
| `corner` | g₂₂/N | 角块 (P,P)、(Q,Q) |
| `vout` / `win` | g₄₁/N、−g₁₄/N | 首位置 out-out、末位置 in-in 的反常项 |
| `f` | N²/(a·Z)，Z = a + 2g₂₂ + g₄₄ = Tr e^{−βH_k} | 配分比记账：ν = abs(c₀)^(2N)·abs(Pf(B̃))·∏f |

Δ = 0 走因子化分支（两个独立费米模：s2 = 1 − n、corner = n、f = 1，n = fermidirac(β, ε)）——一般分支在
β = Inf 的占据对上恒为 0/0；a 下溢为 0 的对（abs(Δ) ≲ 1e-154，数值上就是 Δ = 0）同样走它。
"""
function _bcs_pair_edge(ε::Real, Δ::Number, β::Real)
    factorized() = (s2=fermidirac(β, -ε), corner=fermidirac(β, ε), vout=0.0 + 0.0im, win=0.0 + 0.0im, f=1.0)
    iszero(Δ) && return factorized()
    E = sqrt(ε^2 + abs2(Δ))
    t = exp(-β * E)                                       # 奇态 |P⟩、|Q⟩ 相对偶宇称基态的权重
    d2 = abs2(Δ)
    Pm11 = ε < 0 ? d2 / (2E * (E - ε)) : (1 + ε / E) / 2  # P₋[1,1] = (1 + ε/E)/2，ε < 0 时改写免相消
    Pm22 = ε > 0 ? d2 / (2E * (E + ε)) : (1 - ε / E) / 2  # P₋[2,2] = (1 − ε/E)/2，ε > 0 时改写免相消
    u = 1 - t^2
    a = Pm11 + (1 - Pm11) * t^2                           # |00⟩ 权重 = P₋[1,1] + t²·P₊[1,1]，P₊ = (I + T)/2 = I − P₋
    g41 = -Δ / (2E) * u                                   # ev[2,1] = P₋[2,1] + t²·P₊[2,1]，P₊ 的非对角元与 P₋ 反号
    g14 = -conj(Δ) / (2E) * u
    g44 = Pm22 + (1 - Pm22) * t^2
    a > 0 || return factorized()
    N = a + t + abs(g41)
    return (s2=a / N, corner=t / N, vout=g41 / N, win=-g14 / N, f=N^2 / (a * (a + g44 + 2t)))
end

# cycle / sparse: real-contour schedule and normalized bath-state boundary.
function _bcs_realtime_backend(f; β, N, t, Δ, μ, gfsolver, backend)
    _realtime_validate(β,N,t)
    es,ev = _bcs_spectral_data(f,Δ,μ,gfsolver)
    K = length(es)
    K > 0 || throw(ArgumentError("bath spectrum has zero integral"))
    u = _gaussian_gate(ev,im*t/N)
    gates = vcat(fill(u,N),fill(Matrix(u'),N))
    bath = eigen(Hermitian([diagm(es) Δ*Matrix{ComplexF64}(I,K,K);
                            conj(Δ)*Matrix{ComplexF64}(I,K,K) -diagm(es)]))
    n = bath.vectors * Diagonal(fermidirac.(Float64(β),bath.values)) * bath.vectors'
    nbar = bath.vectors * Diagonal(fermidirac.(Float64(β),.-bath.values)) * bath.vectors'
    H,la,phase = _gaussian_coherent(gates, 2, backend; boundary=(left=nbar, right=n))
    # Forward/backward PH constant phases cancel. The seam already includes ZB.
    channels,nd = _bcs_gaussian_dual(H,la,phase,0.0)
    uu,ud,du,dd = map(d -> _realtime_container(d,N),channels)
    return BCSCorrelationFunction(;uu,ud,du,dd),nd
end

"""
    exact_bcs_Δt(f; β, N, t, Δ=0, μ=0, gfsolver=EDToulouseSolver(64))
        -> (BCSCorrelationFunction{ExactRealCorrelationFunction{Fermion}}, normdelta)

BCS（超导）浴严格 IF 核（实时 Keldysh 轮廓）——**纯耦合项严格核**（exact 核族统一契约，
见 exact_fermionic_Δt docstring；构造见文件头注）。

# 契约
1. **核 = 纯耦合项**：核内只含 BCS 浴（离散模 (ε_k, V_k) 的配对二次型
   Σ_k[ε_k(n_P+n_Q) + Δ(P†Q† + QP)]）+ 杂质-浴耦合（谱 `f` 经 `gfsolver` 离散；
   杂质双味 d↑/d↓ 各以其味耦合浴，杂质槽不配对）与热力学 β——不含任何杂质
   哈密顿量信息（无 ε_d、无劈分阶数、无 kick 相位）。μ≠0 抛 `ArgumentError`。
2. **消费契约 = 冻结核字面放置语义**（= GTEMPO AnomalousPairing 四键消费）。
   两味皆物理粒子（ρ₀ 真空、两带门相位 e^{−iε_d·t}）：

   | 容器字段 | 消费腿对 | 物理含义 |
   |---|---|---|
   | `uu` | (ā↑, a↑) | 正常（↑ 味） |
   | `dd` | (ā↓, a↓) | 正常（↓ 味） |
   | `ud` | (ā↑, ā↓) | 对产生 d†↑d†↓ |
   | `du` | (a↓, a↑) | 对湮灭 d↓d↑ |

   跨支 Keldysh 负号构造期收编（容器块 = Keldysh 内嵌形，`branch`/字段直读即
   IF 指数系数，2026-12-04 §3.4）。此契约下的轮廓收缩 = 同调度
   **直接 Trotter 离散链的迹，机器精确**（消费参考实现 = 包内金标准
   `test/exact/_worldline.jl` 的 `bcs_worldline_particle`；ED 端到端证书 =
   `test/exact/bcs_realtime.jl`）。
3. **归一契约**：`Z = 轮廓收缩 × normdelta`（比值观测量严格相消）；
   `normdelta = ν·Pf(G)`，ν = |c₀|^{2N}·a_edge·|Pf(B)|/Z_B
   （文件头注；离散链浴配分函数 / 精确浴配分函数；配平求值见函数体注释）。Δ=0 锚：`uu` == `dd` ==
   费米核（谱 ε）逐位、`ud = du ≡ 0`、ν = ν_ferm²。
4. **裸核契约（2026-11-28）**：与费米严格核同款（exact_fermionic_Δt docstring
   契约 4）——Schur 装配吸收的 −1 接口分辨率单位（幂零像 `exp(−x̄x)`，逐
   胞 c = 1..N 逐支逐**味**）构造期就地扣除，只落正常通道 `uu`/`dd` 的
   同支等时对角（反常键 (ā↑,ā↓)/(a↓,a↑) 无 plain-pair 位、无吸收）；消费者
   **不得**再乘接口分辨率反测度（compact 标定 `counter_c = +1` 已随裸核
   契约退役）。

# 后端
通过 `EDToulouseSolver(nbath; backend=:cycle)` 选择消浴算法；
可选 `:formb`、`:cycle` 和 `:sparse`，默认 FormB。
cycle / sparse 在内部使用下自旋粒子—空穴变量消浴，再转换回本接口的
物理粒子四通道；消费者不需要改变。两者使用占据数归一化热边，支持
β=0/Inf，分别进行小矩阵闭合递推和大稀疏图求解；中间闭合或对偶矩阵
奇异时可能失败，不自动回退。以下构造与温度范围细节描述 FormB 路线。

# 构造（粒子字典 FormB 链，文件头注）
接口槽 8N（每 cell 每支 4 槽 × 味 × (out,in)）+ 浴块（2N+1 个轮廓位置 × 4K 腿）
经 cell Gaussian 重叠缝合、热边（Gibbs double overlap 二次部分）进浴块；
结构化 Schur 消浴块 `G = antisym(E + C·B⁻¹·Cᵀ)`，读矩阵 `−antisym(G⁻¹)`
逐块读出四块。腿基与费米核同构：块下标 c = 1..N ↔ cell c（= 消费侧格点的片号 c），
容器**没有零占位点**（2026-11-30 去零占位；此前 = N+1 点、点 1 恒零，消费侧要取子块
[2:N+1, 2:N+1]）——消费侧直接拷块；开放端恒等窗（若有）在容器之外、不携带核。
离散谱（DiracDelta/DiscreteSpectrum）物理模式直取；连续谱 GL-M 求积节点离散。
复 Δ 允许。

# 温度范围（2026-12-12 热边配平）
β 取任意非负数，**含 `Inf`（零温；`BCSVacuum` / `discretebcsvacuum` 的 `bath.β` 就是
Inf）**，Δ = 0 与 Δ ≠ 0 都合法。热边条目由 `_bcs_pair_edge` 给出：逐对权重换成相对偶
宇称基态的值（奇态权重 e^{−βE}，β = Inf 给 0），四条热边腿做对角合同，配分因子 f_k 进
对数——全程没有会各自溢出的 a_edge / Z_B / abs(Pf(B)) 乘积。2026-12-12 之前热边除以
真空权重 a = ⟨00|e^{−βH_k}|00⟩：Δ = 0 的占据对上角块 = e^{|βε|}（β|ε| ≳ 709 即 Inf）、
Z_B = ∏(1+r)² 更早溢出（β·Σ_{ε<0}|ε| ≳ 355），β = Inf 时 NaN。金标准 = test/exact/lowtemp_realtime.jl。

# Δ=0 退化（金标准 T1/T2）
Δ=0 时 BCS 浴 = 两个**独立**费米浴（P_k、Q_k 同在 +ε_k）：`uu` == `dd` ==
费米核（谱 ε）逐位，`ud = du ≡ 0`，normdelta = 费米 normdelta²。
"""
function exact_bcs_Δt(f::AbstractBoundedFunction; β::Real, N::Int, t::Real,
                      Δ::Number=0, μ::Real=0,
                      gfsolver::ToulouseSolver=EDToulouseSolver(64))
    backend = _exact_backend(gfsolver, :formb, (:formb, :cycle, :sparse), :exact_bcs_Δt)
    backend === :formb || return _bcs_realtime_backend(f; β, N, t, Δ, μ, gfsolver, backend)
    N >= 1 || throw(ArgumentError("N ≥ 1（got N = $N）"))
    (isnan(β) || β >= 0) || throw(ArgumentError("β 须为非负数或 Inf（零温），got β = $β"))
    εs, Vs = _bcs_modes(f; μ=μ, gfsolver=gfsolver)
    K = length(εs)
    M = 2K + 2
    nb = 2K
    nb4 = 4K
    δt = Float64(t) / N
    u, v, w, c0sq = _bcs_cell(εs, Vs, Δ, δt)
    ub, vb, wb, _ = _bcs_cell(εs, Vs, Δ, -δt)           # 后向 cell = ⟨−γ̄'|U†|γ⟩
    # 轮廓位置 q = 1..Q（Q = 2N+1）：1..N = 前向级 0..N−1、N+1 = 迹级 N、
    # N+2..2N+1 = 后向级 N−1..0；块内腿序：1..2K = outs、2K+1..4K = ins
    Q = 2N + 1
    nif = 8N
    D = [zeros(ComplexF64, nb4, nb4) for _ in 1:Q]      # 位置对角块
    ℓ = [zeros(ComplexF64, nb, nb) for _ in 1:Q]        # 下块 (out,in) 象限（q ≥ 2）
    E = zeros(ComplexF64, nif, nif)                     # 接口块
    C = zeros(ComplexF64, nif, nb4 * Q)                 # 接口 × 浴耦合
    for q in 1:Q, m in 1:nb
        _formb_put!(D[q], m, nb + m, -1.0)              # Berezin 测度（out_m, in_m）
    end
    bleg(q, io, m) = (q - 1) * nb4 + (io === :out ? m : nb + m)
    "一个 cell 的条目放入 E / C / D / ℓ：qo = out 位置、qi = in 位置、iout/iin = 杂质
    out/in 腿号、flip = 迹端约定（含迹对浴 out 变量的条目取负，仅前向末 cell）"
    function place!(uu, vv, ww, qo, qi, iout, iin, flip)
        for a in 3:M, b in 3:M                         # (out 浴, in 浴)
            q = uu[a, b]
            abs(q) < 1e-18 && continue
            ℓ[qo][a - 2, b - 2] += flip ? -q : q
        end
        for a in 1:2, b in 3:M                         # (out 杂质, in 浴)
            q = uu[a, b]
            abs(q) < 1e-18 && continue
            C[iout(a), bleg(qi, :in, b - 2)] += q
        end
        for a in 3:M, b in 1:2                         # (out 浴, in 杂质)：A[out,in] 的转置位置
            q = uu[a, b]
            abs(q) < 1e-18 && continue
            C[iin(b), bleg(qo, :out, a - 2)] += flip ? q : -q
        end
        for a in 1:M, b in a+1:M                       # v：(out a, out b)；w：(in a, in b)
            oa = a ≥ 3
            ob = b ≥ 3
            q = vv[a, b]
            if abs(q) > 1e-18
                s = (flip && xor(oa, ob)) ? -q : q
                if oa && ob
                    _formb_put!(D[qo], a - 2, b - 2, s)
                elseif !oa && ob
                    C[iout(a), bleg(qo, :out, b - 2)] += s
                else
                    _formb_put!(E, iout(a), iout(b), s)
                end
            end
            q = ww[a, b]
            if abs(q) > 1e-18
                if oa && ob
                    _formb_put!(D[qi], nb + a - 2, nb + b - 2, q)
                elseif !oa && ob
                    C[iin(a), bleg(qi, :in, b - 2)] += q
                else
                    _formb_put!(E, iin(a), iin(b), q)
                end
            end
        end
        for a in 1:2, b in 1:2                         # (out 杂质, in 杂质)
            q = uu[a, b]
            abs(q) < 1e-18 && continue
            _formb_put!(E, iout(a), iin(b), q)
        end
    end
    for c in 1:N
        place!(u, v, w, c == N ? N + 1 : c + 1, c,
               b -> _ifslot2(c, :+, b, :out), b -> _ifslot2(c, :+, b, :in), c == N)
        place!(ub, vb, wb, 2N + 2 - c, c == N ? N + 1 : 2N + 1 - c,
               b -> _ifslot2(c, :-, b, :out), b -> _ifslot2(c, :-, b, :in), false)
    end
    # 热边（配平写法，2026-12-12；条目含义见 _bcs_pair_edge docstring）：逐对 Gibbs double overlap 的二次部分
    # （FormB 约定 ⟨−κ̄|e^{−βH_k}|κ⟩）——正常项 (κ̄, κ) → 角块 R̃（首位置 outs × 末位置 ins）；
    # (κ̄_P, κ̄_Q) → 首位置 out-out；(κ_P, κ_Q) → 末位置 in-in。浴模式号：P_k ↔ 2k−1、Q_k ↔ 2k。
    # 该对的四条热边腿按 √s2 缩放（对角合同），角块与反常项传缩放后的值；f 进配分比（见下方 ν）。
    R = zeros(ComplexF64, nb, nb)
    s2 = ones(nb)
    logf = 0.0
    for k in 1:K
        P, Qm = 2k - 1, 2k
        e = _bcs_pair_edge(εs[k], Δ, β)
        s2[P] = s2[Qm] = e.s2
        R[P, P] = e.corner
        R[Qm, Qm] = e.corner
        iszero(e.vout) || _formb_put!(D[1], P, Qm, e.vout)
        iszero(e.win) || _formb_put!(D[Q], nb + P, nb + Qm, e.win)
        logf += log(e.f)
    end
    X, ldetB = _formb_chain_schur(D, ℓ, R, collect(1:nb),
                                  collect((Q - 1) * nb4 + nb + 1:Q * nb4), Matrix(transpose(C));
                                  edge_scale=sqrt.(s2))
    eff = E + C * X
    G = (eff .- transpose(eff)) ./ 2
    Ginv = inv(G)
    GA = (Ginv .- transpose(Ginv)) ./ 2
    # ν：离散链浴配分函数 / 精确浴配分函数（见文件头注）。配平写法：B̃ = S·B·S ⟹ Pf(B̃) = det(S)·Pf(B)，
    # det(S) = ∏_k s_k⁴ = ∏ (a_k/N_k)² ⟹ a_edge·|Pf(B)|/Z_B = |Pf(B̃)|·∏ f_k，f_k = N_k²/(a_k·Z_k)；
    # 全程对数相加，不出现 a_edge / Z_B / |Pf(B)| 这类会各自溢出的乘积
    ν = c0sq^N * exp(ldetB / 2 + logf)
    sgn = -1                                            # FormB elim_sign：exp(−½jᵀG⁻¹j) 的整体负号
    # 四块读出（conj ↔ eta、plain ↔ bar）；块下标 c = 1..N ↔ cell c——容器腿基 = 胞号，
    # 无零占位点（2026-11-30 去零占位；此前 comprehension 跑 0:N、点 0 置零）
    function blk(grow::Function, gcol::Function)
        pt(i, b1, j, b2) = sgn * _keldysh(b1, b2) * GA[grow(i, b1), gcol(j, b2)]   # Keldysh 内嵌形（§3.4）
        return ExactRealCorrelationFunction{Fermion}(
            [pt(i, :+, j, :+) for i in 1:N, j in 1:N],
            [pt(i, :+, j, :-) for i in 1:N, j in 1:N],
            [pt(i, :-, j, :+) for i in 1:N, j in 1:N],
            [pt(i, :-, j, :-) for i in 1:N, j in 1:N])
    end
    out(c, br, fl) = _ifslot2(c, br, fl, :out)
    inn(c, br, fl) = _ifslot2(c, br, fl, :in)
    uu = blk((i, b) -> inn(i, b, 1), (j, b) -> out(j, b, 1))   # ā↑Δa↑ = −GA[↑eta_i, ↑bar_j]
    dd = blk((i, b) -> inn(i, b, 2), (j, b) -> out(j, b, 2))   # ā↓Δa↓
    ud = blk((i, b) -> inn(i, b, 1), (j, b) -> inn(j, b, 2))   # ā↑Δā↓（对产生）
    du = blk((i, b) -> out(i, b, 2), (j, b) -> out(j, b, 1))   # a↓Δa↑（对湮灭）
    # 裸核契约：Schur 装配吸收的 −1 接口分辨率单位（幂零像 exp(−x̄x)，逐胞
    # 逐支逐味；见 docstring 契约 4）构造期就地扣除——正常通道 uu/dd 的同支
    # 等时对角 +1（全部胞 c = 1..N，下标 1:size；ud/du 反常键无 plain-pair 位、无吸收）
    barefix(x::ExactRealCorrelationFunction) = begin
        pp = Matrix(x.G₊₊)
        mm = Matrix(x.G₋₋)
        for m in (pp, mm), p in 1:size(pp, 1)
            m[p, p] += 1.0
        end
        ExactRealCorrelationFunction{Fermion}(pp, x.G₊₋, x.G₋₊, mm)
    end
    return BCSCorrelationFunction(uu=barefix(uu), ud=ud, du=du, dd=barefix(dd)),
           ν * _formb_pfaffian(G)
end
