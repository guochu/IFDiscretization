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
# 构造（全 Gaussian，归一化接缝；对 Fock 精确——金标准 bcs_realtime.jl）：
#   ① 门：两带杂质接口 + 浴的均匀单粒子传播子 u = exp(−iδt·h₀)（内部粒子–空穴
#      变量下 d↑ 与 d↓†，门是 2(K+1) 阶，见 `_bcs_spectral_data`），前向 N +
#      后向 N；
#   ② 热边：配对浴 Gibbs 态的占据数矩阵（浴谱 BdG 本征基的 n 与 n̄），
#      `boundary=(left=n̄, right=n)` 进接缝——β = Inf 与任意大的有限 β 都不出
#      Inf / NaN；
#   ③ `_gaussian_coherent(gates, 2, backend; boundary)` 消浴（内部粒子–空穴
#      变量），`_bcs_gaussian_dual` 做部分粒子–空穴傅里叶变换 + 全反 Wick
#      变换转回**物理粒子四通道**，`_realtime_container` 逐通道出容器。
#
# 契约三件套（族标准 = fermions/exact/real.jl exact_fermionic_Δt docstring）：
#   ① 纯耦合项 ✓（门无 ε_d；μ≠0 拒绝）；
#   ② 严格性：冻结核字面放置消费的轮廓收缩 == 同调度直接 Trotter 离散链的迹
#      （ED 端到端证书 = 金标准 bcs_realtime.jl：Z≡1、n̄↑、n̄↓、⟨d↓d↑⟩、
#      ⟨d†↑d†↓⟩ 对 Fock ED，一般谱 × 实/复 Δ × orders 1/2）；
#   ③ 归一：Z = 轮廓收缩 × normdelta，normdelta 由 `_bcs_gaussian_dual` 给出
#      （浴归一化接缝行列式 × 高斯傅里叶 det(H)；内部 PH 常数相位与物理浴
#      配分函数在接缝处已合并）。Δ=0 锚：uu == dd == 费米核（谱 ε）逐位、
#      ud = du ≡ 0、ν = ν_ferm²；V→0 极限：核平凡、ν → 1。
#
# 历史：旧装配 = 块三对角 Schur 链消浴（2026-11-26 换代、2026-12-12 热边配平），
# 随 2026-12-25 后端收口退役——归一化接缝路线（:cycle/:global）自 2026-12-24
# 起与它逐值一致（test/exact/realtime_backends.jl），旧实现 @ git 8bb3905 及
# 更早；更早的 2026-11-25 Nambu 翻倍链版本 @ git 82a2368。
# =============================================================================

# cycle / global: real-contour schedule and normalized bath-state boundary.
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
3. **归一契约**：`Z = 轮廓收缩 × normdelta`（比值观测量严格相消）；normdelta
   由 `_bcs_gaussian_dual` 给出（浴归一化接缝行列式 × 高斯傅里叶 det(H)；
   内部 PH 常数相位与物理浴配分函数在接缝处已合并）。Δ=0 锚：`uu` == `dd` ==
   费米核（谱 ε）逐位、`ud = du ≡ 0`、normdelta = 费米 normdelta²。
4. **裸核契约（2026-11-28）**：与费米严格核同款（exact_fermionic_Δt docstring
   契约 4）——相干图表吸收的 −1 接口分辨率单位（幂零像 `exp(−x̄x)`，逐
   胞 c = 1..N 逐支逐**味**）在对偶层就地补回（`_bcs_gaussian_dual` 的 `+I`），
   只落正常通道 `uu`/`dd` 的同支等时对角（反常键 (ā↑,ā↓)/(a↓,a↑) 无 plain-pair
   位、无吸收）；消费者**不得**再乘接口分辨率反测度（compact 标定
   `counter_c = +1` 已随裸核契约退役）。

# 后端
通过 `EDToulouseSolver(nbath; backend=…)` 选择消浴算法：`:global`（缺省）与
`:cycle`。两者在内部使用下自旋粒子—空穴变量消浴，再转换回本接口的
物理粒子四通道；消费者不需要改变。两者使用占据数归一化热边，支持
β=0/Inf，分别进行小矩阵闭合递推和大稀疏图求解；中间接缝或对偶矩阵
奇异时可能失败，不自动回退。

# 腿基与谱
腿基与费米核同构：块下标 c = 1..N ↔ cell c（= 消费侧格点的片号 c），
容器**没有零占位点**（2026-11-30 去零占位）——消费侧直接拷块；开放端
恒等窗（若有）在容器之外、不携带核。离散谱（DiracDelta/DiscreteSpectrum）
物理模式直取；连续谱 GL-M 求积节点离散。复 Δ 允许。

# 温度范围
β 取任意非负数，**含 `Inf`（零温；`BCSVacuum` / `discretebcsvacuum` 的 `bath.β` 就是
Inf）**，Δ = 0 与 Δ ≠ 0 都合法。热边 = BdG 本征基的占据数矩阵（条目 O(1)；
2026-12-12 热边配平——此前未配平写法在低温下 e^{−βε} / e^{βE} 溢出，该历史
写法只存在于 2026-12-24 之前的 git 提交里）。金标准 = test/exact/lowtemp_realtime.jl。

# Δ=0 退化（金标准 T1/T2）
Δ=0 时 BCS 浴 = 两个**独立**费米浴（P_k、Q_k 同在 +ε_k）：`uu` == `dd` ==
费米核（谱 ε）逐位，`ud = du ≡ 0`，normdelta = 费米 normdelta²。
"""
function exact_bcs_Δt(f::AbstractBoundedFunction; β::Real, N::Int, t::Real,
                      Δ::Number=0, μ::Real=0,
                      gfsolver::ToulouseSolver=EDToulouseSolver(64))
    backend = _exact_backend(gfsolver, :exact_bcs_Δt)
    return _bcs_realtime_backend(f; β, N, t, Δ, μ, gfsolver, backend)
end
