# =============================================================================
# exact/real.jl —— exact_fermionic_Δt：实时 Keldysh 严格 IF 核（归一化接缝高斯消浴）
# 契约与构造见 exact_fermionic_Δt docstring；带踢算符忠实核不在本文件
#（其构造保存于 test/exact/_kicks_helper.jl，金标准测试专用）。
# 消浴共用原语（_keldysh/_quad_nodes/_realtime_validate）住 src/exact/gaussian_baths.jl；
# 消浴引擎（:cycle 递推 / :global 稀疏分解）住 src/exact/gaussian_cycle.jl、gaussian_sparse.jl。
# =============================================================================
# ------------------------------ 实时 ------------------------------

# cycle / global: real-contour schedule and normalized bath-state boundary.
function _normal_realtime_backend(f; β, N, t, μ, gfsolver, backend)
    _realtime_validate(β,N,t)
    es,ev = _normal_spectral_data(f,μ,gfsolver)
    isempty(es) && throw(ArgumentError("bath spectrum has zero integral"))
    u = _gaussian_gate(ev,im*t/N)
    gates = vcat(fill(u,N),fill(Matrix(u'),N))
    n = Matrix{ComplexF64}(Diagonal(fermidirac.(Float64(β),es)))
    nbar = Matrix{ComplexF64}(Diagonal(fermidirac.(Float64(β),.-es)))
    H,la,phase = _gaussian_coherent(gates, 1, backend; boundary=(left=nbar, right=n))
    d,nd = _normal_gaussian_dual(H,la,phase,0.0)
    return _realtime_container(d,N),nd
end

"""
    exact_fermionic_Δt(f; β, N, t, μ=0, gfsolver=EDToulouseSolver(64))
        -> (ExactRealCorrelationFunction, normdelta)

严格 IF 核（实时 Keldysh 轮廓）——**纯耦合项严格核**
（exact 核族的统一契约；Δt/Δτ/Δm 与 BCS 同族按此对齐）：

# 契约
1. **核 = 纯耦合项**：核内只含浴 + 杂质-浴耦合 h₀（谱 `f` 经 `gfsolver`
   离散的星形模）与热力学 β——**不含任何杂质哈密顿量信息**（无 ε_d、无
   劈分阶数、无 kick 相位）。IF 装配对一般杂质模型无假设（纯浴对象）。
2. **严格性语义**：消费侧（杂质演化**全部**走 K 链门 + Keldysh 折返 + ρ₀，
   **无接口反测度**）的轮廓收缩 = 同调度**直接 Trotter 离散链的迹，任意 ε_d
   机器精确**（消费参考实现 = GTEMPO `exactif_pipeline`；机器锚 = GTEMPO
   test/exactif 阶梯）。
3. **归一契约**：`Z = 轮廓收缩 × normdelta`（比值观测量严格相消）；
   normdelta 由消浴的对偶层给出（`_normal_gaussian_dual`：浴归一化接缝行列式
   × 高斯傅里叶变换的 det(H)，占据数写法全程无溢出项）。
4. **裸核契约（2026-11-28）**：核为**测度自由**（bare）二次型——消浴的相干
   图表在 (+,+)/(-,-) 同支等时对角接触位（逐胞 c = 1..N，逐支逐带）吸收一个
   −1 接口分辨率单位（幂零像 `exp(−x̄x) = 1 − x̄x`，挂接口结构、不挂
   浴模数/μ/β），对偶层就地补回（`_normal_gaussian_dual` 的 `+I`）⟹
   核在双线性型层**可加**（独立浴联合核 = 各浴核相加 + normdelta 相乘；同一带
   双浴与并集谱单构造的残差 = 胞内 [V_A,V_B] 换位 O(δt²) 离散约定差，探针
   debug/kernel_measure_subtraction/probe_bare.jl：残差 δt³ 幂律）。消费者
   **不得**再乘接口分辨率反测度（counter_c ±1 均错——2026-11-22 的 compact
   标定 `counter_c = +1` 随本裸核契约退役）。

# 后端
通过 `EDToulouseSolver(nbath; backend=…)` 选择消浴算法：`:global`（缺省；
全部浴变量联立成稀疏系统一次分解，强主元 + 批量三角回代）与 `:cycle`
（沿轮廓一圈累转移积、解浴维数接缝方程）。均返回相同的裸核与标量，
支持 β=0/Inf；接缝或对偶矩阵奇异时可能失败，不自动回退。

# 构造（归一化热边的相干高斯图；均匀门一次本征分解）
门 = 前向 N + 后向 N 的均匀单粒子传播子 `u = exp(−iδt·h₀)`（h₀ 本征相位
闭式重建），占据数归一化热边 `boundary=(left=n̄, right=n)` 进接缝
（`_normal_realtime_backend`），`_gaussian_coherent` 消浴得相干核 H，
`_normal_gaussian_dual` 做高斯傅里叶变换（det(H)、+I 补接口分辨率）
转反 Wick 字典，`_realtime_container` 按支重排出货。
独立稠密参照（O((KN)³) 时间，勿用于大规模）= 测试 helper
`test/exact/realtime_backends.jl::_rt_dense_oracle`。

# 腿基与谱
腿基 = 胞 c = 1..N × ± × (a, ā)（块下标 c ↔ cell c，= 消费侧格点的片号 c）。
容器**没有零占位点**（2026-11-30 去零占位；此前 = N+1 点、点 1 恒零，
消费侧要取子块 [2:N+1, 2:N+1]）——消费侧直接拷块即可；块值 = **Keldysh 内嵌形**
（2026-12-04 statistics-parameter plan §3.4：跨支相对号构造期收编，直拷即 IF 指数系数，
下游零符号处理）；开放端恒等窗（若有）在容器之外。
离散谱（DiracDelta/DiscreteSpectrum）物理模式直取——核对该离散链机器
精确；连续谱 gfsolver 求积节点离散（GL-M，收敛到连续极限）。

# 温度范围
β 取任意非负数，**含 `Inf`（零温；`FermionicVacuum` / `discretefermionicvacuum` 的
`bath.β` 就是 Inf）**，有占据模（ε_k < 0）也合法。热边按占据数形式装配
（boundary = n / n̄，条目 O(1)；2026-12-12 热边配平——此前未归一的 Gibbs
权重 e^{−βε} 在 β|ε| ≳ 709 溢出、有限 β 下 normdelta 相对误差随 β 指数增长，
该历史写法只存在于 2026-12-24 之前的 git 提交里）：低温下核块与 normdelta
都不溢出、不抵消。金标准 = test/exact/lowtemp_realtime.jl。

# 与带踢核的边界
带踢「算符忠实」核（核内携带杂质踢相位 x_k = e^{−iαε_d}，Z ≡ 1、观测量 =
门序列的精确收缩）**不属于本契约**——它违反纯耦合项要求（核依赖杂质
哈密顿量）。其构造保存于测试 helper（test/exact/_kicks_helper.jl），仅作
底层 W/Schur 数学的 Z≡1 锚。历史注：本函数 2026-11-22 前的无 kick 语义 =
顶点移位离散 Γ(W+(x−1)P₁)^N（ε_d ≠ 0 时 Z 偏离 1 O(δt)），已废弃。
"""
function exact_fermionic_Δt(f::AbstractBoundedFunction; β::Real, N::Int, t::Real,
                            μ::Real=0, gfsolver::ToulouseSolver=EDToulouseSolver(64))
    backend = _exact_backend(gfsolver, :exact_fermionic_Δt)
    return _normal_realtime_backend(f; β, N, t, μ, gfsolver, backend)
end
