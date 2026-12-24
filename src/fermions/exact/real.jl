# =============================================================================
# exact/real.jl —— exact_fermionic_Δt：实时 Keldysh 严格 IF 核（FormB 消元）
# 契约与构造见 exact_fermionic_Δt docstring；带踢算符忠实核不在本文件
#（其构造保存于 test/exact/_kicks_helper.jl，金标准测试专用）。
# FormB 消元原语（_formb_put!/_formb_qadd!/_formb_pfaffian/_quad_nodes）住
# src/exactif_util.jl（2026-11-25 抽出，与 BCS 翻倍核共享；原 src/exact/formb.jl）。
# =============================================================================
# ------------------------------ 实时 ------------------------------

"腿位（接口槽节点 j0；+ 支在前，支内 (a, ā) 相邻），1-based。带踢路径（test/exact/_kicks_helper.jl）
用节点 j0 = 0..N（节点 0 活）；裸核用 j0 = c − 1 ↔ 胞 c = 1..N（容器腿基 = 胞号，2026-11-30 起无零占位）"
_exrt_legpos(j0::Int, br::Symbol, ā::Bool) = 4 * j0 + (br === :+ ? 0 : 2) + (ā ? 2 : 1)

"""
    _fermion_partition_ratio(Bprod, εs, β) -> Float64

浴链配分比 ``ν = det(I + B·R·B†)/det(I + R)``（`B = Bprod` = 闭合前向链的浴块乘积、
``R = diag(e^{-βε})``）的**配平形**（2026-12-12）：

    ν = det(diag(n̄) + diag(√n)·(B†B)·diag(√n))，  n = fermidirac(β, ε)，  n̄ = 1 − n

（由 ``I + R·B†B = diag(1+r)·[diag(n̄) + diag(n)·B†B]`` 与 Sylvester 恒等式得到）。矩阵是
厄米半正定、条目 O(1)。原式的两个行列式在 r ≫ 1 时各自巨大，且 O(1) 的比值靠 LU 主元相消得到：
半满连续谱（GL-64、μ = 0、N = 4）实测相对误差 β = 20 时 2e-13 / 5e-11、β = 30 时 1e-9 / 3e-7
（t = 0.4 / 0.5 两组），随 β 近似指数增长；log det(I+R) 过 709（β ≈ 35）即溢出成 NaN。β = Inf 时
n = 1（占据模）/ 0（空模），ν = det(占据模上的 B†B 子块)。
"""
function _fermion_partition_ratio(Bprod::AbstractMatrix, εs::AbstractVector{<:Real}, β::Real)
    n = fermidirac.(Float64(β), εs)
    nbar = fermidirac.(Float64(β), .-εs)              # = 1 − n，取空穴占据以免低温下被舍入成 0
    sq = Diagonal(sqrt.(n))
    return real(det(Diagonal(nbar) + sq * (Bprod' * Bprod) * sq))
end

# cycle / sparse: real-contour schedule and normalized bath-state boundary.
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
   `normdelta = ν·Pf(G)`，ν = 浴链配分比 `det(I+BRB†)/det(I+R)`
   （配平求值 `_fermion_partition_ratio`）。
4. **裸核契约（2026-11-28）**：核为**测度自由**（bare）二次型——FormB 消元的
   Schur 装配天然在 (+,+)/(-,-) 同支等时对角接触位（逐胞 c = 1..N，逐支逐带）
   吸收一个 −1 接口分辨率单位（幂零像 `exp(−x̄x) = 1 − x̄x`，挂接口结构、不挂
   浴模数/μ/β），构造期就地扣除（对角 +1），核值 = 物理裸 IF 双线性型 ⟹
   核在双线性型层**可加**（独立浴联合核 = 各浴核相加 + normdelta 相乘；同一带
   双浴与并集谱单构造的残差 = 胞内 [V_A,V_B] 换位 O(δt²) 离散约定差，探针
   debug/kernel_measure_subtraction/probe_bare.jl：残差 δt³ 幂律）。消费者
   **不得**再乘接口分辨率反测度（counter_c ±1 均错——2026-11-22 的 compact
   标定 `counter_c = +1` 随本裸核契约退役）。

# 后端
通过 `EDToulouseSolver(nbath; backend=:cycle)` 选择消浴算法；
可选 `:formb`、`:cycle` 和 `:sparse`。
`:default` 保持 FormB。cycle 递推归一化热边并解浴维数闭合矩阵；sparse
在同一占据数热边局部图上进行强主元稀疏求解。均返回相同的裸核与标量。
新后端支持 β=0/Inf；闭合矩阵或对偶矩阵奇异时可能失败，不自动回退。

# 构造（形态 B / FormB 消元；块三对角 + 角块结构化装配）
接口槽（c = 1..N × 支 × (bar, eta)）+ bath 配对（trace_final + forward(N) +
backward(N)，每对 (γ̄,γ) 测度 −1）的总 Gaussian 经耦合演化 W = e^{−i·δt·h₀} 缝合
（均匀 cell ⟹ 一次 h₀ 本征分解生成全部传播子）、热边（占据数形式的配平写法，
见下「温度范围」）进 bath 块；
bath 块沿轮廓 = 块三对角 + 热边角块，经 `_formb_chain_schur_batched` 结构化消浴
（逐块部分主元 LU + 角块 Woodbury，O(N·K³) 时间 / O(N·K² + 批) 内存；接口 C 稀疏
存储、列批 solve → 立即收缩——BCS 粒子字典核同引擎），
`G = antisym(E + C·B⁻¹·Cᵀ)`，读矩阵 `Δ = −antisym(G⁻¹)`。装配主体对 N 线性；
残余 O(N³) = 接口层 inv(G) 与 Parlett–Reid Pfaffian（N ≥ 512 时 Pf 为已知主导项）。
稠密 Schur 参照（O((KN)³) 时间 / O((KN)²) 内存，勿用于大规模）= 测试 helper
`test/exact/fermionic_realtime.jl::_exrt_formb_kernel_dense`。

# 腿基与谱
腿基 = 胞 c = 1..N × ± × (a, ā)，与接口槽同号（`_exrt_legpos(c − 1, …)`；块下标 c ↔ cell c，
= 消费侧格点的片号 c）。容器**没有零占位点**（2026-11-30 去零占位；此前 = N+1 点、点 1 恒零，
消费侧要取子块 [2:N+1, 2:N+1]）——消费侧直接拷块即可；块值 = **Keldysh 内嵌形**
（2026-12-04 statistics-parameter plan §3.4：跨支相对号构造期收编，直拷即 IF 指数系数，
下游零符号处理）；开放端恒等窗（若有）在容器之外。
离散谱（DiracDelta/DiscreteSpectrum）物理模式直取——核对该离散链机器
精确；连续谱 gfsolver 求积节点离散（GL-M，收敛到连续极限）。

# 温度范围（2026-12-12 热边配平）
β 取任意非负数，**含 `Inf`（零温；`FermionicVacuum` / `discretefermionicvacuum` 的
`bath.β` 就是 Inf）**，有占据模（ε_k < 0）也合法。热边按占据数形式装配（角块 = n、
热边腿缩放 √(1−n)，机制见 `_formb_chain_schur_batched` docstring），配分比走
`_fermion_partition_ratio`：全部条目 O(1)，低温下核块与 normdelta 都不溢出、不抵消。
2026-12-12 之前热边是未归一的 Gibbs 权重 e^{−βε}：β = Inf 且有占据模时 LAPACK 抛
`matrix contains Infs or NaNs`；有限 β 下 normdelta 的相对误差随 β 指数增长
（半满连续谱 GL-64 实测：β = 20 时相对误差 1e-13–1e-11、β = 30 时 1e-9–1e-7，β ≈ 35 溢出成
NaN）。金标准 = test/exact/lowtemp_realtime.jl。

# 与带踢核的边界
带踢「算符忠实」核（核内携带杂质踢相位 x_k = e^{−iαε_d}，Z ≡ 1、观测量 =
门序列的精确收缩）**不属于本契约**——它违反纯耦合项要求（核依赖杂质
哈密顿量）。其构造保存于测试 helper（test/exact/_kicks_helper.jl），仅作
底层 W/Schur 数学的 Z≡1 锚。历史注：本函数 2026-11-22 前的无 kick 语义 =
顶点移位离散 Γ(W+(x−1)P₁)^N（ε_d ≠ 0 时 Z 偏离 1 O(δt)），已废弃。
"""
function exact_fermionic_Δt(f::AbstractBoundedFunction; β::Real, N::Int, t::Real,
                            μ::Real=0, gfsolver::ToulouseSolver=EDToulouseSolver(64))
    backend = _exact_backend(gfsolver, :formb, (:formb, :cycle, :sparse), :exact_fermionic_Δt)
    backend === :formb || return _normal_realtime_backend(f; β, N, t, μ, gfsolver, backend)
    N >= 1 || throw(ArgumentError("N ≥ 1（got N = $N）"))
    (isnan(β) || β >= 0) || throw(ArgumentError("β 须为非负数或 Inf（零温），got β = $β"))
    M = _nbath(gfsolver)
    Es, Vsq, wΓ = _quad_nodes(f, μ, M)
    keep = wΓ .> 0                      # 剔除谱为零区域的节点（死模不改配分）
    εs = Es[keep]
    Vs = Vsq[keep]
    K = length(εs)
    K >= 1 || throw(ArgumentError("谱在支撑上的积分为零（或非正）"))
    δt = Float64(t) / N
    h = zeros(ComplexF64, K + 1, K + 1)
    for k in 1:K
        h[1, k+1] = conj(Vs[k])
        h[k+1, 1] = Vs[k]
        h[k+1, k+1] = εs[k]
    end
    # 均匀 cell（cells = fill(δt, N)）⟹ 一次 h₀ 本征分解生成全部传播子（对角相位重建，
    # 勿逐个 exp）；前向 cell = U、后向 = adjoint(U)
    ev = eigen(Hermitian(h))
    U = ev.vectors * diagm(exp.(ComplexF64.(-1im .* δt .* ev.values))) * ev.vectors'
    Ud = adjoint(U)
    # 装配（数组化）：位置链 q = 1..2N+1 = [fp₁..fp_N, trace, bp_N..bp₁]，块内
    # outs(γ̄) = 1..K、ins(γ) = K+1..2K；对角块 = 测度 −1（_formb_put! 反对称占位）、
    # 下块 ℓ[q] = (out,in) 象限、热边角块 R（fp₁.γ̄ × bp₁.γ = e^{−βε}）
    Q = 2N + 1
    nb = K
    nb4 = 2K
    nif = 4 * N
    D = [zeros(ComplexF64, nb4, nb4) for _ in 1:Q]
    ℓ = [zeros(ComplexF64, nb, nb) for _ in 1:Q]
    E = zeros(ComplexF64, nif, nif)
    for q in 1:Q, m in 1:nb
        _formb_put!(D[q], m, nb + m, -1.0)
    end
    # 稀疏 C（槽表）：接口槽行 → (浴位置 q, 块内偏移 0=outs/nb=ins, K-向量 v)——
    # bar 槽挂输入位置 ins、eta 槽挂输出位置 outs；eta 行符号照稠密 _formb_qadd!
    # 的反对称镜像（主条目在 (out_bar, eta_imp) 位，C[eta_imp, out_bar] = −flip·U，
    # 前向末 cell flip 翻号、后向恒 −adjoint）
    slots = Vector{Tuple{Int,Int,Vector{ComplexF64}}}(undef, nif)
    for j in 1:N
        qo = j == N ? N + 1 : j + 1; qi = j                   # 前向 cell j：输出 = (j==N ? trace : fp[j+1])、输入 = fp[j]
        _formb_put!(E, _formb_ifslot(j, :+, :bar), _formb_ifslot(j, :+, :eta), U[1, 1])
        slots[_formb_ifslot(j, :+, :bar)] = (qi, nb, Vector(U[1, 2:K+1]))
        slots[_formb_ifslot(j, :+, :eta)] = (qo, 0, (j == N ? 1.0 : -1.0) .* U[2:K+1, 1])
        for m in 1:K, l in 1:K
            ℓ[qo][m, l] += j == N ? -U[m+1, l+1] : U[m+1, l+1]
        end
        qob = 2N + 2 - j; qib = j == N ? N + 1 : 2N + 1 - j   # 后向 cell j：输出 = bp[j]、输入 = (j==N ? trace : bp[j+1])
        _formb_put!(E, _formb_ifslot(j, :-, :bar), _formb_ifslot(j, :-, :eta), Ud[1, 1])
        slots[_formb_ifslot(j, :-, :bar)] = (qib, nb, Vector(Ud[1, 2:K+1]))
        slots[_formb_ifslot(j, :-, :eta)] = (qob, 0, -Ud[2:K+1, 1])
        for m in 1:K, l in 1:K
            ℓ[qob][m, l] += Ud[m+1, l+1]
        end
    end
    # 结构化消浴（批式 solve → 稀疏感知三明治，逐槽 (1×K)·(K×批) gemv 累加进 effective；
    # C 稀疏 ⟹ 装配内存 O(N·K)，E 以本名作累加器）
    rhs!(yq, q, cols) = begin
        @inbounds for (j, s) in enumerate(cols)                # RHS 第 s 列 = Ct[:, s] = 槽 s 的 K-向量
            qs, off, v = slots[s]
            qs == q || continue
            for r in 1:K                                       # 标量直写（零分配——广播 view 会堆出 O(Q·nif) 垃圾）
                yq[off+r, j] = v[r]
            end
        end
        yq
    end
    function sandwich!(eff, Xb, cols)
        nc = length(cols)
        for (row, (q, off, v)) in enumerate(slots)
            r0 = (q - 1) * nb4 + off                           # 逐槽 (1×K)·(K×nc) gemm（β=1 原地累加，无临时）
            mul!(view(eff, row:row, cols), transpose(v), view(Xb, r0+1:r0+K, 1:nc), 1.0, 1.0)
        end
        eff
    end
    nocc = fermidirac.(Float64(β), εs)                                  # 占据数 r/(1+r)，r = e^{−βε}
    R = Matrix{ComplexF64}(Diagonal(nocc))                              # 配平角块 = n（见下）
    rws = collect(1:nb)
    cls = collect(((Q - 1) * nb4 + nb + 1):(Q * nb4))
    # 热边配平（2026-12-12）：未归一 Gibbs 权重 e^{−βε} 在低温下 ≫ 1、β = Inf 的占据模处为 Inf；改写成占据数
    # 形式 1 + r·κ̄κ = (1 + r)·[(1 − n) + n·κ̄κ]，n = r/(1+r)，对应浴块的对角合同 S·B·S（只缩放热边腿，
    # 因子 √(1 − n)，见 _formb_chain_schur_batched docstring）。G 不变；β = Inf 时占据模 n = 1。
    # 1 − n 取 fermidirac(β, −ε)（空穴占据）而不是 1 − n：低温下后者被舍入成 0。
    nbar = fermidirac.(Float64(β), .-εs)
    effective, _ = _formb_chain_schur_batched(sandwich!, E, nif, D, ℓ, R, rws, cls, rhs!;
                                               edge_scale=sqrt.(nbar))
    empty!(D); empty!(ℓ)                # 求解后死对象（D 已被 lu! 契约销毁、ℓ 只喂引擎）——readout 前交还 GC
    Gt = Matrix(transpose(effective))   # G = antisym(effective)（转置先物化再就地减——懒 .-= 有别名风险）
    effective .-= Gt
    G = effective
    G .*= 0.5
    # ν：浴链配分比（det 形式 O(K³)；B 的链乘序 = cells 升序左乘，与认证参照一致）
    Bprod = Matrix{ComplexF64}(I, K, K)
    for c in 1:N
        Bprod = U[2:end, 2:end] * Bprod
    end
    ν = _fermion_partition_ratio(Bprod, εs, β)      # B 的链乘序 = cells 升序左乘，与认证参照一致
    Ginv = inv(G)
    GA = transpose!(similar(Ginv), Ginv)    # GA = antisym(Ginv)：借 Ginv 死缓冲就地（转置 → 减 → 半）
    Ginv .-= GA
    Ginv .*= 0.5
    GA = Ginv
    sgn = -1                            # FormB elim_sign：exp(−½jᵀG⁻¹j) 的整体负号
    # 容器腿基 = 胞号（接口槽同号）：legpos 下标 c − 1 = 0..N−1，无零占位点（2026-11-30 去零占位；
    # 此前 L = 4(N+1)、散进 _exrt_legpos(c, …)，点 1 恒零）。散进循环保持显式重排（跳过零元留 +0.0，
    # 与旧块 [2:end, 2:end] 逐位含 ±0 相同）
    L = nif                              # 4N
    Δ = zeros(ComplexF64, L, L)
    for c in 1:N, br in (:+, :-), c2 in 1:N, br2 in (:+, :-)
        v = sgn * GA[_formb_partner(c, br, :bar), _formb_partner(c2, br2, :eta)]
        iszero(v) && continue
        Δ[_exrt_legpos(c - 1, br, true), _exrt_legpos(c2 - 1, br2, false)] = v
    end
    # 裸核契约：Schur 装配吸收的 −1 接口分辨率单位（每胞 c = 1..N 每支的
    # 幂零像 exp(−x̄x)，见 docstring 契约 4）构造期就地扣除（同支等时对角 +1）
    for c in 1:N, br in (:+, :-)
        Δ[_exrt_legpos(c - 1, br, true), _exrt_legpos(c - 1, br, false)] += 1.0
    end
    basis = [GrassmannContourIndex(c, br, 1, cj)
             for c in 1:N for br in (:+, :-) for cj in (false, true)]
    return _strict_real_from_legpos(basis, Δ), ν * _formb_pfaffian(G)
end

# 严格容器的分支块切片：腿基序（chain/legpos 同构）→ 各分支 (ā 行, a 列) 块
_strict_blocks_from_legpos(basis::Vector{GrassmannContourIndex}, Δ::Matrix{ComplexF64}) =
    (b1, b2) -> Δ[[i for (i, l) in enumerate(basis) if l.branch == b1 && l.conj],
                  [j for (j, l) in enumerate(basis) if l.branch == b2 && !l.conj]]
# 容器块 = Keldysh 内嵌形（2026-12-04 statistics-parameter plan §3.4）：入参 Δ
# 仍是均匀形腿位矩阵（消元直接系数），容器化一步经 `_keldysh` 把跨支块翻成
# Keldysh 内嵌形——与冻结核容器跨支约定一致，下游零符号直读；带踢 helper 与
# 稠密参照等全部经本函数出货的生产者自动一致。
_strict_real_from_legpos(basis::Vector{GrassmannContourIndex}, Δ::Matrix{ComplexF64}) = begin
    B = _strict_blocks_from_legpos(basis, Δ)          # 均匀形切片
    embed(b1, b2) = _keldysh(b1, b2) .* B(b1, b2)     # 跨支块 × (−1) 内嵌化
    ExactRealCorrelationFunction{Fermion}(embed(:+, :+), embed(:+, :-),
                                          embed(:-, :+), embed(:-, :-))
end
