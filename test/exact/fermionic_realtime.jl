# =============================================================================
# exact/fermionic_realtime.jl —— 费米实时 ExactEqualDistantKernel 金标准
#
# 装配契约（2026-11-18 定谳，test 头注历史：εd≠0 装配 bug 三轮排查——
# IB 行缩放（Z 出虚部）→ 链条目顶点移位（Z 实但偏离 1）→ 带踢 Schur 定谳）：
#
#   主契约 = 补零 pair 网格 + 带踢 Schur：带踢核构造（`_kicks_helper.jl`，
#   2026-11-22 从 src 移出——带踢核不属于纯耦合项导出契约）提供每 gap 幺正门
#   相位 x_g = e^{−iα_g·ε_d}；+ 支 gap 复合矩阵 = D(x)·W（杂质输出行 ×x），
#   − 支 = 伴随 W†D†（杂质输入列 ×x̄）。全因子幺正 ⟹
#   **Z = normdelta · det(装配) ≡ 1 机器精确（任意 ε_d、任意调度、任意阶数）**，
#   观测量 = 门序列 Γ(D·W) 的精确收缩。order 2 调度 = Strang 门链（半步踢两端）
#   ⟹ n̄ 对连续演化 δt² 收敛；order 1 的踢锚定在 gap 上 ⟹ δt¹（两阶在 n̄ 上
#   真实分离——pair 网格的踢位置被 cells 锚定，τ 环式循环等价不成立）。
#
#   装配（紧凑 (ā,a) 子块）：A = data.Δ[ā 行, a 列] + 测度 −1 + 单位链 + 闭合边
#   (ā⁻_N, a⁺_N)·(−1) + 真空 ρ₀ 常数；**n̄_vac = Z·(1 − A⁻¹[row(ā⁻_N), col(a⁺_N)])**
#   （(order,N) ∈ {1,2}×{2,3} 四点 machine 钉定；Z·invA = ρ[1,1] 通道）。
#
#   uniform API（exact_fermionic_Δt）：2026-11-22 契约换代 = FormB 无 kick
#   严格核（朴素 Trotter 链机器精确；fixture 认证参照）；旧顶点移位语义已废。
#
# 断言层次：
#   Z  证书   Z ≡ 1 机器（任意 ε_d/调度/谱；最锐利的严格性证书）
#   T2 定义锚 Fock ED（2 模 bath，dim=8）门序列链 vs IF 装配 n̄：机器精度
#   T1 对齐   大 N（≤16）IF vs ED 链：机器精度（同调度两实现）
#   T3 物理   n̄(N) 对连续极限的阶数标度（order 2 ⟹ δt²、order 1 ⟹ δt¹）
# =============================================================================

include(joinpath(@__DIR__, "_anchor_utils.jl"))
include(joinpath(@__DIR__, "_kicks_helper.jl"))
include(joinpath(@__DIR__, "_formb_fixture.jl"))
include(joinpath(@__DIR__, "_fermion_ed_chain.jl"))

# ---------------- 调度表：补零 pair 网格（NativeExact trotter_factors 同款） ----------------

"""
    pair_grid(order, N, δt) -> (gates, cells)

每 gap 一个 Trotter 因子的补零表：`gates[g]` = gap g 的踢时长（0 = 恒等门），
`cells[g]` = gap g 的二次型 cell 时长（0 = 恒等 cell）；腿点数 = length+1。
order 2 = Strang 门链（半步踢两端）。order 4 的 Suzuki 回文表未含（实时
严格核金标准钉 orders 1/2；order 4 走 GTEMPO NativeExact 侧）。
"""
function pair_grid(order::Int, N::Int, δt::Real)
    N >= 1 || throw(ArgumentError("N 至少为 1"))
    if order == 1
        gates = fill(Float64(δt), N)
        cells = fill(Float64(δt), N)
        cells[end] = 0.0                     # 末 gap 仅恒等门（开放端在末时刻）
    elseif order == 2
        np = 2N + 1
        gates = zeros(np); cells = zeros(np)
        gates[1:2:end] .= vcat(δt / 2, fill(δt, N - 1), δt / 2)
        cells[2:2:end] .= δt
    else
        throw(ArgumentError("unsupported order $order (use 1 or 2)"))
    end
    return gates, cells
end

# ---------------- 紧凑装配 + n̄ 读出 ----------------

"""
    full_delta(kern) -> Matrix

测试侧稠密重建：ExactRealCorrelationFunction 的四块 → legpos 全矩阵
（(4n)²，n = 容器点数——裸核 n = N（腿基 = 胞号，2026-11-30 去零占位）；带踢 helper n = N+1，
节点 0 活；行 = ā 腿、列 = a 腿；ifmatrix 层删除后由测试侧承担装配）。
容器块 = Keldysh 内嵌形（2026-12-04 statistics-parameter plan §3.4），本函数
输出**均匀形**（跨支块乘回 `_keldysh` 号）——`assemble` 按均匀形消费（闭合边
−1 在装配处），夹具比较也读均匀形。
"""
function full_delta(kern)
    n = size(kern, 1)
    lp(j0, br, ā) = 4 * j0 + (br === :+ ? 0 : 2) + (ā ? 2 : 1)
    Δ = zeros(ComplexF64, 4n, 4n)
    for j1 in 0:n-1, b1 in (:+, :-), j2 in 0:n-1, b2 in (:+, :-)
        Δ[lp(j1, b1, true), lp(j2, b2, false)] = IFD._keldysh(b1, b2) * branch(kern, b1, b2)[j1+1, j2+1]
    end
    return Δ
end

"""
    assemble(kΔ, npoints) -> A

紧凑 (ā,a) 装配（契约见头注）：行 = ā 腿、列 = a 腿的 2(npoints)² 子块，
+ 测度 −1 + 单位链 + 闭合边。真空 ρ₀ = 常数（无腿项）。
`kΔ` 为核的 legpos 空间 Δ 矩阵（节点 0..npoints−1）。
"""
function assemble(kΔ::Matrix{ComplexF64}, npairs::Int)
    lp(j0, br, ā) = 4 * j0 + (br === :+ ? 0 : 2) + (ā ? 2 : 1)
    ix(j0, br) = 2 * j0 + (br === :+ ? 1 : 2)
    n = npairs + 1
    A = kΔ[[lp(j0, br, true) for j0 in 0:npairs for br in (:+, :)],
           [lp(j0, br, false) for j0 in 0:npairs for br in (:+, :)]]
    for i in 1:2n
        A[i, i] -= 1
    end
    for g in 1:npairs
        A[ix(g, :+), ix(g-1, :+)] += 1
        A[ix(g-1, :-), ix(g, :-)] += 1
    end
    A[ix(npairs, :-), ix(npairs, :+)] += -1
    return A
end

"""真空 ρ₀ 的占据数：n̄ = Z·(1 − A⁻¹[row(ā⁻_N), col(a⁺_N)])（头注公式）。"""
function nbar_vacuum(A::Matrix{ComplexF64}, Z::Number, npairs::Int)
    ix(j0, br) = 2 * j0 + (br === :+ ? 1 : 2)
    return Z * (1 - inv(A)[ix(npairs, :-), ix(npairs, :+)])
end

"""IF 路线端到端：pair 网格调度 → 带踢核 → 装配 → (Z, n̄)。"""
function if_route(f, order::Int, N::Int, t::Real, β::Real, εd::Real, M::Int; μ::Real=0.0)
    δt = t / N
    gates, cells = pair_grid(order, N, δt)
    kicks = [exp(-im * g * εd) for g in gates]
    kernel, ndlt = exact_fermionic_Δt_cells(f; β=β, cells=cells, μ=μ,
                             gfsolver=IFD.EDToulouseSolver(M), kicks=kicks)
    A = assemble(full_delta(kernel), length(gates))
    Z = ndlt * det(A)
    return real(Z), real(nbar_vacuum(A, Z, length(gates)))
end

# ---------------- Fock ED 参照（门序列链，impurity = mode 1 = bit 0） ----------------

"""
    ed_chain(f, order, N, t, β, εd, nmodes; ρ0v=[1 0; 0 0]) -> (Z, n̄)

门序列的 Fock ED 参照：U = ∏_g Γ(D(gate_g))·Γ(W(cell_g))（gap 序），
Γ(W) = exp(−i·cell·mb_generator(h₀))（JW，mb_generator = 测试侧锚工具），
ρ₀ = ρ0v⊗ρ_bath（真空/占据/混合对角均可），n̄ 与 Z 皆为迹比值。
"""
function ed_chain(f::AbstractBoundedFunction, order::Int, N::Int, t::Real, β::Real,
                  εd::Real, nmodes::Int; ρ0v=ComplexF64[1 0; 0 0])
    δt = t / N
    gates, cells = pair_grid(order, N, δt)
    Es, Vsq, _ = IFD._quad_nodes(f, 0.0, nmodes)
    h0 = zeros(ComplexF64, nmodes + 1, nmodes + 1)
    for k in 1:nmodes
        h0[1, 1+k] = h0[1+k, 1] = Vsq[k]
        h0[1+k, 1+k] = Es[k]
    end
    dim = 1 << (nmodes + 1)
    nb = [1 / (1 + exp(β * e)) for e in Es]
    ρbath = zeros(ComplexF64, dim ÷ 2, dim ÷ 2)
    for b in 0:(dim ÷ 2 - 1)
        ρbath[b+1, b+1] = prod((1 - nb[k], nb[k])[(b >> (k - 1)) & 1 + 1] for k in 1:nmodes)
    end
    ρfull = kron(ρbath, ρ0v)
    Gmb = mb_generator(h0)
    U = Matrix{ComplexF64}(I, dim, dim)
    for g in eachindex(gates)
        D = Diagonal([exp(-im * gates[g] * εd * (J & 1)) for J in 0:dim-1])
        C = cells[g] == 0 ? Matrix{ComplexF64}(I, dim, dim) :
            exp(-im * cells[g] .* Gmb)
        U = D * C * U
    end
    R = U * ρfull * U'
    T = reshape(R, 2, dim ÷ 2, 2, dim ÷ 2)
    # n̄ = Tr[n̂·Uρ₀U†]/Tr[Uρ₀U†]（分母用同一 ρ₀——非幺正调度下迹不守恒）
    Z = sum(T[a, B, a, B] for a in 1:2 for B in 1:(dim ÷ 2))
    n̄ = sum(T[2, B, 2, B] for B in 1:(dim ÷ 2)) / Z
    return real(Z), real(n̄)
end

# =============================================================================
# 稠密 Schur 参照（2026-12-02 线性装配换代留档，纪律②：直接参照不加速）——
# exact_fermionic_Δt 的 2026-11-22 ~ 2026-12-01 函数体逐字搬移：FormB 全 Gaussian
# （接口 4N + 浴 2K(2N+1) 腿）稠密物化后 `B \ transpose(C)` 消浴，N 点胞号读出。
# O((KN)³) 时间 / O((KN)²) 内存——只作小 N 机器等价参照，勿用于大规模
# （生产点 N=128·K=64 实报 ~51 s / ~18 GB；现发布路径 = 块三对角 + 角块结构化
# 消浴，见 src/fermions/exact/real.jl `_formb_chain_schur_batched`）。
# =============================================================================
"""原式 det(I + B·R·B†)/det(I + R)（R = diag(e^{−βε})）的高精度求值——配平形配分比的参照。
位宽取 256 + 1.5·β·max|ε|：未配平写法靠 LU 主元相消，误差 ∝ 2^{−p}·e^{β·max|ε|}
（Float64 的 53 位在 β·max|ε| ≈ 20–30 即到 1e-13–1e-7；256 位在 β = 200、max|ε| = 1 实测给出
−2.75e7 对真值 0.82）。O(K³) 的高精度运算，只给小 K 用。"""
function _exrt_ν_big(Bprod, εs, β)
    x = isempty(εs) ? 0.0 : Float64(β) * maximum(abs, εs)
    setprecision(BigFloat, 256 + ceil(Int, 1.5 * x)) do
        Bb = Complex{BigFloat}.(Bprod)
        Rb = Diagonal([exp(-BigFloat(β) * BigFloat(e)) for e in εs])
        real(det(I + Bb * Rb * Bb') / det(I + Rb))
    end
end

# balanced（2026-12-12，lowtemp_realtime.jl 用）：热边取配平写法——角块 = 占据数 n、热边腿
# （前向首位置的 bars、后向首位置的 etas）上的测度 −1 → −√(1 − n)，即 src 的对角合同 B̃ = S·B·S
# 在这里的直接物化；β = Inf 合法。缺省 false = 未配平的 e^{−βε}（2026-12-12 之前的 src 写法，逐字留档）。
function _exrt_formb_kernel_dense(f::AbstractBoundedFunction; β::Real, N::Int, t::Real,
                                  μ::Real=0, gfsolver::ToulouseSolver=EDToulouseSolver(64),
                                  return_legpos::Bool=false, balanced::Bool=false)
    N >= 1 || throw(ArgumentError("N ≥ 1（got N = $N）"))
    M = IFD._nbath(gfsolver)
    Es, Vsq, wΓ = IFD._quad_nodes(f, μ, M)
    keep = wΓ .> 0                      # 剔除谱为零区域的节点（死模不改配分）
    εs = Es[keep]
    Vs = Vsq[keep]
    K = length(εs)
    K >= 1 || throw(ArgumentError("谱在支撑上的积分为零（或非正）"))
    δt = Float64(t) / N
    cells = fill(δt, N)
    nif = 4 * N
    total = nif + 2K * (2N + 1)
    A = zeros(ComplexF64, total, total)
    h = zeros(ComplexF64, K + 1, K + 1)
    for k in 1:K
        h[1, k+1] = conj(Vs[k])
        h[k+1, 1] = Vs[k]
        h[k+1, k+1] = εs[k]
    end
    Us = [exp(-1im * cell .* h) for cell in cells]
    cursor = nif
    pair_data = NamedTuple[]
    for label in (:trace_final, :forward, :backward)
        count = label === :trace_final ? 1 : N
        for step in 0:(count - 1)
            bars = collect((cursor + 1):(cursor + K))
            etas = collect((cursor + K + 1):(cursor + 2K))
            push!(pair_data, (bars = bars, etas = etas))
            cursor += 2K
        end
    end
    trace_pair = pair_data[1]
    forward_pairs = pair_data[2:(N + 1)]
    backward_pairs = pair_data[(N + 2):end]
    for step in 0:(N - 1)
        input_pair = forward_pairs[step + 1]
        output_pair = step == N - 1 ? trace_pair : forward_pairs[step + 2]
        IFD._formb_qadd!(A, IFD._formb_ifslot(step + 1, :+, :bar), IFD._formb_ifslot(step + 1, :+, :eta),
                         output_pair.bars, input_pair.etas, Us[step + 1];
                         trace_bra = (step == N - 1))
    end
    for step in 0:(N - 1)
        output_pair = backward_pairs[step + 1]
        input_pair = step == N - 1 ? trace_pair : backward_pairs[step + 2]
        IFD._formb_qadd!(A, IFD._formb_ifslot(step + 1, :-, :bar), IFD._formb_ifslot(step + 1, :-, :eta),
                         output_pair.bars, input_pair.etas, adjoint(Us[step + 1]))
    end
    thermal = balanced ? Diagonal(fermidirac.(Float64(β), εs)) : Diagonal(exp.(Float64(β) .* (.-εs)))
    for i in 1:K, j in 1:K
        IFD._formb_put!(A, forward_pairs[1].bars[i], backward_pairs[1].etas[j], thermal[i, j])
    end
    for pair in pair_data, mode in 1:K
        m = balanced && (pair === forward_pairs[1] || pair === backward_pairs[1]) ?
            -sqrt(fermidirac(Float64(β), -εs[mode])) : -1.0
        IFD._formb_put!(A, pair.bars[mode], pair.etas[mode], m)
    end
    E = A[1:nif, 1:nif]
    C = A[1:nif, nif+1:end]
    B = A[nif+1:end, nif+1:end]
    effective = E + C * (B \ transpose(C))
    G = 0.5 .* (effective .- transpose(effective))
    # ν：浴链配分比（det 形式 O(K³)；B 的链乘序 = cells 升序左乘，与认证参照一致）
    Bprod = Matrix{ComplexF64}(I, K, K)
    for c in 1:N
        Bprod = Us[c][2:end, 2:end] * Bprod
    end
    if balanced
        occ = findall(<(0), εs)
        ν = if isinf(β)
            isempty(occ) ? 1.0 : real(det((Bprod' * Bprod)[occ, occ]))      # T = 0 解析值：占据模上的 B†B 子块
        else
            _exrt_ν_big(Bprod, εs, β)                                    # 原式的高精度求值（参照侧不怕巨大的 R）
        end
    else
        R = Diagonal(exp.(Float64(β) .* (.-εs)))
        ν = det(I + Bprod * R * Bprod') / det(I + R)
    end
    Ginv = inv(G)
    GA = (Ginv .- transpose(Ginv)) ./ 2
    sgn = -1                            # FormB elim_sign：exp(−½jᵀG⁻¹j) 的整体负号
    L = nif                              # 4N；腿基 = 胞号（接口槽同号，无零占位点）
    Δ = zeros(ComplexF64, L, L)
    for c in 1:N, br in (:+, :-), c2 in 1:N, br2 in (:+, :-)
        v = sgn * GA[IFD._formb_partner(c, br, :bar), IFD._formb_partner(c2, br2, :eta)]
        iszero(v) && continue
        Δ[IFD._exrt_legpos(c - 1, br, true), IFD._exrt_legpos(c2 - 1, br2, false)] = v
    end
    for c in 1:N, br in (:+, :-)
        Δ[IFD._exrt_legpos(c - 1, br, true), IFD._exrt_legpos(c - 1, br, false)] += 1.0
    end
    basis = [GrassmannContourIndex(c, br, 1, cj)
             for c in 1:N for br in (:+, :-) for cj in (false, true)]
    # Δ = 均匀形 legpos 矩阵（Keldysh 内嵌化在 _strict_real_from_legpos 容器化
    # 一步发生）；return_legpos 供 N3「Keldysh 嵌入层单独钉」取均匀参照。
    kern = IFD._strict_real_from_legpos(basis, Δ)
    return return_legpos ? (kern, ν * IFD._formb_pfaffian(G), basis, Δ) :
                           (kern, ν * IFD._formb_pfaffian(G))
end

# ================================= 测试 =================================
const β = 2.0
const t_T = 0.8
const εd = 0.3

@testset "费米实时 ExactEqualDistantKernel 金标准（带踢 Schur 契约 vs 门序列 ED）" begin

    f2 = bounded(ω -> 1.0, -1.0, 1.0)                  # 2 模离散参照
    f16 = semicircular(1.0)                            # 连续谱（GL-16）

    # ---- Z 证书：全因子幺正 ⟹ Z ≡ 1 机器（任意 ε_d / 调度 / 谱） ----
    @testset "Z 证书：Z ≡ 1（任意 εd、orders 1/2）" begin
        for (f, M, tag) in ((f2, 2, "2模"), (f16, 16, "GL-16"))
            for order in (1, 2), N in (2, 3), εdv in (0.0, 0.3, -0.5)
                z, _ = if_route(f, order, N, t_T, β, εdv, M)
                @test abs(z - 1) < 1e-12
            end
        end
    end

    # ---- Z 证书扩展（2026-11-21）：非对称离散谱（prefactor 真空权重判别锚）----
    # 对称谱（Σε=0）下 Πn̄ 与 Π(1−n̄) 简并（差 e^{βΣε}=1）——prefactor 的真空
    # 权重约定须由非对称谱钉定：DiracDelta 单模 / DiscreteSpectrum 双线（含 μ
    # 平移），Z ≡ 1 机器。2026-11-21 前离散谱根本进不了 exact 路线（_quad_nodes
    # 无离散方法），prefactor 的 Πn̄ 笔误被对称谱金标准掩盖。
    @testset "Z 证书扩展：非对称离散谱（真空权重判别锚）" begin
        fd = DiracDelta(ω=0.8, α=0.4)
        fdisc = DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36])
        for (f, M) in ((fd, 1), (fdisc, 2)), order in (1, 2), N in (2, 3), μv in (0.0, 0.25)
            z, _ = if_route(f, order, N, t_T, β, 0.0, M; μ=μv)
            @test abs(z - 1) < 1e-12
        end
    end

    # ---- T2 定义锚：IF 装配 n̄ == 门序列 ED（机器精度） ----
    @testset "T2 定义锚：装配 n̄ == ED 门序列链（2 模，εd=0/0.3）" begin
        for order in (1, 2), N in (2, 3, 4), εdv in (0.0, εd)
            _, nif = if_route(f2, order, N, t_T, β, εdv, 2)
            _, ned = ed_chain(f2, order, N, t_T, β, εdv, 2)
            @test abs(nif - ned) < 1e-11
        end
        # 一般（含非对角）ρ₀ 的通道机器不在本文件契约内（顶点移位实验的教训：
        # 占据/混合通道为多 Wick 配对结构，单元素公式不成立）——
        # 见 test 头注与 debug 记录；GTEMPO 侧热态 ρ₀ 消费走其已验证管线。
    end

    # ---- T1 对齐：大 N 机器精度（同调度两实现） ----
    @testset "T1 对齐：大 N（≤16）IF vs ED 链" begin
        for order in (1, 2), N in (8, 16)
            _, nif = if_route(f2, order, N, t_T, β, εd, 2)
            _, ned = ed_chain(f2, order, N, t_T, β, εd, 2)
            @test abs(nif - ned) < 1e-10
        end
    end

    # ---- T3 物理：n̄(N) 对连续极限的阶数标度 ----
    # 结构事实：pair 网格的踢锚定在 gap 上（τ 环式循环等价不成立）⟹
    # order 2（Strang 门链）δt²、order 1 δt¹——两阶在 n̄ 上真实分离。
    @testset "T3 标度：order 2 δt²、order 1 δt¹（ED N=128 为连续代理）" begin
        Nref = 128
        _, ncont = ed_chain(f2, 2, Nref, t_T, β, εd, 2)
        for (order, slope_lo, slope_hi) in ((2, 1.75, 2.25), (1, 0.8, 1.2))
            Ns = (4, 8, 16, 32)
            err = Float64[]
            for N in Ns
                _, nif = if_route(f2, order, N, t_T, β, εd, 2)
                push!(err, abs(nif - ncont))
            end
            s = [log2(err[i] / err[i+1]) for i in 1:length(err)-1]
            println("  order=$order: n̄ 误差 = $(round.(err, sigdigits=3))  斜率 = $(round.(s, digits=2))")
            @test all(slope_lo .< s .< slope_hi)
            @test err[end] < err[1]
        end
    end

    # ---- uniform API 的消费端到端（2026-11-25）：世界线收缩 == Fock ED 门序列链 ----
    # GTEMPO 严格核消费语义（门 + 折返 + ρ₀，裸核无反测度——2026-11-28 裸核契约）
    # 的紧凑翻译 = test/exact/_worldline.jl
    # `fermi_worldline`（逐因子经 GTEMPO 本体 oracle dump 标定）；参照 = native 调度
    # （先门后 cell；order 2 = Strang）的 Fock 门序列链 `_fermion_ed_chain.jl`。
    # 覆盖 uniform 核本身（此前只有 fixture 冻结常数锚）：非对称谱 × orders 1/2 ×
    # N 1..3 × ε_d × 真空/占据初态。
    @testset "uniform API 消费证书：世界线收缩 == ED 门序列链（Z≡1 + n̄；真空/占据）" begin
        fd0 = DiracDelta(ω=0.8, α=0.4)                         # 非对称单模
        fdisc = DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36])   # 非对称双线
        fasym = bounded(ω -> 1.0 + 0.5 * ω, -1.0, 1.0)          # 非对称 GL-2
        for (f, M) in ((fd0, 1), (fdisc, 2), (fasym, 2), (f16, 3)), order in (1, 2),
            N in (1, 2, 3), εdv in (0.3, -0.5, 0.0), occ in (false, true)
            cells, links = ed_native_schedule(order, N, t_T / N)
            kernel, ndlt = exact_fermionic_Δt(f; β=β, N=N, t=t_T, μ=0,
                                              gfsolver=IFD.EDToulouseSolver(M))
            Z, nif = fermi_worldline(kernel, ndlt, N, links, εdv; occupied=occ)
            Zed, ned = fermion_ed_chain(f, M, cells, links, β, εdv;
                                        ρ0v=(occ ? ComplexF64[0 0; 0 1] : ComplexF64[1 0; 0 0]))
            @test abs(Zed - 1) < 1e-12                        # 参照侧自检（幺正）
            @test abs(Z - 1) < 1e-12
            @test abs(nif - ned) < 1e-11
        end
    end

    # ---- uniform API（exact_fermionic_Δt）：FormB 无 kick 严格核（2026-11-22 契约换代）----
    # 新契约 = **朴素 Trotter 离散链机器精确的纯浴核**（FormB 消元构造，见
    # exact_fermionic_Δt docstring）；认证参照 = _formb_fixture.jl（GTEMPO
    # compact_strictdelta 冻结常数，其消费阶梯 ≤2.5e-15 全绿）。
    # 旧顶点移位语义（Γ(W+(x−1)P₁)^N，εd≠0 Z 偏离 1 O(δt)、金标准不钉）已废。
    @testset "uniform API（exact_fermionic_Δt）：FormB 契约（fixture + ν det 形式）" begin
        fd0 = DiracDelta(ω=0.8, α=0.4)
        kernel, ndlt = exact_fermionic_Δt(fd0; β=β, N=3, t=t_T,
                                          gfsolver=IFD.EDToulouseSolver(1))
        Δ = full_delta(kernel)
        @test size(Δ) == size(FORMB_FIXTURE_Δ)
        @test maximum(abs.(Δ .- FORMB_FIXTURE_Δ)) < 1e-12
        @test abs(real(ndlt) - FORMB_FIXTURE_ND) < 1e-12
        @test abs(imag(ndlt)) < 1e-10
        # ν 的 det 形式 vs second_quantized 痕比（K=1,2 交叉验证；K 大时痕比 2^K 不可行）
        for (Km, fK) in ((1, fd0), (2, f2))
            εs, Vs, _ = IFD._quad_nodes(fK, 0.0, Km)
            h = zeros(ComplexF64, Km + 1, Km + 1)
            for k in 1:Km
                h[1, k+1] = conj(Vs[k]); h[k+1, 1] = Vs[k]; h[k+1, k+1] = εs[k]
            end
            Bprod = Matrix{ComplexF64}(I, Km, Km)
            for c in 1:3
                Bprod = exp(-1im * (t_T / 3) .* h)[2:end, 2:end] * Bprod
            end
            R = Diagonal(exp.(Float64(β) .* (.-εs)))
            νdet = det(I + Bprod * R * Bprod') / det(I + R)
            dim = 1 << Km
            sq(S) = begin
                out = zeros(ComplexF64, dim, dim)
                for bra in 0:dim-1, ket in 0:dim-1
                    bm = [i for i in 0:Km-1 if (bra >> i) & 1 == 1]
                    km2 = [i for i in 0:Km-1 if (ket >> i) & 1 == 1]
                    length(bm) == length(km2) || continue
                    out[bra+1, ket+1] = isempty(bm) ? 1.0 + 0.0im : det(S[bm .+ 1, km2 .+ 1])
                end
                out
            end
            νsq = real(tr(sq(Bprod * R * Bprod')) / tr(sq(R)))
            @test abs(νdet - νsq) < 1e-11 * max(1.0, abs(νsq))
        end
    end

    # ---- 结构化求解 vs 稠密参照（机器等价） ----
    @testset "结构化 Schur vs 稠密参照（机器等价）" begin
        for (order, N, εdv, M) in ((1, 3, 0.3, 3), (2, 2, 0.0, 4), (2, 3, -0.4, 3))
            δt = t_T / N
            gates, cells = pair_grid(order, N, δt)
            kicks = [exp(-im * g * εdv) for g in gates]
            k1 = _exrt_strict_kernel(f16, cells, β, 0.0, M, kicks)
            k2 = _exrt_strict_kernel_dense(f16, cells, β, 0.0, M, kicks)
            @test k1[1] ≈ k2[1] atol=1e-12 rtol=1e-9
            @test abs(k1[2] - k2[2]) < 1e-9 * abs(k2[2])
        end
    end

    # ---- 结构化消浴互检（2026-12-02 线性装配换代）：发布路径 vs 稠密 Schur 参照 ----
    # 不同舍入路径 ⟹ isapprox 级（探针实测 ≤5.7e-16，容差 1e-12 余量 3 个量级）；
    # 直接参照 = `_exrt_formb_kernel_dense`（现行函数体逐字留档，无结构化恒等式）
    @testset "结构化消浴 vs 稠密参照（三谱 × 两 μ，块与 normdelta ≤ 1e-12）" begin
        fd0 = DiracDelta(ω=0.8, α=0.4)                          # K=1 非对称单模
        fdisc = DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36])   # 非对称双线
        fgl = semicircular(1.0)                                 # 连续谱（GL-8）
        for (f, M, tag) in ((fd0, 1, "DiracDelta K=1"), (fdisc, 2, "双线 K=2"), (fgl, 8, "GL-8"))
            for N in (1, 2, 4, 8, 16), μv in (0.0, 0.3)
                t = 0.3 * N                                     # δt = 0.3 固定（探针验证条件）
                k1, nd1 = exact_fermionic_Δt(f; β=β, N=N, t=t, μ=μv,
                                             gfsolver=IFD.EDToulouseSolver(M))
                k2, nd2 = _exrt_formb_kernel_dense(f; β=β, N=N, t=t, μ=μv,
                                                   gfsolver=IFD.EDToulouseSolver(M))
                dev = maximum(abs.(reduce(hcat, [vec(branch(k1, b1, b2) .- branch(k2, b1, b2))
                                                 for (b1, b2) in ((:+, :+), (:+, :-), (:-, :+), (:-, :-))])))
                @test dev < 1e-12
                @test abs(nd1 - nd2) < 1e-12 * max(1.0, abs(nd2))
            end
        end
    end

    # ---- N3 Keldysh 嵌入层单独钉（2026-12-04 statistics-parameter plan §4.3）----
    # 容器块 = Keldysh 内嵌形：branch == _keldysh × 均匀形切片。均匀参照 =
    # 稠密参照的均匀形 legpos 输出（_strict_blocks_from_legpos 原始切片）。
    @testset "N3 Keldysh 嵌入层：branch == _keldysh × 均匀形切片（四块）" begin
        fd0 = DiracDelta(ω=0.8, α=0.4)
        fdisc = DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36])
        for (f, M) in ((fd0, 1), (fdisc, 2), (semicircular(1.0), 8))
            for (N, μv) in ((2, 0.0), (4, 0.3))
                t = 0.3 * N
                k1, _ = exact_fermionic_Δt(f; β=β, N=N, t=t, μ=μv, gfsolver=IFD.EDToulouseSolver(M))
                k2, _, basis, Δu = _exrt_formb_kernel_dense(f; β=β, N=N, t=t, μ=μv,
                                                            gfsolver=IFD.EDToulouseSolver(M),
                                                            return_legpos=true)
                slice = IFD._strict_blocks_from_legpos(basis, Δu)
                for (b1, b2) in ((:+, :+), (:+, :-), (:-, :+), (:-, :-))
                    # 嵌入层逐位（同一 Δ 的容器化恒等式）
                    @test branch(k2, b1, b2) == IFD._keldysh(b1, b2) .* slice(b1, b2)
                    # 发布核（结构化消浴）对均匀参照 ≈（不同舍入路径，同「消浴 vs 稠密」容差）
                    @test branch(k1, b1, b2) ≈ IFD._keldysh(b1, b2) .* slice(b1, b2) atol=1e-12
                end
            end
        end
    end

    @testset "结构化消浴边角：N=1 / K=1 / μ 平移非对称谱（无新增守卫）" begin
        # 路线 A 主体不受 u = U[1,1] ≈ 0 影响（E 块不可逆只在备选 Phase E 的
        # Woodbury 有害——裁决①后无切换面，不引入守卫；计划 §6.6）
        fdisc3 = DiscreteSpectrum([-1.3, 0.2, 0.8], [0.2025, 0.11, 0.36])
        for (f, M, N, μv, tv) in ((DiracDelta(ω=0.8, α=0.4), 1, 1, 0.25, 0.8),
                                  (fdisc3, 2, 1, 0.0, 0.3),
                                  (fdisc3, 2, 2, 0.5, 0.6),      # 大 μ 平移（非对称）
                                  (bounded(ω -> 1.0 + 0.5ω, -1.0, 1.0), 3, 3, 0.0, 0.9))
            k1, nd1 = exact_fermionic_Δt(f; β=β, N=N, t=tv, μ=μv, gfsolver=IFD.EDToulouseSolver(M))
            k2, nd2 = _exrt_formb_kernel_dense(f; β=β, N=N, t=tv, μ=μv, gfsolver=IFD.EDToulouseSolver(M))
            dev = maximum(abs.(reduce(hcat, [vec(branch(k1, b1, b2) .- branch(k2, b1, b2))
                                             for (b1, b2) in ((:+, :+), (:+, :-), (:-, :+), (:-, :-))])))
            @test dev < 1e-12
            @test abs(nd1 - nd2) < 1e-12 * max(1.0, abs(nd2))
        end
    end

end
println("费米实时 ExactEqualDistantKernel 金标准通过 ✓（Z 证书 + T2 ED 锚 + T1 对齐 + T3 标度）")
