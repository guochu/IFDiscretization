# =============================================================================
# _kicks_helper.jl —— 带踢算符忠实核构造（金标准测试专用 helper）
#
# 2026-11-22 从 src/fermions/exact/fermionic.jl 移出：带踢核（核内携带杂质
# 踢相位，Z ≡ 1 机器、观测量 = 门序列的精确收缩）不属于 exact 核族的
# 「纯耦合项严格核」导出契约（见 real.jl exact_fermionic_Δt docstring），
# 但其 Z≡1 证书是底层 W/Schur 数学的最锐利锚——保留为金标准测试 helper。
# 本文件在测试作用域定义，引用 IFD._quad_nodes/IFD._nbath。
# 2026-12-25：腿位换算与容器化（_exrt_legpos / _strict_blocks_from_legpos /
# _strict_real_from_legpos）自 src/fermions/exact/real.jl 迁入（2026-12-25
# 后端收口：src 只留存活装配路线；函数体逐字保留，类型引用显式写 IFD.）。
# =============================================================================

"腿位（接口槽节点 j0；+ 支在前，支内 (a, ā) 相邻），1-based。带踢路径用
节点 j0 = 0..N（节点 0 活）。"
_exrt_legpos(j0::Int, br::Symbol, ā::Bool) = 4 * j0 + (br === :+ ? 0 : 2) + (ā ? 2 : 1)

# 严格容器的分支块切片：腿基序（chain/legpos 同构）→ 各分支 (ā 行, a 列) 块
_strict_blocks_from_legpos(basis::Vector{GrassmannContourIndex}, Δ::Matrix{ComplexF64}) =
    (b1, b2) -> Δ[[i for (i, l) in enumerate(basis) if l.branch == b1 && l.conj],
                  [j for (j, l) in enumerate(basis) if l.branch == b2 && !l.conj]]
# 容器块 = Keldysh 内嵌形（2026-12-04 statistics-parameter plan §3.4）：入参 Δ
# 仍是均匀形腿位矩阵（消元直接系数），容器化一步经 `IFD._keldysh` 把跨支块翻成
# Keldysh 内嵌形——与冻结核容器跨支约定一致，下游零符号直读。
_strict_real_from_legpos(basis::Vector{GrassmannContourIndex}, Δ::Matrix{ComplexF64}) = begin
    B = _strict_blocks_from_legpos(basis, Δ)          # 均匀形切片
    embed(b1, b2) = IFD._keldysh(b1, b2) .* B(b1, b2) # 跨支块 × (−1) 内嵌化
    ExactRealCorrelationFunction{Fermion}(embed(:+, :+), embed(:+, :-),
                                          embed(:-, :+), embed(:-, :-))
end



"""
    exact_fermionic_Δt_cells(f; β, cells, μ=0, gfsolver=EDToulouseSolver(64), kicks)
        -> (ExactRealCorrelationFunction, normdelta)

实时 Keldysh 严格核的逐 cell 调度版：`cells[k]` = 第 k 个 Keldysh cell 的演化
长度（可取 0/负），`kicks[k]` = 第 k 个 gap 的杂质踢相位 x_k = e^{−iα_k·ε_d}
（默认全 1 = 纯浴对象）。腿点数 = length(cells)+1（节点 0..N；冻结核实时容器是节点 0..N−1，
这里的末时刻节点是带踢布局自带的）。

构造（← QuAPI/src/exactfermionic.jl `exact_fermionic_Δt_cells` 移植 + 带踢
复合）：gap 复合单粒子矩阵 + 支 = D(x_k)·W_k（杂质输出行 ×x_k），− 支 = 其
伴随 W_k†D†（杂质输入列 ×x̄_k）；W = e^{−i·cell·h}（星形耦合，杂质槽 ε=0）
前向/伴随插入，bath 侧闭合边（(+,N)→(−,N) 费米迹负号）与热边
(+,0)→(−,0) n̄ₖ(1+rγ̄γ) 进 BB，Schur 消 bath 腿后减单位骨架 C0 得 IF-only Δ。

**normdelta = Πₖ n̄ₖ · det(BB)**（必要常数项）。装配契约（金标准
`test/exact/fermionic_realtime.jl`）：紧凑 (ā,a) 装配 = 测度 −1 + 单位链 +
闭合边 (ā⁻_N,a⁺_N)·(−1) + 真空 ρ₀ ⟹ Z = normdelta·det(装配)；
**n̄_vac = Z·(1 − A⁻¹[row(ā⁻_N), col(a⁺_N)])**（(order,N) ∈ {1,2}×{2,3}
四点 machine 钉定）。**kicks 为幺正门相位（|x_k|=1）时全因子幺正 ⟹
Z ≡ 1 机器精确（任意 ε_d、任意调度）**，观测量 = 门序列 Γ(D(x)·W) 的精确
收缩（补零 pair 网格调度下即 Strang 门链的机器精确实现：order 2 δt²、
order 1 δt¹，两阶真实分离）。BB 消元走块结构求解（O(N·K²·Limp + K³)，
稠密参照留在 `_exrt_strict_kernel_dense`）。
"""
function exact_fermionic_Δt_cells(f::AbstractBoundedFunction;
                                  β::Real, cells::AbstractVector{<:Real},
                                  μ::Real=0,
                                  gfsolver::ToulouseSolver=EDToulouseSolver(64),
                                  kicks::AbstractVector{<:Number}=ones(length(cells)))
    length(kicks) == length(cells) ||
        throw(DimensionMismatch("kicks 须与 cells 等长（每 gap 一个踢相位）"))
    return _exrt_strict_kernel(f, collect(Float64.(cells)), Float64(β), μ,
                               IFD._nbath(gfsolver), ComplexF64.(kicks))
end

function _exrt_strict_kernel(f::AbstractBoundedFunction, cells::Vector{Float64},
                             β::Float64, μ::Real, M::Int,
                             kicks::Vector{ComplexF64}=ones(length(cells)))
    N = length(cells)
    N >= 1 || throw(ArgumentError("cell schedule must carry at least one cell"))
    Es, Vsq, wΓ = IFD._quad_nodes(f, μ, M)
    keep = wΓ .> 0                      # 剔除谱为零区域的节点（死模不改配分）
    εs = Es[keep]
    Vs = Vsq[keep]
    K = length(εs)
    K >= 1 || throw(ArgumentError("谱在支撑上的积分为零（或非正）"))
    # bath+耦合 cell（杂质槽 ε=0）+ 带踢复合：+ 支 = D(x)·W（杂质输出行 ×x）、
    # − 支 = 伴随 W†D†（杂质输入列 ×x̄）
    _W(step) = begin
        h = zeros(ComplexF64, K + 1, K + 1)
        for k in 1:K
            h[1, k+1] = h[k+1, 1] = Vs[k]
            h[k+1, k+1] = εs[k]
        end
        exp(-1.0im * step .* h)
    end
    Ws = [_W(cell) for cell in cells]
    Limp = 4 * (N + 1)                  # 杂质腿（ā 行 = a 列）
    Nb = K * (2 * N + 2)                # bath 配对维数（每模式 2(N+1) 个 (γ̄,γ) 槽）
    bidx(k, br, j0) = (k - 1) * (2N + 2) + (br === :+ ? j0 : N + 1 + j0) + 1
    II = zeros(ComplexF64, Limp, Limp)
    IB = zeros(ComplexF64, Limp, Nb)
    BI = zeros(ComplexF64, Nb, Limp)
    for j0 in 0:N, br in (:+, :-)       # Berezin 测度 −āa
        II[_exrt_legpos(j0, br, true), _exrt_legpos(j0, br, false)] -= 1
    end
    for cell in 1:N
        W = Ws[cell]
        x = kicks[cell]
        # + 支：D(x)·W——杂质输出行 ×x
        II[_exrt_legpos(cell, :+, true), _exrt_legpos(cell - 1, :+, false)] += x * W[1, 1]
        for km in 1:K
            IB[_exrt_legpos(cell, :+, true), bidx(km, :+, cell - 1)] += x * W[1, km+1]
            BI[bidx(km, :+, cell), _exrt_legpos(cell - 1, :+, false)] += W[km+1, 1]
        end
        # − 支：伴随 W†D†——conj-转置 + 杂质输入列 ×x̄
        xc = conj(x)
        II[_exrt_legpos(cell - 1, :-, true), _exrt_legpos(cell, :-, false)] +=
            xc * conj(W[1, 1])
        for km in 1:K
            IB[_exrt_legpos(cell - 1, :-, true), bidx(km, :-, cell)] += conj(W[km+1, 1])
            BI[bidx(km, :-, cell - 1), _exrt_legpos(cell, :-, false)] +=
                xc * conj(W[1, km+1])
        end
    end
    # bath 闭合边（费米迹负号）与热边只进 BB——结构化求解吸收
    θ = [let nk = 1 / (exp(β * εs[k]) + 1); nk / (1 - nk) end for k in 1:K]
    Wb = [Ws[c][2:end, 2:end] for c in 1:N]        # 每 cell 的 bath K×K 块
    X, detBB = _exrt_schur_structured(Wb, θ, BI, K, N)
    Mt = II - IB * X
    C0 = zeros(ComplexF64, Limp, Limp)  # 单位动能骨架（x = 1）：测度 + 单位动能
    for j0 in 0:N, br in (:+, :-)
        C0[_exrt_legpos(j0, br, true), _exrt_legpos(j0, br, false)] -= 1
    end
    for cell in 1:N
        C0[_exrt_legpos(cell, :+, true), _exrt_legpos(cell - 1, :+, false)] += 1
        C0[_exrt_legpos(cell - 1, :-, true), _exrt_legpos(cell, :-, false)] += 1
    end
    Δ = Mt - C0
    basis = [GrassmannContourIndex(j0 + 1, br, 1, c)
             for j0 in 0:N for br in (:+, :-) for c in (false, true)]
    nbar = [1 / (exp(β * ε) + 1) for ε in εs]
    # 真空权重归一 Π(1−n̄ₖ)（← QuAPI exactfermionic.jl `prefactor` 约定逐字——
    # 勿换物理占据 Πn̄ₖ：差每模 e^{βεₖ}，对称谱下不可见、非对称离散谱 Z 证书
    # 直接破；与稠密参照路径同款注释）
    return _strict_real_from_legpos(basis, Δ), prod(1 .- nbar) * detBB
end

"""
BB 的块结构求解（分配函数内部；块行/列 = (branch, node)，每块 K×K）：

    BB = [B₊  C₀]   B₊ = 下双对角：diag −I、(c, c−1) 块 = Wb[c]
        [C₁  B₋]   B₋ = 上双对角：diag −I、(c−1, c) 块 = adjoint(Wb[c])
                   C₀[(+,0),(−,0)] = diag(θ)（热边 n̄/(1−n̄)）
                   C₁[(−,N),(+,N)] = −I（费米迹闭合边）

`BB·X = BI` 经仿射前推求解（P := X₊[N] 为参数：− 支后推、node-0 耦合、
+ 支前推，(I − A₊[N])·P = b₊[N] 一次 K×K 解后回代）；
**det(BB) = det(I_K + Φ·diag(θ)·Ψ)**，Φ = Wb[N]⋯Wb[1]（+ 支单融）、
Ψ = adj(Wb[1])⋯adj(Wb[N])（− 支逆单融）——两条双对角块的 (−1)^{K(N+1)}
因子相消。复杂度 O(N·K²·Limp + K³)，稠密路径 O((KN)³)。
"""
function _exrt_schur_structured(Wb::Vector{Matrix{ComplexF64}}, θ::Vector{Float64},
                                BI::Matrix{ComplexF64}, K::Int, N::Int)
    L = size(BI, 2)
    Θ = Diagonal(ComplexF64.(θ))
    stride = N + 1                      # bidx 的 +/− 支块行距
    Yp(j) = view(BI, (0:K-1) .* (2N+2) .+ (j+1), :)          # (+, j) 块行
    Ym(j) = view(BI, (0:K-1) .* (2N+2) .+ (stride+j+1), :)   # (−, j) 块行
    # − 支仿射后推：X₋[g] = A₋[g]·P + b₋[g]，X₋[N] = −Y₋[N] − P
    A₋ = Vector{Matrix{ComplexF64}}(undef, N + 1)
    b₋ = Vector{Matrix{ComplexF64}}(undef, N + 1)
    A₋[N+1] = -Matrix{ComplexF64}(I, K, K)
    b₋[N+1] = -Matrix{ComplexF64}(Ym(N))
    for c in N:-1:1                     # cell c：块 ((c−1), c) = adj(Wb[c])
        Cadj = adjoint(Wb[c])
        A₋[c] = Cadj * A₋[c+1]
        b₋[c] = Cadj * b₋[c+1] - Matrix{ComplexF64}(Ym(c - 1))
    end
    # node-0 热角耦合 + + 支前推
    A₊0 = Θ * A₋[1]
    b₊0 = Θ * b₋[1] - Matrix{ComplexF64}(Yp(0))
    A₊ = Vector{Matrix{ComplexF64}}(undef, N + 1)
    b₊ = Vector{Matrix{ComplexF64}}(undef, N + 1)
    A₊[1] = A₊0
    b₊[1] = b₊0
    for s in 2:(N + 1)                  # 槽位 s ↔ 节点 s−1；节点 s−1 行用 cell s−1
        A₊[s] = Wb[s-1] * A₊[s-1]
        b₊[s] = Wb[s-1] * b₊[s-1] - Matrix{ComplexF64}(Yp(s - 1))
    end
    # 一致性：(I − A₊[N])·P = b₊[N]
    P = (Matrix{ComplexF64}(I, K, K) - A₊[N+1]) \ b₊[N+1]
    # 回代装配 X（BI 的行布局）
    X = Matrix{ComplexF64}(undef, size(BI)...)
    Xm = [Matrix{ComplexF64}(Ym(N))]    # X₋ 节点缓存
    x₋ = -Matrix{ComplexF64}(Ym(N)) - P
    X[(0:K-1) .* (2N+2) .+ (stride+N+1), :] .= x₋
    for c in N:-1:1
        x₋ = adjoint(Wb[c]) * x₋ - Matrix{ComplexF64}(Ym(c - 1))
        X[(0:K-1) .* (2N+2) .+ (stride+c), :] .= x₋
    end
    x₊ = Θ * x₋ - Matrix{ComplexF64}(Yp(0))
    X[(0:K-1) .* (2N+2) .+ 1, :] .= x₊
    for s in 2:(N + 1)
        x₊ = Wb[s-1] * x₊ - Matrix{ComplexF64}(Yp(s - 1))
        X[(0:K-1) .* (2N+2) .+ s, :] .= x₊
    end
    # det(BB) = det(I_K + Φ·Θ·Ψ)
    Φ = Matrix{ComplexF64}(I, K, K)
    Ψ = Matrix{ComplexF64}(I, K, K)
    for c in 1:N
        Φ = Wb[c] * Φ
        Ψ = Ψ * adjoint(Wb[c])
    end
    detBB = det(Matrix{ComplexF64}(I, K, K) + Φ * Θ * Ψ)
    return X, detBB
end

# 稠密参照路径（机器等价性检验用；O((KN)³) 时间 + O((KN)²) 内存，勿用于大规模）
function _exrt_strict_kernel_dense(f::AbstractBoundedFunction, cells::Vector{Float64},
                                   β::Float64, μ::Real, M::Int,
                                   kicks::Vector{ComplexF64}=ones(length(cells)))
    N = length(cells)
    Es, Vsq, wΓ = IFD._quad_nodes(f, μ, M)
    keep = wΓ .> 0
    εs = Es[keep]
    Vs = Vsq[keep]
    K = length(εs)
    _W(step) = begin
        h = zeros(ComplexF64, K + 1, K + 1)
        for k in 1:K
            h[1, k+1] = h[k+1, 1] = Vs[k]
            h[k+1, k+1] = εs[k]
        end
        exp(-1.0im * step .* h)
    end
    Ws = [_W(cell) for cell in cells]
    Limp = 4 * (N + 1)
    Nb = K * (2 * N + 2)
    bidx(k, br, j0) = (k - 1) * (2N + 2) + (br === :+ ? j0 : N + 1 + j0) + 1
    II = zeros(ComplexF64, Limp, Limp)
    IB = zeros(ComplexF64, Limp, Nb)
    BI = zeros(ComplexF64, Nb, Limp)
    BB = zeros(ComplexF64, Nb, Nb)
    for j0 in 0:N, br in (:+, :-)
        II[_exrt_legpos(j0, br, true), _exrt_legpos(j0, br, false)] -= 1
        for k in 1:K
            BB[bidx(k, br, j0), bidx(k, br, j0)] -= 1
        end
    end
    for cell in 1:N
        W = Ws[cell]
        x = kicks[cell]
        II[_exrt_legpos(cell, :+, true), _exrt_legpos(cell - 1, :+, false)] += x * W[1, 1]
        for km in 1:K
            IB[_exrt_legpos(cell, :+, true), bidx(km, :+, cell - 1)] += x * W[1, km+1]
            BI[bidx(km, :+, cell), _exrt_legpos(cell - 1, :+, false)] += W[km+1, 1]
            for kn in 1:K
                BB[bidx(km, :+, cell), bidx(kn, :+, cell - 1)] += W[km+1, kn+1]
            end
        end
        xc = conj(x)
        II[_exrt_legpos(cell - 1, :-, true), _exrt_legpos(cell, :-, false)] +=
            xc * conj(W[1, 1])
        for km in 1:K
            IB[_exrt_legpos(cell - 1, :-, true), bidx(km, :-, cell)] += conj(W[km+1, 1])
            BI[bidx(km, :-, cell - 1), _exrt_legpos(cell, :-, false)] +=
                xc * conj(W[1, km+1])
            for kn in 1:K
                BB[bidx(km, :-, cell - 1), bidx(kn, :-, cell)] += conj(W[kn+1, km+1])
            end
        end
    end
    for k in 1:K
        BB[bidx(k, :-, N), bidx(k, :+, N)] += -1
        nk = 1 / (exp(β * εs[k]) + 1)
        BB[bidx(k, :+, 0), bidx(k, :-, 0)] += nk / (1 - nk)
    end
    Mt = II - IB * (BB \ BI)
    C0 = zeros(ComplexF64, Limp, Limp)
    for j0 in 0:N, br in (:+, :-)
        C0[_exrt_legpos(j0, br, true), _exrt_legpos(j0, br, false)] -= 1
    end
    for cell in 1:N
        C0[_exrt_legpos(cell, :+, true), _exrt_legpos(cell - 1, :+, false)] += 1
        C0[_exrt_legpos(cell - 1, :-, true), _exrt_legpos(cell, :-, false)] += 1
    end
    Δ = Mt - C0
    basis = [GrassmannContourIndex(j0 + 1, br, 1, c)
             for j0 in 0:N for br in (:+, :-) for c in (false, true)]
    nbar = [1 / (exp(β * ε) + 1) for ε in εs]
    # 真空权重归一 Π(1−n̄ₖ)（← QuAPI exactfermionic.jl `prefactor` 约定逐字——
    # Berezin 测度每 bath pair 的真空投影归一；勿换物理占据 Πn̄ₖ：那差每模
    # e^{βεₖ}，对称谱（Σεₖ=0，金标准半圆/T2 双线）下不可见、非对称离散谱
    # （DiracDelta/DiscreteSpectrum）Z 证书直接破（2026-11-21 定谳修复，
    # 三谱 + μ 平移 Z ≡ 1 机器验证）
    return _strict_real_from_legpos(basis, Δ), prod(1 .- nbar) * det(BB)
end
