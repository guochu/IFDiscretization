# Validated spectral data and Gaussian gates, independent of contour.
function _normal_spectral_data(f, μ, gfsolver)
    gfsolver isa EDToulouseSolver && gfsolver.nbath < 1 &&
        throw(ArgumentError("nbath must be positive"))
    es, vs, weights = _quad_nodes(f, μ, _nbath(gfsolver))
    all(isfinite, es) && all(isfinite, vs) && all(isfinite, weights) ||
        throw(ArgumentError("nonfinite bath spectrum"))
    all(>=(0), weights) || throw(ArgumentError("negative bath spectral weight"))
    keep = weights .> 0
    es = es[keep]
    vs = vs[keep]
    K = length(es)
    h = zeros(ComplexF64, K + 1, K + 1)
    h[1, 2:end] = conj.(vs)
    h[2:end, 1] = vs
    for k in 1:K
        h[k + 1, k + 1] = es[k]
    end
    return es, eigen(Hermitian(h))
end

_gaussian_gate(ev, λ) = ev.vectors * Diagonal(exp.(-λ .* ev.values)) * ev.vectors'
_normal_logZB(es, β) = sum(e -> max(0., -β * e) + log1p(exp(-abs(β * e))), es; init = 0.)

function _bcs_spectral_data(f, Δ, μ, gfsolver)
    iszero(μ) || throw(ArgumentError("BCS bath requires μ=0"))
    isfinite(Δ) || throw(ArgumentError("nonfinite pairing amplitude"))
    # Reuse normal-bath spectral validation, including the zero-bath case.
    es, _ = _normal_spectral_data(f, μ, gfsolver)
    _, vs, weights = _quad_nodes(f, μ, _nbath(gfsolver))
    vs = vs[weights .> 0]
    K = length(es)
    n = K + 1
    h = zeros(ComplexF64, n, n)
    h[1, 2:end] = conj.(vs)
    h[2:end, 1] = vs
    for k in 1:K
        h[k+1, k+1] = es[k]
    end
    pairing = diagm(vcat(0.0im, fill(ComplexF64(Δ), K)))
    # f=(d↑,P_k,d↓†,Q_k†); Hphysical = f† hN f + sum(es).
    hN = [h pairing; pairing' -transpose(h)]
    perm = vcat(1, n+1, collect(2:n), collect(n+2:2n))
    return es, eigen(Hermitian(hN[perm, perm]))
end

# Shared real-contour validation for the normal / BCS Gaussian adapters.
function _realtime_validate(β, N, t)
    N >= 1 || throw(ArgumentError("N must be positive"))
    β >= 0 || throw(ArgumentError("β must be nonnegative or Inf"))
    isfinite(t) || throw(ArgumentError("real contour length must be finite"))
end

# ---------------- Keldysh 内嵌约定（2026-12-04 statistics-parameter plan §3.4） ----------------

"跨支 Keldysh 相对号：`_keldysh(b1, b2) = b1 === b2 ? 1 : -1`。

严格实时核容器 `ExactRealCorrelationFunction` 的块存 **Keldysh 内嵌形**——消元
直接给出的均匀形系数（闭合边 −1、跨支块不带号）在后向支场改号 η⁻ → −η⁻、ā⁻ → −ā⁻
下等价于：闭合边系数 +1、核里恰含一条后向腿的项（= 跨支块）变号、同支块不变。
这与冻结核容器 `RealCorrelationFunction` 的跨支约定一致 ⟹ 下游（GTEMPO 消费层、
世界线证书、GaussianStates 扩展）对两种实时容器统一零符号直读。费米与 BCS 严格
核（bcs/exact/realtime.jl 的 pt）与测试侧独立参照共用本函数，勿在消费侧再补翻。"
_keldysh(b1::Symbol, b2::Symbol) = b1 === b2 ? 1 : -1

# ------------------------------ 谱离散（GL-M 求积节点，
# 浴 h₀ 按需内联构造；← QuAPI/exactif/test/exactif_api.jl 原样移植） -------

"GL-M 求积节点上的谱数据（求积节点，非物理模式）。μ = 谱平移。"
function _quad_nodes(f::AbstractBoundedFunction, μ::Real, M::Int)
    lb, ub = lowerbound(f), upperbound(f)
    xs, ws = gauss_legendre(M)
    half = (ub - lb) / 2
    Es = [(lb + ub) / 2 + half * x - μ for x in xs]
    wΓ = [half * w * f((lb + ub) / 2 + half * x) for (x, w) in zip(xs, ws)]
    Vsq = sqrt.(max.(wΓ, 0.0))
    return Es, Vsq, wΓ
end

# 离散谱 = 物理模式直取（严格核的浴侧是二次型——离散浴下核天然精确，无求积
# 误差；模式数 = 谱线数，gfsolver 的 nbath 不消费，EDToulouseSolver docstring
# 「离散谱 = 谱线数目」的实装）。死模过滤契约沿用：wΓ ≤ 0 的线剔除
# （α = 0 线 = 死模，K ≥ 1 守卫不变）。
_quad_nodes(f::DiracDelta, μ::Real, ::Int) =
    ([f.ω - μ], [sqrt(max(f.α, 0.0))], [Float64(f.α)])

_quad_nodes(f::DiscreteSpectrum, μ::Real, ::Int) =
    (collect(Float64.(frequencies(f))) .- μ,
     sqrt.(max.(spectrumvalues(f), 0.0)),
     collect(Float64.(spectrumvalues(f))))
