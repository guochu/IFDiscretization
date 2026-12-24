# strictreal.jl —— 实时 Keldysh 轮廓严格核容器

"""
    ExactRealCorrelationFunction{P}(G₊₊, G₊₋, G₋₊, G₋₋) <: AbstractRealCorrelationFunction{P}

实时 Keldysh 严格核（ExactKernel 族）的装配级存储：四个分支配对块
`G[b1,b2][i, j]` = 系数 ā^{b1}_i · a^{b2}_j（`i, j` = 各支时间点 1..size(x, 1)，
时序即冻结核 contour_ordering 实时序）。点数由构造方决定：裸核 `exact_fermionic_Δt` /
`exact_bcs_Δt` 的容器每支 **N 点 = 胞号 c = 1..N**（与接口槽同号；2026-11-30 去零占位——
此前是 N+1 点、点 1 恒零，消费侧要取子块 `[2:N+1, 2:N+1]`；冻结核的实时 / 混合轴容器同为
N 点，但那是 Toeplitz 的 lag 序列、点在胞左端，与本容器的胞号不是一回事）；测试侧带踢 helper 与
raw 参照仍构造 N+1 点的块（节点 0 活）。四块相互独立（bath Schur 产物），
无 sector 关系（点值容器的 branch 推导在此不适用）。

`branch(x, b1, b2)` 按分支对直接返回对应字段（无损）。

块值 = **Keldysh 内嵌形**（2026-12-04 statistics-parameter plan §3.4）：均匀形消元
系数在容器化一步经 `_keldysh` 把跨支块翻成 Keldysh 相对号（与冻结核容器
`RealCorrelationFunction` 同一跨支约定）——`branch` 出口即 IF 指数系数，下游
（GTEMPO 消费层、世界线证书、GaussianStates 扩展）零符号直读；旧「跨支 Keldysh
负号由消费侧 blockification 期收编」的约定随符号搬家退役。统计参数 `P`：严格
实时核只有费米（`ExactRealCorrelationFunction{Fermion}`）。
"""
struct ExactRealCorrelationFunction{P<:AbstractParticle} <: AbstractRealCorrelationFunction{P}
    G₊₊::Matrix{ComplexF64}
    G₊₋::Matrix{ComplexF64}
    G₋₊::Matrix{ComplexF64}
    G₋₋::Matrix{ComplexF64}
    function ExactRealCorrelationFunction{P}(G₊₊::Matrix{ComplexF64},
                                             G₊₋::Matrix{ComplexF64},
                                             G₋₊::Matrix{ComplexF64},
                                             G₋₋::Matrix{ComplexF64}) where {P<:AbstractParticle}
        n = size(G₊₊, 1)
        all(m -> size(m) == (n, n), (G₊₋, G₋₊, G₋₋)) ||
            throw(DimensionMismatch("四块须同阶（$n×$n）"))
        new{P}(G₊₊, G₊₋, G₋₊, G₋₋)
    end
end

ExactRealCorrelationFunction(args...) = throw(ArgumentError(
    "the particle type is part of the container (P cannot be inferred from the data): " *
    "call ExactRealCorrelationFunction{Fermion}(...) (strict real-time kernels are fermionic only)"))

branch(x::ExactRealCorrelationFunction, b1::Symbol, b2::Symbol) =
    _strict_block(x, b1, b2)
branch(x::ExactRealCorrelationFunction; b1::Symbol, b2::Symbol) = branch(x, b1, b2)

_strict_block(x::ExactRealCorrelationFunction, b1::Symbol, b2::Symbol) =
    b1 === :+ ? (b2 === :+ ? x.G₊₊ : x.G₊₋) : (b2 === :+ ? x.G₋₊ : x.G₋₋)

Base.size(x::ExactRealCorrelationFunction, i::Int...) = size(x.G₊₊, i...)
Base.show(io::IO, ::MIME"text/plain", x::ExactRealCorrelationFunction) =
    print(io, "Exact Real Correlation Function [$(size(x, 1))] (4-block pairing)")
Base.:(==)(x::ExactRealCorrelationFunction, y::ExactRealCorrelationFunction) =
    x.G₊₊ == y.G₊₊ && x.G₊₋ == y.G₊₋ && x.G₋₊ == y.G₋₊ && x.G₋₋ == y.G₋₋
Base.isapprox(x::ExactRealCorrelationFunction, y::ExactRealCorrelationFunction; kwargs...) =
    isapprox(x.G₊₊, y.G₊₊; kwargs...) && isapprox(x.G₊₋, y.G₊₋; kwargs...) &&
    isapprox(x.G₋₊, y.G₋₊; kwargs...) && isapprox(x.G₋₋, y.G₋₋; kwargs...)

# Gaussian adapters supply branch signs already; only restore backward time order.
function _realtime_container(d, N)
    plus = 1:N
    minus = 2N:-1:N+1
    return ExactRealCorrelationFunction{Fermion}(
        d[plus,plus],d[plus,minus],d[minus,plus],d[minus,minus])
end
