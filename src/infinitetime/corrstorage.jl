# corrstorage —— 无穷温窗的四个 cache 与统计无关的增长驱动（← QuAPI/src/infinitetime/
# {imagtime,realtime}.jl 的存储部分 + compute! / branch）。cache 不是 AbstractCorrelationFunction、
# 不带统计参数：统计由浴类型参数携带，转换构造器用 particletype(bath) 定 P。

"""
    struct InfiniteImagCorrelationCache{B <: Vacuum}

Incrementally grown, translationally invariant imaginary-time hybridization
function of a `Vacuum` (zero-temperature) bath.

The Toeplitz vectors `ηⱼₖ`/`ηₖⱼ` are extended one node at a time by
`compute_next!` until the amplitude of the newest node (max abs over all
grown vectors) falls below `rtol*δτ^2` — a threshold on the continuous
hybridization function, so the truncation point is independent of the step
size — or a maximum iteration count is reached; `compute!` drives the growth
and `current_size`/`current_temperature` report the current number of nodes
and the covered imaginary time.

The two Toeplitz vectors are stored as a `CorrelationMatrix{Float64}` (field
`data`); `ηⱼₖ`/`ηₖⱼ` are aliases of its two halves (the QuAPI field names).
"""
struct InfiniteImagCorrelationCache{B<:Vacuum}
    data::CorrelationMatrix{Float64}
    bath::B
    δτ::Float64
end

function Base.getproperty(x::InfiniteImagCorrelationCache, s::Symbol)
    (s === :ηⱼₖ || s === :ηₖⱼ) && return getproperty(getfield(x, :data), s)
    return getfield(x, s)
end
Base.propertynames(::InfiniteImagCorrelationCache) = (:data, :bath, :δτ, :ηⱼₖ, :ηₖⱼ)

"""
    current_size(x::InfiniteImagCorrelationCache) -> Int
    current_size(x::InfiniteRealCorrelationCache) -> Int
    current_size(x::InfiniteBCSImagCorrelationCache) -> Int
    current_size(x::InfiniteBCSRealCorrelationCache) -> Int

Number of nodes of the incrementally grown Toeplitz vectors.
"""
current_size(x::InfiniteImagCorrelationCache) = length(x.data.ηⱼₖ)

"""
    current_temperature(x::InfiniteImagCorrelationCache)
    current_temperature(x::InfiniteBCSImagCorrelationCache)

Covered imaginary-time window, `current_size(x) * x.δτ`.
"""
current_temperature(x::InfiniteImagCorrelationCache) = current_size(x) * x.δτ
_step(x::InfiniteImagCorrelationCache) = x.δτ
_tail(x::InfiniteImagCorrelationCache) = _amp(x, current_size(x))

InfiniteImagCorrelationCache(bath::Vacuum, δτ::Real) =
    InfiniteImagCorrelationCache(CorrelationMatrix(Float64[], Float64[]), bath, convert(Float64, δτ))

"标准虚时容器（副本，不与 cache 共享存储；统计 `P` 取自浴）"
ImagCorrelationFunction(x::InfiniteImagCorrelationCache) =
    ImagCorrelationFunction{particletype(x.bath)}(CorrelationMatrix(copy(x.data.ηⱼₖ), copy(x.data.ηₖⱼ)))

"""
    struct InfiniteRealCorrelationCache{B <: AbstractNormalBath}

Incrementally grown, translationally invariant real-time hybridization
function on the closed Keldysh contour.

The Toeplitz vectors are extended one node at a time by `compute_next!` until
every lag of the most recent half window has an amplitude (max abs over all
grown vectors) below `rtol*δt^2` — a threshold on the continuous hybridization
function, so the truncation point is independent of the step size — after
which the cache is trimmed back to that half window (or a maximum iteration
count is reached); `compute!` drives the growth and `current_size`/`current_time`
report the current number of nodes and the covered real time.
`branch(x; b1, b2)` with `b1, b2 ∈ (:+, :-)` returns the corresponding Keldysh
sub-block as a `CorrelationMatrix`.

Storage: the two same-branch blocks `G₊₊ = (a, b)` and `G₋₋ = (c, d)`, each a
`CorrelationMatrix{ComplexF64}`; the cross-branch blocks are derived by pure
sign combinations (the unified convention of `RealCorrelationFunction`):

    (+,+): (a, b)    (+,−): (−c, −b)    (−,+): (−a, −d)    (−,−): (c, d)

For fermionic baths `(c, d)` are integrated independently (complex-spectrum
safe, same as `fermionic_Δt`); for bosonic baths `(c, d) = (conj(b), conj(a))`
(exact for the real-valued spectra, same as `bosonic_Δt`).  `ηⱼₖ`/`ηₖⱼ` are
aliases of the two halves of `G₊₊` (the QuAPI field names).
"""
struct InfiniteRealCorrelationCache{B<:AbstractNormalBath}
    G₊₊::CorrelationMatrix{ComplexF64}
    G₋₋::CorrelationMatrix{ComplexF64}
    bath::B
    δt::Float64
end

function Base.getproperty(x::InfiniteRealCorrelationCache, s::Symbol)
    (s === :ηⱼₖ || s === :ηₖⱼ) && return getproperty(getfield(x, :G₊₊), s)
    return getfield(x, s)
end
Base.propertynames(::InfiniteRealCorrelationCache) = (:G₊₊, :G₋₋, :bath, :δt, :ηⱼₖ, :ηₖⱼ)

current_size(x::InfiniteRealCorrelationCache) = length(x.G₊₊.ηⱼₖ)

"""
    current_time(x::InfiniteRealCorrelationCache)
    current_time(x::InfiniteBCSRealCorrelationCache)

Covered real-time window, `current_size(x) * x.δt`.
"""
current_time(x::InfiniteRealCorrelationCache) = current_size(x) * x.δt
_step(x::InfiniteRealCorrelationCache) = x.δt
_tail(x::InfiniteRealCorrelationCache) = _amp(x, current_size(x))

InfiniteRealCorrelationCache(bath::AbstractNormalBath, δt::Real) =
    InfiniteRealCorrelationCache(CorrelationMatrix(ComplexF64[], ComplexF64[]),
                                 CorrelationMatrix(ComplexF64[], ComplexF64[]), bath, convert(Float64, δt))

"""
    branch(x::InfiniteRealCorrelationCache, b1::Symbol, b2::Symbol) -> CorrelationMatrix{ComplexF64}
    branch(x::InfiniteRealCorrelationCache; b1::Symbol, b2::Symbol)

One of the four Keldysh blocks of the incrementally grown real-time cache, as
a `CorrelationMatrix{ComplexF64}` **copy** (not sharing storage with the
cache).  Unified convention (statistics independent — the cross branches carry
the Keldysh relative minus signs, identical to `RealCorrelationFunction`):

    (+,+): (a, b)    (+,−): (−c, −b)    (−,+): (−a, −d)    (−,−): (c, d)

with `a, b` the two halves of `x.G₊₊` and `c, d` those of `x.G₋₋` (so
`x.ηⱼₖ = a`, `x.ηₖⱼ = b`).
"""
function branch(x::InfiniteRealCorrelationCache, b1::Symbol, b2::Symbol)
    (b1 in (:+, :-)) || throw(ArgumentError("branch must be :+ or :-"))
    (b2 in (:+, :-)) || throw(ArgumentError("branch must be :+ or :-"))
    if b1 == :+
        return b2 == :+ ? CorrelationMatrix(copy(x.G₊₊.ηⱼₖ), copy(x.G₊₊.ηₖⱼ)) :
                         CorrelationMatrix(.-x.G₋₋.ηⱼₖ, .-x.G₊₊.ηₖⱼ)
    else
        return b2 == :+ ? CorrelationMatrix(.-x.G₊₊.ηⱼₖ, .-x.G₋₋.ηₖⱼ) :
                         CorrelationMatrix(copy(x.G₋₋.ηⱼₖ), copy(x.G₋₋.ηₖⱼ))
    end
end
branch(x::InfiniteRealCorrelationCache; b1::Symbol, b2::Symbol) = branch(x, b1, b2)

"标准实时容器（交叉对存储，同 `RealCorrelationFunction`；副本）"
RealCorrelationFunction(x::InfiniteRealCorrelationCache) =
    RealCorrelationFunction{particletype(x.bath)}(branch(x, :+, :-), branch(x, :-, :+))

"""
    struct InfiniteBCSImagCorrelationCache{B <: AbstractBCSBath, T <: Number}

BCS counterpart of `InfiniteImagCorrelationCache` (QuAPI has none): the four
Bogoliubov-folded spectra `(u², uv, vu, v²)·A` each grow inside their own
standard block container (`ImagCorrelationFunction{Fermion, T}`, field
`data`), extended in lockstep by `compute_next!`.  The decay criterion takes
the maximum over the newest elements of all eight Toeplitz vectors.  The
element type `T` follows the pairing gap: `Float64` for a real `Δ`,
`ComplexF64` for a complex `Δ` (same as `bcs_Δτ`).
"""
struct InfiniteBCSImagCorrelationCache{B<:AbstractBCSBath, T<:Number}
    data::NTuple{4, ImagCorrelationFunction{Fermion, T}}
    bath::B
    δτ::Float64
end

"""
    struct InfiniteBCSRealCorrelationCache{B <: AbstractBCSBath}

BCS counterpart of `InfiniteRealCorrelationCache` (QuAPI has none): the four
Bogoliubov-folded spectra `(u², uv, vu, v²)·A` each grow inside their own
standard cross-pair container (`RealCorrelationFunction{Fermion}`, field
`data`), extended in lockstep by `compute_next!`.  The decay criterion takes
the maximum over the newest elements of all sixteen Toeplitz vectors.
"""
struct InfiniteBCSRealCorrelationCache{B<:AbstractBCSBath}
    data::NTuple{4, RealCorrelationFunction{Fermion, CorrelationMatrix{ComplexF64}}}
    bath::B
    δt::Float64
end

current_size(x::InfiniteBCSImagCorrelationCache) = length(x.data[1].data.ηⱼₖ)
current_temperature(x::InfiniteBCSImagCorrelationCache) = current_size(x) * x.δτ
_step(x::InfiniteBCSImagCorrelationCache) = x.δτ
_tail(x::InfiniteBCSImagCorrelationCache) = _amp(x, current_size(x))

current_size(x::InfiniteBCSRealCorrelationCache) = length(x.data[1].G₊₋.ηⱼₖ)
current_time(x::InfiniteBCSRealCorrelationCache) = current_size(x) * x.δt
_step(x::InfiniteBCSRealCorrelationCache) = x.δt
_tail(x::InfiniteBCSRealCorrelationCache) = _amp(x, current_size(x))

"标准 BCS 容器（副本）：四个折叠谱容器按有限核同一规则组合（`_bcs_corr` 原样）"
BCSCorrelationFunction(x::Union{InfiniteBCSImagCorrelationCache, InfiniteBCSRealCorrelationCache}) =
    _bcs_corr(x.data...)

# ---- 增长驱动（统计无关）。帽语义 = ext 现行 _growth_cap：maxiter = round(maxwindow/δ)，最多 maxiter+1 个 lag ----
# 窗口帽 → maxiter（四舍六入五取偶）；三条守卫：δ > 0、maxwindow > 0、maxiter ≥ 1（窗口 < 半个步长）
function _maxiter(maxwindow::Real, δ::Real)
    δ > 0 || throw(ArgumentError("lattice step must be positive, got $δ"))
    maxwindow > 0 || throw(ArgumentError("maxwindow must be positive, got $maxwindow"))
    maxiter = round(Int, maxwindow / δ)
    maxiter >= 1 || throw(ArgumentError("maxwindow=$maxwindow is smaller than one step δ=$δ"))
    return maxiter
end

# 缺省阈 = 旧 atol = 1e-6 在 δ = 0.1 的等效值（阈值 rtol·δ² 是连续 hybridization function 的幅度阈）
const _DEFAULT_RTOL = 1.0e-4

"第 n 个节点（向量下标 n ↔ lag n−1）在全部已增长向量上的最大模"
_amp(x::InfiniteImagCorrelationCache, n::Int) = max(abs(x.data.ηⱼₖ[n]), abs(x.data.ηₖⱼ[n]))
_amp(x::InfiniteRealCorrelationCache, n::Int) =
    max(abs(x.G₊₊.ηⱼₖ[n]), abs(x.G₊₊.ηₖⱼ[n]), abs(x.G₋₋.ηⱼₖ[n]), abs(x.G₋₋.ηₖⱼ[n]))
function _amp(x::InfiniteBCSImagCorrelationCache, n::Int)   # 实数累加器：复 Δ 时向量是 ComplexF64
    m = 0.0
    for c in x.data
        m = max(m, abs(c.data.ηⱼₖ[n]), abs(c.data.ηₖⱼ[n]))
    end
    return m
end
function _amp(x::InfiniteBCSRealCorrelationCache, n::Int)
    m = 0.0
    for c in x.data
        m = max(m, abs(c.G₊₋.ηⱼₖ[n]), abs(c.G₊₋.ηₖⱼ[n]), abs(c.G₋₊.ηⱼₖ[n]), abs(c.G₋₊.ηₖⱼ[n]))
    end
    return m
end

"回裁到前 n 个节点（lag 0…n−1）"
_trim!(x::InfiniteImagCorrelationCache, n::Int) = (resize!(x.data.ηⱼₖ, n); resize!(x.data.ηₖⱼ, n))
function _trim!(x::InfiniteRealCorrelationCache, n::Int)
    for v in (x.G₊₊.ηⱼₖ, x.G₊₊.ηₖⱼ, x.G₋₋.ηⱼₖ, x.G₋₋.ηₖⱼ)
        resize!(v, n)
    end
end
function _trim!(x::InfiniteBCSImagCorrelationCache, n::Int)
    for c in x.data
        resize!(c.data.ηⱼₖ, n)
        resize!(c.data.ηₖⱼ, n)
    end
end
function _trim!(x::InfiniteBCSRealCorrelationCache, n::Int)
    for c in x.data
        for v in (c.G₊₋.ηⱼₖ, c.G₊₋.ηₖⱼ, c.G₋₊.ηⱼₖ, c.G₋₊.ηₖⱼ)
            resize!(v, n)
        end
    end
end

"最后一个仍 > thr 的 lag；没有则 0"
function _lastabove(x, thr::Float64)
    n = current_size(x)                       # 向量下标 n ↔ lag n−1
    while n >= 2 && _amp(x, n) <= thr
        n -= 1
    end
    return n - 1
end

_isreal(x) = x isa Union{InfiniteRealCorrelationCache,InfiniteBCSRealCorrelationCache}

# 逐 lag 增长到衰减判据命中或窗口用尽（达到窗口仍未衰减则告警）；返回节点数。已衰减的 cache 不动（可续长）。
# 阈值 thr = rtol·δ²：核元素 ∝ δ²，rtol 是连续 hybridization function 的幅度阈，截断时刻不随步长漂。
# 虚轴：最新节点幅值 ≤ thr 即停（零温虚时核是正权重指数叠加，单调）。
# 实轴：最后一个 > thr 的 lag（恒保留 lag 1）之后，还需最近同样长的半窗全部 ≤ thr 才停，停后回裁到半窗
# （单 lag 规则会停在振荡包络的近零点上）。
function _grow!(x, rtol::Real, maxwindow::Real, windowname)
    maxiter = _maxiter(maxwindow, _step(x))
    thr = convert(Float64, rtol) * _step(x)^2
    realaxis = _isreal(x)
    last = realaxis ? max(_lastabove(x, thr), 1) : 0
    while current_size(x) <= maxiter
        K = current_size(x) - 1                            # 最新 lag
        if realaxis ? (K >= 2 && last <= K ÷ 2) : (K >= 1 && _tail(x) <= thr)
            realaxis && _trim!(x, K ÷ 2 + 1)               # 裁掉已验证 ≤ thr 的后半窗
            return current_size(x)
        end
        compute_next!(x)
        K′ = current_size(x) - 1
        (realaxis && K′ >= 1 && _amp(x, current_size(x)) > thr) && (last = K′)
    end
    msg = "correlation can not decay to less than rtol=$rtol for $windowname=$maxwindow, error=$(_tail(x))"
    realaxis && (msg *= ", lastabovelag=$last")
    @warn msg
    return current_size(x)
end

"""
    compute!(x::InfiniteImagCorrelationCache; rtol::Real=1.0e-4, β::Real=200)
    compute!(x::InfiniteBCSImagCorrelationCache; rtol::Real=1.0e-4, β::Real=200)

Grow the Toeplitz vectors by repeated `compute_next!` until the amplitude of
the newest node falls below `rtol*x.δτ^2` — `rtol` bounds the continuous
hybridization function, so the truncation point is independent of the step
size — or the window `β` is exhausted.  Returns the number of nodes.  An
already grown cache that meets the criterion is not touched (call again with
a smaller `rtol` to extend it).

The window cap is `maxiter = round(Int, β/x.δτ)` (at most `maxiter + 1`
nodes); if the criterion is not met within it, all nodes are kept and a
warning is emitted (`rtol = 0` always grows to the cap).  Guards (QuAPI has
none — it returns a 1-node cache and warns): `x.δτ > 0`, `β > 0` and
`β/x.δτ ≥ 0.5` are required, otherwise an `ArgumentError` is thrown.
"""
compute!(x::InfiniteImagCorrelationCache; rtol::Real=_DEFAULT_RTOL, β::Real=200) = _grow!(x, rtol, β, :β)

"""
    compute!(x::InfiniteRealCorrelationCache; rtol::Real=1.0e-4, t::Real=200)
    compute!(x::InfiniteBCSRealCorrelationCache; rtol::Real=1.0e-4, t::Real=200)

Grow the Toeplitz vectors by repeated `compute_next!` until every lag of the
most recent half window has an amplitude below `rtol*x.δt^2` — `rtol` bounds
the continuous hybridization function, so the truncation point is independent
of the step size — at which point the cache is trimmed back to that half
window (the last lag kept is still above the threshold; the single-lag rule
would stop at near-zeros of an oscillating envelope).  Returns the number of
nodes.

The window cap is `maxiter = round(Int, t/x.δt)` (at most `maxiter + 1`
nodes); if the criterion is not met within it, all nodes are kept and a
warning is emitted (`rtol = 0` always grows to the cap).  Guards (QuAPI has
none — it returns a 1-node cache and warns): `x.δt > 0`, `t > 0` and
`t/x.δt ≥ 0.5` are required, otherwise an `ArgumentError` is thrown.
"""
compute!(x::InfiniteRealCorrelationCache; rtol::Real=_DEFAULT_RTOL, t::Real=200) = _grow!(x, rtol, t, :t)
compute!(x::InfiniteBCSImagCorrelationCache; rtol::Real=_DEFAULT_RTOL, β::Real=200) = _grow!(x, rtol, β, :β)
compute!(x::InfiniteBCSRealCorrelationCache; rtol::Real=_DEFAULT_RTOL, t::Real=200) = _grow!(x, rtol, t, :t)

"""
    compute_next!(x::InfiniteImagCorrelationCache)
    compute_next!(x::InfiniteRealCorrelationCache)
    compute_next!(x::InfiniteBCSImagCorrelationCache)
    compute_next!(x::InfiniteBCSRealCorrelationCache)

Append one node to the Toeplitz vectors.
"""
function compute_next! end
