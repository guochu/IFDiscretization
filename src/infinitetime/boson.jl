# boson —— 玻色无穷温窗（← QuAPI/src/infinitetime/{imagtime,realtime}.jl 的玻色 compute_next! 逐字，
# 落点换成 cache 的字段；实轴次对由共轭填充，同 bosonic_Δt）。两个入口 = InfiniteTEMPO 消费的接口面。

"玻色虚时：μ 经 spectrumshift 进谱；逐 lag 求积 = bosonic_Δτ 的同一批"
function compute_next!(x::InfiniteImagCorrelationCache{<:BosonicVacuum})
    f = spectrumshift(x.bath.f, x.bath.μ)
    β, δτ = x.bath.β, x.δτ
    N = current_size(x)
    if N == 0
        ηⱼₖ = quadgkwrapper(_bosonic_fⱼⱼ_i(f, β, 0, δτ))
        ηₖⱼ = quadgkwrapper(_bosonic_fₖₖ_i(f, β, 0, δτ))
    else
        ηⱼₖ = quadgkwrapper(_bosonic_fⱼₖ_i(f, β, 0, N, δτ))
        ηₖⱼ = quadgkwrapper(_bosonic_fₖⱼ_i(f, β, 0, N, δτ))
    end
    push!(x.data.ηⱼₖ, ηⱼₖ)
    push!(x.data.ηₖⱼ, ηₖⱼ)
    return x
end

"玻色实轴：主对 (a, b) 逐 lag 求积（bosonic_Δt 同一批），次对 (c, d) = (conj b, conj a)——实值谱精确"
function compute_next!(x::InfiniteRealCorrelationCache{<:AbstractBosonicNormalBath})
    f = x.bath.f
    β, μ, δt = x.bath.β, x.bath.μ, x.δt
    fⱼₖ(Δk) = _bosonic_fⱼₖ_r(f, β, μ, Δk, δt)
    fₖⱼ(Δk) = _bosonic_fₖⱼ_r(f, β, μ, Δk, δt)
    fⱼⱼ = _bosonic_fⱼⱼ_r(f, β, μ, δt)
    fₖₖ = _bosonic_fₖₖ_r(f, β, μ, δt)
    N = current_size(x)
    if N == 0
        a = quadgkwrapper(-fⱼⱼ)
        b = quadgkwrapper(-fₖₖ)
    else
        a = quadgkwrapper(-fⱼₖ(N))
        b = quadgkwrapper(-fₖⱼ(-N))
    end
    push!(x.G₊₊.ηⱼₖ, a); push!(x.G₊₊.ηₖⱼ, b)
    push!(x.G₋₋.ηⱼₖ, conj(b)); push!(x.G₋₋.ηₖⱼ, conj(a))    # 次对共轭给出，同 bosonic_Δt
    return x
end

"""
    infinite_Δτ(bath::FermionicVacuum; δτ::Real, rtol::Real=1.0e-4, β::Real=200) -> InfiniteImagCorrelationCache
    infinite_Δτ(bath::BosonicVacuum; δτ::Real, rtol::Real=1.0e-4, β::Real=200) -> InfiniteImagCorrelationCache
    infinite_Δτ(bath::BCSVacuum; δτ::Real, rtol::Real=1.0e-4, β::Real=200) -> InfiniteBCSImagCorrelationCache

Translationally invariant zero-temperature (β → ∞) imaginary-time
hybridization function of a `Vacuum` bath, discretized on a grid of step `δτ`.

The Toeplitz vectors are grown node by node until the newest element drops
below `rtol*δτ^2`; `β` only sets the maximum imaginary-time window
(`maxiter = round(Int, β/δτ)`) and a warning is emitted if the correlation
does not decay to the threshold within it.

Returns an `InfiniteImagCorrelationCache` (an `InfiniteBCSImagCorrelationCache`
for a BCS bath), whose `ηⱼₖ`/`ηₖⱼ` vectors (of equal length) can be wrapped into a
`CorrelationMatrix` once the decay criterion is met — `ImagCorrelationFunction(x)`
/ `BCSCorrelationFunction(x)` do that as a copy.

Arguments:
- `bath`:  a fermionic, bosonic or BCS zero-temperature bath (`Vacuum` /
  `BCSVacuum`; a finite-`β` bath is a `MethodError` — its imaginary-time lag
  formula does not decay beyond τ = β, so there is no infinite-window kernel
  to grow);
- `δτ`:  the imaginary-time step size;
- `rtol`:  amplitude threshold for the continuous hybridization function —
  growth stops once the newest `η` element falls below `rtol*δτ^2`
  (default 1.0e-4, i.e. the old absolute 1.0e-6 at `δτ = 0.1`); the
  truncation point is therefore independent of the step size;
- `β`:  maximum imaginary-time window for the growth (default 200).

Guards: `δτ > 0`, `β > 0` and `β/δτ ≥ 0.5`, otherwise an `ArgumentError`.
"""
function infinite_Δτ(bath::BosonicVacuum; δτ::Real, kwargs...)
    corr = InfiniteImagCorrelationCache(bath, δτ)
    compute!(corr; kwargs...)
    return corr
end

"""
    infinite_Δt(bath::AbstractFermionicNormalBath; δt::Real, rtol::Real=1.0e-4, t::Real=200) -> InfiniteRealCorrelationCache
    infinite_Δt(bath::AbstractBosonicNormalBath; δt::Real, rtol::Real=1.0e-4, t::Real=200) -> InfiniteRealCorrelationCache
    infinite_Δt(bath::AbstractBCSBath; δt::Real, rtol::Real=1.0e-4, t::Real=200) -> InfiniteBCSRealCorrelationCache

Translationally invariant real-time hybridization function on the closed
Keldysh contour, discretized on a grid of step `δt`.

The Toeplitz vectors are grown node by node until every lag of the most
recent half window drops below `rtol*δt^2`, at which point the vectors are
trimmed back to that half window (the last lag kept is still above the
threshold — the single-lag rule would stop at near-zeros of an oscillating
envelope); `t` only sets the maximum real-time window
(`maxiter = round(Int, t/δt)`) and a warning is emitted if the correlation
does not decay to the threshold within it.

Returns an `InfiniteRealCorrelationCache` (an `InfiniteBCSRealCorrelationCache`
for a BCS bath), whose `ηⱼₖ`/`ηₖⱼ` vectors can be
combined into the Keldysh branch blocks via `branch(x; b1, b2)` once the decay
criterion is met — `RealCorrelationFunction(x)` / `BCSCorrelationFunction(x)`
do that as a copy.

Arguments:
- `bath`:  a fermionic, bosonic or BCS bath (finite `β` and zero temperature
  are both legal on the real axis);
- `δt`:  the real-time step size;
- `rtol`:  amplitude threshold for the continuous hybridization function —
  growth stops once every lag of the most recent half window falls below
  `rtol*δt^2` (default 1.0e-4, i.e. the old absolute 1.0e-6 at `δt = 0.1`);
  the truncation point is therefore independent of the step size;
- `t`:  maximum real-time window for the growth (default 200).

Guards: `δt > 0`, `t > 0` and `t/δt ≥ 0.5`, otherwise an `ArgumentError`.
"""
function infinite_Δt(bath::AbstractBosonicNormalBath; δt::Real, kwargs...)
    corr = InfiniteRealCorrelationCache(bath, δt)
    compute!(corr; kwargs...)
    return corr
end
