# bcs —— BCS 无穷温窗（QuAPI 的 bcs/infinitetime/ 是两个空文件，这里不是移植）：
# 四个 Bogoliubov 折叠谱 (u², uv, vu, v²)·A 各存一个标准分块容器、同步逐 lag 原地增长，
# 逐 lag 求积 = bcs_Δτ / bcs_Δt 里四个 fermionic_Δτ/Δt 调用的同一批（带色散 ε → sqrt(ε² + |Δ|²)）；
# 转换成标准 BCS 容器走 _bcs_corr 原样。虚轴入口按 QuAPI 口径只收零温浴（bcsvacuum）。

"虚时元素类型 = 折叠谱求积值的类型（实 Δ → Float64、复 Δ → ComplexF64）；构造时四个谱各探测一次求积"
function InfiniteBCSImagCorrelationCache(bath::AbstractBCSBath, δτ::Real)
    fs = get_all_fs(bath.spectrum, bath.Δ)
    T = promote_type((typeof(quadgkwrapper(fl)) for fl in fs)...)
    empty() = ImagCorrelationFunction{Fermion}(CorrelationMatrix{T}(T[], T[]))
    return InfiniteBCSImagCorrelationCache((empty(), empty(), empty(), empty()), bath, convert(Float64, δτ))
end
function InfiniteBCSRealCorrelationCache(bath::AbstractBCSBath, δt::Real)
    empty() = RealCorrelationFunction{Fermion}(CorrelationMatrix(ComplexF64[], ComplexF64[]),
                                               CorrelationMatrix(ComplexF64[], ComplexF64[]))
    return InfiniteBCSRealCorrelationCache((empty(), empty(), empty(), empty()), bath, convert(Float64, δt))
end

"四折叠谱谱移 μ 后各自追加一个虚时 lag（k = 1..4 依次 u²、uv、vu、v²）"
function compute_next!(x::InfiniteBCSImagCorrelationCache)
    bath = x.bath
    disperse = ϵ -> _dispersion(ϵ, bath.Δ)
    N = current_size(x)
    for (k, fl) in enumerate(get_all_fs(bath.spectrum, bath.Δ))
        f = spectrumshift(fl, bath.μ)
        ηⱼₖ, ηₖⱼ = _fermionic_imag_lag(f, disperse, bath.β, x.δτ, N)
        push!(x.data[k].data.ηⱼₖ, ηⱼₖ)
        push!(x.data[k].data.ηₖⱼ, ηₖⱼ)
    end
    return x
end

"四折叠谱各自追加一个实轴 lag，落交叉对（同 fermionic_Δt 的存储）"
function compute_next!(x::InfiniteBCSRealCorrelationCache)
    bath = x.bath
    disperse = ϵ -> _dispersion(ϵ, bath.Δ)
    N = current_size(x)
    for (k, fl) in enumerate(get_all_fs(bath.spectrum, bath.Δ))
        a, b, c, d = _fermionic_real_lag(fl, disperse, bath.β, bath.μ, x.δt, N)
        push!(x.data[k].G₊₋.ηⱼₖ, -c); push!(x.data[k].G₊₋.ηₖⱼ, -b)     # 交叉对存储，同 fermionic_Δt
        push!(x.data[k].G₋₊.ηⱼₖ, -a); push!(x.data[k].G₋₊.ηₖⱼ, -d)
    end
    return x
end

"""
    infinite_Δτ(bath::BCSVacuum; δτ::Real, rtol::Real=1.0e-4, β::Real=200) -> InfiniteBCSImagCorrelationCache

Translationally invariant zero-temperature (β → ∞) imaginary-time
hybridization function of a BCS (superconducting) `Vacuum` bath, discretized
on a grid of step `δτ` — the BCS method of `infinite_Δτ` (not a QuAPI port:
QuAPI's BCS infinitetime files are empty).  The four Bogoliubov-folded
spectra `(u², uv, vu, v²)·A` are grown node by node with the fermionic
imaginary-time lag quadratures (the terms of `fermionic_Δτ`, dispersion
`ε -> sqrt(ε² + |Δ|²)`); growth, window cap `β`, warning and guards are the
same as for `infinite_Δτ`, the decay criterion being the maximum over the
newest elements of all eight Toeplitz vectors.

Returns an `InfiniteBCSImagCorrelationCache`; `BCSCorrelationFunction(x)`
combines the four blocks by the same rule as `bcs_Δτ` (as a copy).  The
element type follows the pairing gap: `Float64` for a real `Δ`,
`ComplexF64` for a complex `Δ`.

Arguments:
- `bath`:  a BCS zero-temperature bath (`BCSVacuum`, constructed by `bcsvacuum`;
  a finite-`β` `BCSBath` is a `MethodError`);
- `δτ`:  the imaginary-time step size;
- `rtol`:  amplitude threshold for the continuous hybridization function —
  growth stops once the newest element falls below `rtol*δτ^2`
  (default 1.0e-4, i.e. the old absolute 1.0e-6 at `δτ = 0.1`); the
  truncation point is therefore independent of the step size;
- `β`:  maximum imaginary-time window for the growth (default 200).
"""
function infinite_Δτ(bath::BCSVacuum; δτ::Real, kwargs...)
    corr = InfiniteBCSImagCorrelationCache(bath, δτ)
    compute!(corr; kwargs...)
    return corr
end

"""
    infinite_Δt(bath::AbstractBCSBath; δt::Real, rtol::Real=1.0e-4, t::Real=200) -> InfiniteBCSRealCorrelationCache

Translationally invariant real-time (closed Keldysh contour) hybridization
function of a BCS (superconducting) bath, discretized on a grid of step `δt`
— the BCS method of `infinite_Δt` (not a QuAPI port).  The four
Bogoliubov-folded spectra `(u², uv, vu, v²)·A` are grown node by node with
the fermionic real-time lag quadratures (the terms of `fermionic_Δt`,
dispersion `ε -> sqrt(ε² + |Δ|²)`); growth, window cap `t`, warning and
guards are the same as for `infinite_Δt`, the decay criterion being the
maximum over the newest elements of all sixteen Toeplitz vectors.  Finite-`β`
and zero-temperature baths are both legal (same as the real axis of
`infinite_Δt`).

Returns an `InfiniteBCSRealCorrelationCache`; `BCSCorrelationFunction(x)`
combines the four blocks by the same rule as `bcs_Δt` (as a copy).

Arguments:
- `bath`:  a BCS bath (`BCSBath` / `BCSVacuum`);
- `δt`:  the real-time step size;
- `rtol`:  amplitude threshold for the continuous hybridization function —
  growth stops once every lag of the most recent half window falls below
  `rtol*δt^2`, then the vectors are trimmed back to that half window
  (default 1.0e-4, i.e. the old absolute 1.0e-6 at `δt = 0.1`); the
  truncation point is therefore independent of the step size;
- `t`:  maximum real-time window for the growth (default 200).
"""
function infinite_Δt(bath::AbstractBCSBath; δt::Real, kwargs...)
    corr = InfiniteBCSRealCorrelationCache(bath, δt)
    compute!(corr; kwargs...)
    return corr
end
