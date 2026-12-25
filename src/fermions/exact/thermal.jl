# Normal-bath imaginary and mixed contours: schedules, normalization and containers.
function _thermal_kernel(gates, logZB; backend::Symbol=:global)
    H, logbath, phase = _gaussian_coherent(gates, 1, backend)
    return _normal_gaussian_dual(H, logbath, phase, logZB)
end

"""Strict imaginary-time normal-bath IF, normalized to the free bath ZB.

The local impurity Hamiltonian is excluded. Consumption with quantization=1
and the same Trotter schedule yields Ztot/ZB. Finite positive β only.
Configure `gfsolver=EDToulouseSolver(nbath)` (default backend `:global`) or
`backend=:cycle` for a faster solve — the uniform imaginary-time gates route
through a spectral seam with no low-temperature limit. Backend selection is
configured only in the solver.
"""
function exact_fermionic_Δτ(f::AbstractBoundedFunction;
                             β::Real, N::Int, δτ::Real = β / N,
                             μ::Real = 0, gfsolver::ToulouseSolver = EDToulouseSolver(64))
    N >= 1 && isfinite(β) && β > 0 && isfinite(δτ) && δτ > 0 ||
        throw(ArgumentError("finite β>0, δτ>0 and N>=1 required"))
    isapprox(N * δτ, β; rtol = 1e-12, atol = 0) ||
        throw(ArgumentError("N*δτ must equal bath β"))
    selected = _exact_backend(gfsolver, :exact_fermionic_Δτ)
    es, ev = _normal_spectral_data(f, μ, gfsolver)
    d, nd = _thermal_kernel(fill(_gaussian_gate(ev, δτ), N), _normal_logZB(es, β); backend=selected)
    return ExactImagCorrelationFunction{Fermion}(d), nd
end

"""Strict correlated-thermal L-contour IF (all nine independent branch blocks).

Chronological gates are τ ascending, + ascending, - descending, a cyclic
rotation of 0→t→0→-iβ. Nt=0,t=0 returns the imaginary-time result.
The solver's `backend=:global` (default) and `backend=:cycle` select the
elimination engine; on thermal contours `:cycle` routes through
low-temperature-stable closed forms (spectral seam / spectral–real
decomposition).
"""
function exact_fermionic_Δm(f::AbstractBoundedFunction;
                             β::Real, Nτ::Int, Nt::Int, t::Real,
                             δτ::Real = β / Nτ, μ::Real = 0,
                             gfsolver::ToulouseSolver = EDToulouseSolver(64))
    Nt == 0 && t == 0 && return exact_fermionic_Δτ(f; β, N = Nτ, δτ, μ, gfsolver)
    Nτ >= 1 && Nt >= 1 && isfinite(β) && β > 0 && isfinite(t) && t > 0 &&
        isfinite(δτ) && δτ > 0 ||
        throw(ArgumentError("finite β>0,t>0,δτ>0 and positive branch lengths required"))
    isapprox(Nτ * δτ, β; rtol = 1e-12, atol = 0) ||
        throw(ArgumentError("Nτ*δτ must equal bath β"))
    selected = _exact_backend(gfsolver, :exact_fermionic_Δm)
    es, ev = _normal_spectral_data(f, μ, gfsolver)
    gates = vcat(
        fill(_gaussian_gate(ev, δτ), Nτ),
        fill(_gaussian_gate(ev, im * t / Nt), Nt),
        fill(_gaussian_gate(ev, -im * t / Nt), Nt))
    d, nd = _thermal_kernel(gates, _normal_logZB(es, β); backend=selected)
    inds = Dict(
        :τ => collect(1:Nτ),
        :+ => collect((Nτ + 1):(Nτ + Nt)),
        :- => collect((Nτ + 2Nt):-1:(Nτ + Nt + 1)))
    blocks = Dict((a, b) => d[inds[a], inds[b]] for a in (:τ, :+, :-) for b in (:τ, :+, :-))
    return ExactMixedCorrelationFunction{Fermion}(blocks, Nτ, Nt), nd
end
