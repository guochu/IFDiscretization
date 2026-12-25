# BCS imaginary and mixed contours: schedules, normalization and containers.
function _bcs_thermal_kernel(f; β, Nτ, Nt, t, δτ, Δ, μ, gfsolver)
    backend = _exact_backend(gfsolver, Nt == 0 ? :exact_bcs_Δτ : :exact_bcs_Δm)
    es, ev = _bcs_spectral_data(f, Δ, μ, gfsolver)
    gates = vcat(fill(_gaussian_gate(ev, δτ), Nτ),
                 Nt == 0 ? Matrix{ComplexF64}[] : fill(_gaussian_gate(ev, im*t/Nt), Nt),
                 Nt == 0 ? Matrix{ComplexF64}[] : fill(_gaussian_gate(ev, -im*t/Nt), Nt))
    H, lb, phase = _gaussian_coherent(gates, 2, backend)
    # log(ZB)+β*sum(es) = sum 2log(2cosh(βEk/2)); the particle-hole
    # constant and the physical bath partition function are combined BEFORE exp.
    shift = sum(es; init=0.0) do e
        x = β*hypot(e, abs(Δ))
        x + 2log1p(exp(-x))
    end
    _bcs_gaussian_dual(H, lb, phase, shift)
end

"""Strict finite-β BCS imaginary IF in physical-particle four-channel form.

Returns `(BCSCorrelationFunction, normdelta)`; full consumption gives Ztot/ZB.
The bath contains static singlet pairing Δ and coupling, no impurity Hamiltonian.
Configure `gfsolver=EDToulouseSolver(nbath)` (default backend `:global`)
or `backend=:cycle` for a faster solve — the uniform imaginary-time gates
route through a spectral seam with no low-temperature limit.
Requires μ=0, finite β>0.
"""
function exact_bcs_Δτ(f::AbstractBoundedFunction; β::Real, N::Int,
        δτ::Real=β/N, Δ::Number=0, μ::Real=0,
        gfsolver::ToulouseSolver=EDToulouseSolver(64))
    N >= 1 && isfinite(β) && β > 0 && isfinite(δτ) && δτ > 0 ||
        throw(ArgumentError("finite β>0, δτ>0 and N>=1 required"))
    isapprox(N*δτ, β; rtol=1e-12, atol=0) || throw(ArgumentError("N*δτ must equal β"))
    channels, nd = _bcs_thermal_kernel(f; β, Nτ=N, Nt=0, t=0.0, δτ, Δ, μ, gfsolver)
    uu, ud, du, dd = map(x -> ExactImagCorrelationFunction{Fermion}(x), channels)
    return BCSCorrelationFunction(; uu, ud, du, dd), nd
end

"""Strict correlated-thermal BCS L-contour IF, all nine blocks per channel.

The four channels have the same physical-particle meaning as `exact_bcs_Δt`.
`Nt=0,t=0` returns the imaginary-time result with the same solver backend.
Supports `:global` (default) and `:cycle` — on thermal contours `:cycle`
routes through low-temperature-stable closed forms. No independent impurity ρ₀.
"""
function exact_bcs_Δm(f::AbstractBoundedFunction; β::Real, Nτ::Int, Nt::Int, t::Real,
        δτ::Real=β/Nτ, Δ::Number=0, μ::Real=0,
        gfsolver::ToulouseSolver=EDToulouseSolver(64))
    Nt == 0 && t == 0 && return exact_bcs_Δτ(f; β, N=Nτ, δτ, Δ, μ, gfsolver)
    Nτ >= 1 && Nt >= 1 && isfinite(β) && β > 0 && isfinite(t) && t > 0 &&
        isfinite(δτ) && δτ > 0 || throw(ArgumentError("finite positive β,t,δτ and branch lengths required"))
    isapprox(Nτ*δτ, β; rtol=1e-12, atol=0) || throw(ArgumentError("Nτ*δτ must equal β"))
    channels, nd = _bcs_thermal_kernel(f; β, Nτ, Nt, t, δτ, Δ, μ, gfsolver)
    inds = Dict(:τ => collect(1:Nτ), :+ => collect(Nτ+1:Nτ+Nt),
                :- => collect(Nτ+2Nt:-1:Nτ+Nt+1))
    function container(x)
        blocks = Dict((a,b) => x[inds[a], inds[b]] for a in (:τ,:+,:-) for b in (:τ,:+,:-))
        ExactMixedCorrelationFunction{Fermion}(blocks, Nτ, Nt)
    end
    uu, ud, du, dd = map(container, channels)
    return BCSCorrelationFunction(; uu, ud, du, dd), nd
end
