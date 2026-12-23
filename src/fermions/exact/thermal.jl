# Finite-temperature normal-fermion strict kernels. All fields are in the
# consumer anti-Wick dictionary; the Garnet coherent kernel is an intermediate.
"""Cyclic normal Gaussian elimination. Return coherent H and log bath determinant.

The input of gate j obeys x[j+1]=B[j]*x[j]+w[j]*a[j], with the single
antiperiodic bath seam x[1]=-seam*x[L+1]. No individual B[j] is inverted.
"""
function _thermal_raw_cycle(gates; seam = nothing)
    L = length(gates)
    L > 0 || throw(ArgumentError("empty gate sequence"))
    K = size(first(gates), 1) - 1
    R = seam === nothing ? Matrix{ComplexF64}(I, K, K) : Matrix{ComplexF64}(seam)
    P = Matrix{ComplexF64}(I, K, K)
    Y = zeros(ComplexF64, K, L)
    for (j, u) in enumerate(gates)
        all(isfinite, u) || throw(ArgumentError("nonfinite gate $j"))
        B = u[2:end, 2:end]
        P = B * P
        Y = B * Y
        Y[:, j] .+= u[2:end, 1]
    end
    A = Matrix{ComplexF64}(I, K, K) + R * P
    all(isfinite, A) || throw(ArgumentError("nonfinite bath product; lower β or contour length"))
    fac = lu(A)
    X = -(fac \ (R * Y))
    H = zeros(ComplexF64, L, L)
    for (j, u) in enumerate(gates)
        H[j, :] = vec(transpose(u[1, 2:end]) * X)
        H[j, j] += u[1, 1]
        X = u[2:end, 2:end] * X
        X[:, j] .+= u[2:end, 1]
    end
    all(isfinite, H) || throw(ArgumentError("nonfinite coherent IF"))
    la, sgn = logabsdet(fac)
    return H, la, sgn
end

# The normal Gaussian Fourier transform is C det(H) exp(-bar(a) H^-1 a).
# Removing the absorbed resolution unit adds I. Fields use chronological
# gate labels; branch blocks below undo the descending backward gate order.
function _thermal_dual(H, logbath::Real, bathphase::Number, logZB::Real)
    f = lu(H)
    la, phase = logabsdet(f)
    delta = Matrix{ComplexF64}(I, size(H)...) - (f \ Matrix{ComplexF64}(I, size(H)...))
    lognorm = logbath + la - logZB
    nd = bathphase * phase * exp(lognorm)
    all(isfinite, delta) && isfinite(nd) && !iszero(nd) ||
        throw(ArgumentError("strict IF overflow/underflow or failed solve (log normalization=$lognorm)"))
    return delta, nd
end

include("thermal_sparse.jl")

function _thermal_kernel(gates, logZB; backend::Symbol = :sparse)
    if backend === :sparse
        return _thermal_sparse(gates, logZB)
    elseif backend === :cycle
        H, logbath, phase = _thermal_raw_cycle(gates)
        return _thermal_dual(H, logbath, phase, logZB)
    end
    throw(ArgumentError("unknown thermal backend $(repr(backend)); use :sparse or :cycle"))
end

function _thermal_spectral_data(f, μ, gfsolver)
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

_thermal_gate(ev, λ) = ev.vectors * Diagonal(exp.(-λ .* ev.values)) * ev.vectors'
_thermal_logZB(es, β) = sum(e -> max(0., -β * e) + log1p(exp(-abs(β * e))), es; init = 0.)

"""Strict imaginary-time normal-bath IF, normalized to the free bath ZB.

The local impurity Hamiltonian is excluded. Consumption with quantization=1
and the same Trotter schedule yields Ztot/ZB. Finite positive β only.
`backend=:sparse` (default) uses a local sparse bath graph, pivoted LU and
batched interface solves. `backend=:cycle` uses cyclic recurrence, which is
faster but can lose accuracy at low temperature. No automatic switching.
"""
function exact_fermionic_Δτ(f::AbstractBoundedFunction;
                             β::Real, N::Int, δτ::Real = β / N,
                             μ::Real = 0, gfsolver::ToulouseSolver = EDToulouseSolver(64),
                             backend::Symbol = :sparse)
    N >= 1 && isfinite(β) && β > 0 && isfinite(δτ) && δτ > 0 ||
        throw(ArgumentError("finite β>0, δτ>0 and N>=1 required"))
    isapprox(N * δτ, β; rtol = 1e-12, atol = 0) ||
        throw(ArgumentError("N*δτ must equal bath β"))
    es, ev = _thermal_spectral_data(f, μ, gfsolver)
    d, nd = _thermal_kernel(fill(_thermal_gate(ev, δτ), N), _thermal_logZB(es, β); backend)
    return ExactImagCorrelationFunction{Fermion}(d), nd
end

"""Strict correlated-thermal L-contour IF (all nine independent branch blocks).

Chronological gates are τ ascending, + ascending, - descending, a cyclic
rotation of 0→t→0→-iβ. Nt=0,t=0 returns the imaginary-time result.
`backend=:sparse` (default) and `backend=:cycle` select the same algorithms as
`exact_fermionic_Δτ`, including when the contour reduces to imaginary time.
"""
function exact_fermionic_Δm(f::AbstractBoundedFunction;
                             β::Real, Nτ::Int, Nt::Int, t::Real,
                             δτ::Real = β / Nτ, μ::Real = 0,
                             gfsolver::ToulouseSolver = EDToulouseSolver(64),
                             backend::Symbol = :sparse)
    Nt == 0 && t == 0 && return exact_fermionic_Δτ(f; β, N = Nτ, δτ, μ, gfsolver, backend)
    Nτ >= 1 && Nt >= 1 && isfinite(β) && β > 0 && isfinite(t) && t > 0 &&
        isfinite(δτ) && δτ > 0 ||
        throw(ArgumentError("finite β>0,t>0,δτ>0 and positive branch lengths required"))
    isapprox(Nτ * δτ, β; rtol = 1e-12, atol = 0) ||
        throw(ArgumentError("Nτ*δτ must equal bath β"))
    es, ev = _thermal_spectral_data(f, μ, gfsolver)
    gates = vcat(
        fill(_thermal_gate(ev, δτ), Nτ),
        fill(_thermal_gate(ev, im * t / Nt), Nt),
        fill(_thermal_gate(ev, -im * t / Nt), Nt))
    d, nd = _thermal_kernel(gates, _thermal_logZB(es, β); backend)
    inds = Dict(
        :τ => collect(1:Nτ),
        :+ => collect((Nτ + 1):(Nτ + Nt)),
        :- => collect((Nτ + 2Nt):-1:(Nτ + Nt + 1)))
    blocks = Dict((a, b) => d[inds[a], inds[b]] for a in (:τ, :+, :-) for b in (:τ, :+, :-))
    return ExactMixedCorrelationFunction{Fermion}(blocks, Nτ, Nt), nd
end
