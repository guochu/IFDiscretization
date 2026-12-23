# Static singlet BCS bath, finite imaginary and correlated thermal L contours.
# Particle-hole variables are INTERNAL. The returned four channels use physical
# particles on both bands, exactly as the existing BCS real-time consumer.
function _bcs_thermal_data(f, Δ, μ, gfsolver)
    iszero(μ) || throw(ArgumentError("BCS bath requires μ=0"))
    isfinite(Δ) || throw(ArgumentError("nonfinite pairing amplitude"))
    # Reuse normal-bath spectral validation, including the zero-bath case.
    es, _ = _thermal_spectral_data(f, μ, gfsolver)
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

# Normal local graph with TWO interface modes per gate. The columns/rows for
# interfaces are flavor-major: all ↑ gate labels, then all ↓-hole labels.
function _bcs_thermal_coherent(gates; batch::Int=64)
    batch > 0 || throw(ArgumentError("batch must be positive"))
    L = length(gates)
    L > 0 || throw(ArgumentError("empty gate sequence"))
    K = size(first(gates), 1) - 2
    K >= 0 || throw(ArgumentError("invalid BCS gate"))
    mi = Int[]; mj = Int[]; mv = ComplexF64[]
    vi = Int[]; vj = Int[]; vv = ComplexF64[]
    wi = Int[]; wj = Int[]; wv = ComplexF64[]
    H = zeros(ComplexF64, 2L, 2L)
    for i in 1:L*K
        push!(mi, i); push!(mj, i); push!(mv, 1)
    end
    for (j, u) in enumerate(gates)
        size(u) == (K+2, K+2) && all(isfinite, u) ||
            throw(ArgumentError("invalid/nonfinite BCS gate $j"))
        before = (j-1)*K
        after = mod(j, L)*K
        seam = j == L ? -1 : 1
        for a in 1:2, b in 1:2
            H[(a-1)*L+j, (b-1)*L+j] = u[a, b]
        end
        for a in 1:K
            for spin in 1:2
                idx = (spin-1)*L+j
                push!(vi, idx); push!(vj, before+a); push!(vv, u[spin, a+2])
                push!(wi, after+a); push!(wj, idx); push!(wv, seam*u[a+2, spin])
            end
            for b in 1:K
                push!(mi, after+a); push!(mj, before+b); push!(mv, -seam*u[a+2, b+2])
            end
        end
    end
    K == 0 && return H, 0.0, 1.0+0im
    M = SparseArrays.sparse(mi, mj, mv, L*K, L*K)
    V = SparseArrays.sparse(vi, vj, vv, 2L, L*K)
    W = SparseArrays.sparse(wi, wj, wv, L*K, 2L)
    f = _thermal_factors(M)
    for c0 in 1:batch:2L
        cols = c0:min(c0+batch-1, 2L)
        H[:, cols] .+= V * _thermal_sparse_solve(f, Matrix(W[:, cols]))
    end
    all(isfinite, H) || throw(ArgumentError("nonfinite BCS coherent kernel"))
    return H, f.la, f.phase
end

function _bcs_thermal_dual(H, logbath, bathphase, logZshift)
    L = size(H, 1) ÷ 2
    A = H[1:L, 1:L]; B = H[1:L, L+1:end]
    C = H[L+1:end, 1:L]; D = H[L+1:end, L+1:end]
    fac = lu(A)
    iA = fac \ Matrix{ComplexF64}(I, L, L)
    # Partial particle-hole Fourier transform, then full anti-Wick transform.
    # These are PHYSICAL particle channels; no hole dictionary escapes here.
    uu = Matrix{ComplexF64}(I, L, L) - iA
    dd = Matrix{ComplexF64}(I, L, L) - transpose(D - C * (fac \ B))
    ud = -(fac \ B)
    du = -(C * iA)
    la, phase = logabsdet(fac)
    nd = bathphase * phase * exp(logbath + la - logZshift)
    all(x -> all(isfinite, x), (uu, ud, du, dd)) && isfinite(nd) && !iszero(nd) ||
        throw(ArgumentError("BCS thermal IF overflow/underflow or failed solve"))
    return (uu, ud, du, dd), nd
end

function _bcs_thermal_kernel(f; β, Nτ, Nt, t, δτ, Δ, μ, gfsolver)
    es, ev = _bcs_thermal_data(f, Δ, μ, gfsolver)
    gates = vcat(fill(_thermal_gate(ev, δτ), Nτ),
                 Nt == 0 ? Matrix{ComplexF64}[] : fill(_thermal_gate(ev, im*t/Nt), Nt),
                 Nt == 0 ? Matrix{ComplexF64}[] : fill(_thermal_gate(ev, -im*t/Nt), Nt))
    H, lb, phase = _bcs_thermal_coherent(gates)
    # log(ZB)+β*sum(es) = sum 2log(2cosh(βEk/2)); the particle-hole
    # constant and the physical bath partition function are combined BEFORE exp.
    shift = sum(es; init=0.0) do e
        x = β*hypot(e, abs(Δ))
        x + 2log1p(exp(-x))
    end
    _bcs_thermal_dual(H, lb, phase, shift)
end

"""Strict finite-β BCS imaginary IF in physical-particle four-channel form.

Returns `(BCSCorrelationFunction, normdelta)`; full consumption gives Ztot/ZB.
The bath contains static singlet pairing Δ and coupling, no impurity Hamiltonian.
Uses a pivoted sparse local graph and batched solves. Requires μ=0, finite β>0.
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
`Nt=0,t=0` returns the imaginary-time result. No independent impurity ρ₀.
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
