# Spectral-seam elimination for uniform imaginary-time contours. This serves
# the `:cycle` branch of `_gaussian_coherent` when `boundary === nothing`
# (thermal trace seam) and all gates are identical. The bath block of an
# imaginary-time gate is Hermitian positive definite; in its eigenbasis the
# modes decouple around the circle and the seam response has a scalar closed
# form whose exponents are all <= 0 — no overflow and no large-number
# cancellation at any β (the plain `_gaussian_cycle` recurrence loses both at
# low temperature; see plan/exact-cycle-low-temperature-plan.md and the probe
# debug/thermal_cycle_lowtemp/).
function _gaussian_spectral(gates, m)
    L = length(gates)
    u = first(gates)
    K = size(u, 1) - m
    if K == 0
        # Zero-coupling bath: no seam, contact terms only.
        H = zeros(ComplexF64, m * L, m * L)
        for j in 1:L, a in 1:m, b in 1:m
            H[(a-1)*L + j, (b-1)*L + j] += u[a, b]
        end
        return H, 0.0, 1.0 + 0.0im
    end
    e = eigen(Hermitian(u[m+1:end, m+1:end]))
    all(>(0), e.values) || throw(ArgumentError(
        "imaginary-time gate bath block is not positive definite in Float64 " *
        "(δτ·max|ε| too large); lower δτ"))
    V = e.vectors
    ℓv = log.(e.values)
    C = zeros(ComplexF64, K, m, m)
    for a in 1:m, b in 1:m
        # v_a·(V y) = (v_aᵀ V)·y: row vectors project with transpose, NOT the
        # adjoint (complex-coupled and BCS gates are complex).
        C[:, a, b] = (transpose(V) * Vector(u[a, m+1:end])) .* (V' * u[m+1:end, b])
    end
    # Per-mode seam responses as single exponentials with exponent <= 0:
    #   g(j>k) =   μ^d /(1+μ^L),  d = (j−k−1) mod L
    #   g(j≤k) = − μ^(L−d')/(1+μ^L),  d' = k−j+1
    lse = _log1pexp.(L .* ℓv)
    gp = exp.(collect(0.0:L-1) .* permutedims(ℓv) .- permutedims(lse))    # rows d = 0..L−1
    gn = exp.((L .- collect(1:L)) .* permutedims(ℓv) .- permutedims(lse)) # rows d' = 1..L
    H = zeros(ComplexF64, m * L, m * L)
    for a in 1:m, b in 1:m, λ in 1:K
        c = C[λ, a, b]
        iszero(c) && continue
        # No dot(): it conjugates its first argument; the m=2 off-flavor
        # coefficients are complex (m=1 happens to be real |vᵀV|²).
        @inbounds for k in 1:L, j in 1:L
            H[(a-1)*L + j, (b-1)*L + k] +=
                j > k ? c * gp[j-k, λ] : -c * gn[k-j+1, λ]
        end
    end
    for k in 1:L, a in 1:m, b in 1:m
        H[(a-1)*L + k, (b-1)*L + k] += u[a, b]
    end
    # P = B^L is Hermitian positive definite in this basis: det(I+P) > 0 real.
    return H, sum(lse), 1.0 + 0.0im
end

_log1pexp(x::Real) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
