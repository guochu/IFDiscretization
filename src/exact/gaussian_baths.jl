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
