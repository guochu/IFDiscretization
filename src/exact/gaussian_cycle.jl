# Ordinary Gaussian bath elimination, shared across contours and bath flavors.
# m=1 for normal baths and m=2 for singlet BCS in internal PH variables.
# Interfaces are flavor-major, then chronological gate order.

function _gaussian_gate_blocks(gates, m, boundary)
    L = length(gates)
    L > 0 && m > 0 || throw(ArgumentError("positive gate and interface counts required"))
    K = size(first(gates), 1) - m
    K >= 0 || throw(ArgumentError("invalid Gaussian gate"))
    all(u -> size(u) == (m+K, m+K) && all(isfinite, u), gates) ||
        throw(ArgumentError("invalid/nonfinite Gaussian gate"))
    if boundary !== nothing
        size(boundary.left) == size(boundary.right) == (K, K) ||
            throw(DimensionMismatch("bath boundary"))
        all(isfinite, boundary.left) && all(isfinite, boundary.right) ||
            throw(ArgumentError("nonfinite bath boundary"))
    end
    return L, K
end

"""Eliminate a chronological Gaussian chain without inverting local bath blocks.

The seam is left*x[1] + right*x[L+1] = 0. `boundary=nothing` denotes the
antiperiodic trace (left=right=I). Real contours supply separately evaluated
hole/particle occupation matrices, including at zero temperature. Return H,
log|det M| and the determinant phase; physical normalization stays with callers.
"""
function _gaussian_cycle(gates, m; boundary=nothing)
    L, K = _gaussian_gate_blocks(gates, m, boundary)
    P = Matrix{ComplexF64}(I, K, K)
    Y = zeros(ComplexF64, K, m*L)
    for (j, u) in enumerate(gates)
        B = u[m+1:end, m+1:end]
        P = B * P
        Y = B * Y
        Y[:, j:L:m*L] .+= u[m+1:end, 1:m]
    end
    A = boundary === nothing ? Matrix{ComplexF64}(I, K, K) + P :
                              boundary.left + boundary.right * P
    all(isfinite, A) || throw(ArgumentError("nonfinite bath product; lower contour length"))
    if boundary === nothing && log(maximum(abs, P)) > 15
        # Low-temperature guard (D6 threshold 15): on thermal contours the seam
        # product spans exp(±beta*max|eps|). Unreachable from the contour
        # entries since 2026-12-25 (uniform thermal contours route to the
        # spectral seam, L contours to the spectral/real decomposition); kept
        # as a backstop for direct internal calls with non-conforming gates.
        throw(ArgumentError(
            "cycle elimination: seam product log max|P| > 15 (low temperature); " *
            "use backend=:global"))
    end
    fac = lu(A)
    X = -(fac \ (boundary === nothing ? Y : boundary.right * Y))
    H = zeros(ComplexF64, m*L, m*L)
    for (j, u) in enumerate(gates)
        rows = j:L:m*L
        if m == 1
            # Preserve the single-interface GEMV contraction used by thermal
            # cycle; at low temperature its roundoff can be amplified strongly.
            H[j, :] = vec(transpose(u[1, 2:end]) * X)
            H[j, j] += u[1, 1]
        else
            H[rows, :] = u[1:m, m+1:end] * X
            H[rows, rows] .+= u[1:m, 1:m]
        end
        X = u[m+1:end, m+1:end] * X
        X[:, rows] .+= u[m+1:end, 1:m]
    end
    all(isfinite, H) || throw(ArgumentError("nonfinite coherent Gaussian kernel"))
    la, phase = logabsdet(fac)
    return H, la, phase
end

function _gaussian_coherent(gates, m, backend; boundary=nothing, batch::Int=64)
    backend === :cycle || backend === :global ||
        throw(ArgumentError("unsupported Gaussian backend $backend"))
    if backend === :cycle && boundary === nothing && !isempty(gates)
        if (u = first(gates); all(g -> g == u, gates))
            # Uniform thermal contour: spectral seam (stable at any β).
            return _gaussian_spectral(gates, m)
        elseif _mixed_gate_pattern(gates, m)
            # L-contour [imag ×N][fwd ×Nt][bwd ×Nt]: spectral/real decomposition
            # (stable at any β).
            return _gaussian_mixed_stable(gates, m)
        end
    elseif backend === :cycle
        # Real contours and non-conforming thermal schedules: plain recurrence;
        # its trace-seam low-temperature guard is the backstop (unreachable
        # from the contour entries, which take the two routes above).
        return _gaussian_cycle(gates, m; boundary)
    end
    return _gaussian_sparse(gates, m; boundary, batch)
end

"门序列是否具有 L 形结构 [imag ×N][fwd ×Nt][bwd ×Nt]（fwd 全同、bwd 全同且
bwd 浴块 = fwd 浴块的逐元伴随）。"
function _mixed_gate_pattern(gates, m)
    L = length(gates)
    L >= 3 || return false
    u = first(gates)
    N = 1
    while N < L && gates[N+1] == u
        N += 1
    end
    N < L || return false
    (L - N) % 2 == 0 || return false
    Nt = (L - N) ÷ 2
    all(g -> g == gates[N+1], gates[N+1:N+Nt]) || return false
    all(g -> g == gates[L], gates[N+Nt+1:L]) || return false
    return gates[L][m+1:end, m+1:end] == adjoint(gates[N+1][m+1:end, m+1:end])
end
