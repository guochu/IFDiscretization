# Stable ordinary Gaussian bath graph with batched interface solves.
# Avoids multiplying the bath propagators around the full contour.

"Normal, number-conserving local graph: H = D plus V times the solution of M X = W."
function _thermal_local_graph(gates)
    L = length(gates)
    L > 0 || throw(ArgumentError("empty gates"))
    K = size(first(gates), 1) - 1
    K >= 0 || throw(ArgumentError("invalid gate"))
    n = L * K
    mi = Vector{Int}(undef, n + L * K * K)
    mj = similar(mi)
    mv = Vector{ComplexF64}(undef, length(mi))
    vi = Vector{Int}(undef, L * K)
    vj = similar(vi)
    vv = Vector{ComplexF64}(undef, length(vi))
    wi = similar(vi)
    wj = similar(vi)
    wv = similar(vv)
    for k in 1:n
        mi[k] = k
        mj[k] = k
        mv[k] = 1
    end
    z = n
    q = 0
    D = Vector{ComplexF64}(undef, L)
    for (j, u) in enumerate(gates)
        size(u) == (K + 1, K + 1) && all(isfinite, u) ||
            throw(ArgumentError("invalid/nonfinite gate $j"))
        before = (j - 1) * K
        after = mod(j, L) * K
        s = j == L ? -1 : 1
        D[j] = u[1, 1]
        for a in 1:K
            q += 1
            vi[q] = j
            vj[q] = before + a
            vv[q] = u[1, a + 1]
            wi[q] = after + a
            wj[q] = j
            wv[q] = s * u[a + 1, 1]
            for b in 1:K
                z += 1
                mi[z] = after + a
                mj[z] = before + b
                mv[z] = -s * u[a + 1, b + 1]
            end
        end
    end
    (; M = SparseArrays.sparse(mi, mj, mv, n, n),
       V = SparseArrays.sparse(vi, vj, vv, L, n),
       W = SparseArrays.sparse(wi, wj, wv, n, L), D, L, K)
end

function _thermal_robust_lu(A)
    ctrl = SparseArrays.UMFPACK.get_umfpack_control(ComplexF64, Int64)
    ctrl[SparseArrays.LibSuiteSparse.UMFPACK_PIVOT_TOLERANCE + 1] = 1.
    ctrl[SparseArrays.UMFPACK.JL_UMFPACK_SYM_PIVOT_TOLERANCE] = 1.
    ctrl[SparseArrays.UMFPACK.JL_UMFPACK_IRSTEP] = 2.
    lu(A; control = ctrl)
end

"Snapshot UMFPACK's pivoted, scaled factors once, then solve all RHS together."
function _thermal_factors(A)
    F = _thermal_robust_lu(A)
    la, phase = logabsdet(F)
    L = F.L
    U = F.U
    for j in axes(A, 1)
        L.rowval[L.colptr[j]] == j && L.nzval[L.colptr[j]] == 1 ||
            error("unexpected nonunit L")
        U.rowval[U.colptr[j + 1] - 1] == j || error("unexpected U diagonal storage")
    end
    (; A, L, U, p = F.p, q = F.q, scale = F.Rs, la, phase)
end

"Sparse triangular substitution with RHS index contiguous in memory."
function _thermal_triangular_solve(f, R)
    n = size(R, 1)
    nc = size(R, 2)
    X = Matrix{ComplexF64}(undef, nc, n)
    @inbounds for j in 1:n, k in 1:nc
        X[k, j] = f.scale[f.p[j]] * R[f.p[j], k]
    end
    L = f.L
    @inbounds for j in 1:n
        # UMFPACK returns unit lower triangular L, diagonal stored explicitly.
        for pos in SparseArrays.nzrange(L, j)
            r = L.rowval[pos]
            r == j && continue
            v = L.nzval[pos]
            @simd for k in 1:nc
                X[k, r] -= v * X[k, j]
            end
        end
    end
    U = f.U
    @inbounds for j in n:-1:1
        diag = U.nzval[U.colptr[j + 1] - 1]
        @simd for k in 1:nc
            X[k, j] /= diag
        end
        for pos in U.colptr[j]:(U.colptr[j + 1] - 2)
            r = U.rowval[pos]
            v = U.nzval[pos]
            @simd for k in 1:nc
                X[k, r] -= v * X[k, j]
            end
        end
    end
    Y = Matrix{ComplexF64}(undef, n, nc)
    @inbounds for j in 1:n, k in 1:nc
        Y[f.q[j], k] = X[k, j]
    end
    Y
end

"Two fixed residual-correction passes using the original unscaled local graph."
function _thermal_sparse_solve(f, R)
    refinements = 2
    X = _thermal_triangular_solve(f, R)
    for _ in 1:refinements
        residual = copy(R)
        mul!(residual, f.A, X, -1., 1.)
        correction = _thermal_triangular_solve(f, residual)
        X .+= correction
    end
    X
end

function _thermal_sparse(gates, logZB; batch::Int = 64)
    batch > 0 || throw(ArgumentError("batch must be positive"))
    g = _thermal_local_graph(gates)
    (; M, V, W, D, L, K) = g
    K == 0 && return _thermal_dual(diagm(D), 0., 1., logZB)
    f = _thermal_factors(M)
    H = diagm(D)
    for c0 in 1:batch:L
        cols = c0:min(c0 + batch - 1, L)
        X = _thermal_sparse_solve(f, Matrix(W[:, cols]))
        H[:, cols] .+= V * X
    end
    _thermal_dual(H, f.la, f.phase, logZB)
end
