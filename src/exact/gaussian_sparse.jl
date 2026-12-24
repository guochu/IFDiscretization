# Local bath graph shared by normal / BCS and real / imaginary / mixed contours.
# A trace identifies the endpoints (L slices). A general seam keeps both
# endpoints (L+1 slices), so a singular left boundary is valid at zero temperature.
function _gaussian_local_graph(gates, m; boundary=nothing)
    L, K = _gaussian_gate_blocks(gates, m, boundary)
    trace = boundary === nothing
    n = (trace ? L : L+1)*K
    mi = Int[]; mj = Int[]; mv = ComplexF64[]
    vi = Int[]; vj = Int[]; vv = ComplexF64[]
    wi = Int[]; wj = Int[]; wv = ComplexF64[]
    nentries = L*K*K + L*K + (trace ? 0 : 2K*K)
    sizehint!(mi, nentries); sizehint!(mj, nentries); sizehint!(mv, nentries)
    for v in (vi, vj, wi, wj)
        sizehint!(v, m*L*K)
    end
    sizehint!(vv, m*L*K); sizehint!(wv, m*L*K)
    if trace
        for i in 1:n
            push!(mi, i); push!(mj, i); push!(mv, 1)
        end
    else
        for a in 1:K, b in 1:K
            push!(mi, a); push!(mj, b); push!(mv, boundary.left[a,b])
            push!(mi, a); push!(mj, L*K+b); push!(mv, boundary.right[a,b])
        end
    end
    H = zeros(ComplexF64, m*L, m*L)
    for (j, u) in enumerate(gates)
        before = (j-1)*K
        after = (trace ? mod(j, L) : j)*K
        seam = trace && j == L ? -1 : 1
        for a in 1:m, b in 1:m
            H[(a-1)*L+j, (b-1)*L+j] = u[a,b]
        end
        for a in 1:K
            if !trace
                push!(mi, after+a); push!(mj, after+a); push!(mv, 1)
            end
            for b in 1:K
                push!(mi, after+a); push!(mj, before+b); push!(mv, -seam*u[m+a,m+b])
            end
            for flavor in 1:m
                idx = (flavor-1)*L+j
                push!(vi, idx); push!(vj, before+a); push!(vv, u[flavor,m+a])
                push!(wi, after+a); push!(wj, idx); push!(wv, seam*u[m+a,flavor])
            end
        end
    end
    return (; M=SparseArrays.sparse(mi,mj,mv,n,n),
              V=SparseArrays.sparse(vi,vj,vv,m*L,n),
              W=SparseArrays.sparse(wi,wj,wv,n,m*L), H, L, K)
end

function _gaussian_robust_lu(A)
    ctrl = SparseArrays.UMFPACK.get_umfpack_control(ComplexF64, Int64)
    ctrl[SparseArrays.LibSuiteSparse.UMFPACK_PIVOT_TOLERANCE + 1] = 1.
    ctrl[SparseArrays.UMFPACK.JL_UMFPACK_SYM_PIVOT_TOLERANCE] = 1.
    ctrl[SparseArrays.UMFPACK.JL_UMFPACK_IRSTEP] = 2.
    lu(A; control = ctrl)
end

"Snapshot UMFPACK's pivoted, scaled factors once, then solve all RHS together."
function _gaussian_factors(A)
    F = _gaussian_robust_lu(A)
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
function _gaussian_triangular_solve(f, R)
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
function _gaussian_sparse_solve(f, R)
    refinements = 2
    X = _gaussian_triangular_solve(f, R)
    for _ in 1:refinements
        residual = copy(R)
        mul!(residual, f.A, X, -1., 1.)
        correction = _gaussian_triangular_solve(f, residual)
        X .+= correction
    end
    X
end


"Batched sparse elimination; returns the same coherent H and bath scalar as cycle."
function _gaussian_sparse(gates, m; boundary=nothing, batch::Int=64)
    batch > 0 || throw(ArgumentError("batch must be positive"))
    (; M, V, W, H, L, K) = _gaussian_local_graph(gates, m; boundary)
    K == 0 && return H, 0.0, 1.0+0im
    fac = _gaussian_factors(M)
    for firstcol in 1:batch:m*L
        cols = firstcol:min(firstcol+batch-1, m*L)
        H[:, cols] .+= V * _gaussian_sparse_solve(fac, Matrix(W[:, cols]))
    end
    all(isfinite, H) || throw(ArgumentError("nonfinite coherent Gaussian kernel"))
    return H, fac.la, fac.phase
end
