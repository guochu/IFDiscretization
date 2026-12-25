# Mixed-contour (L contour) elimination for the `:cycle` backend: spectral/real
# decomposition. Gates are [imag ×N][fwd ×Nt][bwd ×Nt] with identical imag gates.
# The full-contour product is P = C·V·D^N·V' with the imag gate bath block
# B_τ = V D V' (Hermitian positive definite) and C = (E†)^Nt E^Nt (Hermitian
# positive definite). The seam is solved by Woodbury + occupied/empty mode
# splitting (Schur complement), and the imag-segment readouts use closed-form
# per-block expressions whose every term is an explicit scale × O(1) quantity —
# no large-number cancellation at any β (the plain `_gaussian_cycle` recurrence
# loses to the seam solve and to homogeneous/particular cancellation; the
# eigendecomposition residual amplified by D^N rules out identity-expanded
# forms — see plan/exact-cycle-low-temperature-plan.md §2026-12-25 设计 B 实施记录
# and debug/thermal_cycle_lowtemp/probe_mixed_stable.jl). Validation gate
# (δτ=4, β ∈ {64,256,512}, normal & BCS, 512/1024-bit references): rel(H) ≤ 6e-14,
# rel(nd) ≤ 6.1e-13 — all far inside the ≤ 1e-12 gate.
function _gaussian_mixed_stable(gates, m)
    L = length(gates)
    u = first(gates)
    K = size(u, 1) - m
    if K == 0
        H = zeros(ComplexF64, m * L, m * L)
        for j in 1:L, a in 1:m, b in 1:m
            H[(a-1)L + j, (b-1)L + j] += u[a, b]
        end
        return H, 0.0, 1.0 + 0.0im
    end
    N = 1
    while N < L && gates[N+1] == u
        N += 1
    end
    N < L || throw(ArgumentError("no real-time segment"))
    Nt = (L - N) ÷ 2
    Efwd = gates[N+1][m+1:end, m+1:end]
    Ebwd = gates[L][m+1:end, m+1:end]
    Ebwd == adjoint(Efwd) || throw(ArgumentError("bwd bath block != fwd†"))
    cols(k, a) = (a - 1) * L + k                       # cycle 布局
    # ---- 虚时门谱分解 ----
    ev = eigen(Hermitian(u[m+1:end, m+1:end]))
    all(>(0), ev.values) || throw(ArgumentError("imag gate bath block not PD (δτ too large)"))
    V = ev.vectors
    ℓv = log.(ev.values)
    μ = ev.values
    # ---- 实时段 ----
    F = Matrix(Efwd)
    for _ in 2:Nt
        F = Efwd * F
    end
    C = adjoint(F) * F
    M = adjoint(V) * C * V
    # ---- 接缝分块分解（perm 序）----
    perm = sortperm(μ; rev=true)
    no = count(>(1), μ)
    Mp = M[perm, perm]
    G_oo = no > 0 ? Diagonal([x^(-N) for x in μ[perm][1:no]]) + Mp[1:no, 1:no] :
                    Matrix{ComplexF64}(undef, 0, 0)
    G_ee = no < K ? Diagonal([x^(-N) for x in μ[perm][no+1:K]]) + Mp[no+1:K, no+1:K] :
                    Matrix{ComplexF64}(undef, 0, 0)
    luGee = no < K ? lu(G_ee) : nothing
    Soo = if no > 0 && no < K
        W = luGee \ Mp[no+1:K, 1:no]                    # ≈ D_ee^N M_eo（tiny，除法式缩放）
        G_oo - Mp[1:no, no+1:K] * W
    elseif no > 0
        G_oo
    else
        Matrix{ComplexF64}(undef, 0, 0)
    end
    luSoo = no > 0 ? lu(Soo) : nothing
    function solveA(rhs)                                 # rhs 行 perm 序
        if no == 0
            return luGee \ rhs
        elseif no == K
            return luSoo \ rhs
        end
        # 精确块解：η_o = S_oo⁻¹(rhs_o − M_oe G_ee⁻¹ rhs_e)（Schur 已吸收 G_ee⁻¹M_eo 反馈），
        # η_e = G_ee⁻¹(rhs_e − M_eo η_o)。G_ee⁻¹·x 是对角占优回代 = 除法式缩放（tiny×O(1)）
        η = similar(rhs)
        η[1:no, :] = luSoo \ (rhs[1:no, :] - Mp[1:no, no+1:K] * (luGee \ rhs[no+1:K, :]))
        η[no+1:K, :] = luGee \ (rhs[no+1:K, :] - Mp[no+1:K, 1:no] * η[1:no, :])
        η
    end
    # ---- 列数据（cycle 布局）----
    qtil = zeros(ComplexF64, K, m * L)                   # q̃ = V'q（τ 列用）
    rhs = zeros(ComplexF64, K, m * L)                    # A_s 的右端：τ 列 D^{−j}q̃（显式 tiny）、实时列 V'y
    for j in 1:L, a in 1:m
        qv = adjoint(V) * gates[j][m+1:end, 1:m][:, a]
        qtil[:, cols(j, a)] = qv
        if j <= N
            rhs[:, cols(j, a)] = qv .* (μ .^ (-j))       # D^{−j}：显式 tiny
        end
    end
    # 实时列：x = −A⁻¹y 的负号在此显式入账（τ 列的负号已折进行公式）
    for s in 1:Nt, a in 1:m
        Pm = adjoint(F)
        for _ in 1:(Nt - s)
            Pm = Pm * Efwd
        end
        rhs[:, cols(N + s, a)] = -adjoint(V) * (Pm * gates[N+s][m+1:end, 1:m][:, a])
    end
    for s in 1:Nt, a in 1:m
        Pm = Matrix{ComplexF64}(I, K, K)
        for _ in 1:(Nt - s)
            Pm = Pm * Ebwd
        end
        rhs[:, cols(N + Nt + s, a)] = -adjoint(V) * (Pm * gates[N+Nt+s][m+1:end, 1:m][:, a])
    end
    Zfull = Matrix(solveA(rhs[perm, :])[invperm(perm), :])   # [Z | ZR]（cycle 列布局）
    # ---- τ 行块（j = 1..N）----
    # k < j：合并式 state = V D^{j−1−N} Z[:,k]（q 项已解析折入；指数 ≤ −1，有界无相消）。
    # k ≥ j：state = V·(−D^{j−1−k} q̃ + D^{j−1−N} Z)[:,k]，占据/空分块逐项处理：
    #   占据：−μ_o^{j−1−k} q̃_o + μ_o^{j−1−N} Z_o（两个指数都 ≤ −1，有界）；
    #   空块：两片各自巨大、差才是真值——组合成
    #     state_e = −μ_e^{j−1}·(I + D_e^N M_ee)⁻¹·[M_ee·(D_e^{N−k} q̃_e) + M_eo·Z_o]，
    #   全部因子有界（推导见探针头注；空块截止交由 (I+D_e^NM_ee) 的良态逆承担）。
    # 实时列（k > N ≥ j）：state = V D^{j−1−N} ZR（V'x = D^{−N}ZR，两次显式缩放）。
    H = zeros(ComplexF64, m * L, m * L)
    oe = μ .> 1                                   # 占据掩码（原模式序）
    μe = μ[.!oe]
    μo = μ[oe]
    M_ee = M[.!oe, .!oe]
    M_eo = M[.!oe, oe]
    W_ee = no < K ? lu(I + Diagonal(μe .^ N) * M_ee) : nothing
    for j in 1:N
        rows = cols.(j, 1:m)
        Ub = gates[j][1:m, m+1:end]
        for k in 1:N, a in 1:m, b in 1:m
            zc = Zfull[:, cols(k, b)]
            qc = qtil[:, cols(k, b)]
            st = zeros(ComplexF64, K)
            if k < j
                st = (μ .^ (j - 1 - N)) .* zc
            else
                st[oe] .= -(μo .^ (j - 1 - k)) .* qc[oe] .+ (μo .^ (j - 1 - N)) .* zc[oe]
                if no < K
                    inner = M_ee * ((μe .^ (N - k)) .* qc[.!oe]) + M_eo * zc[oe]
                    # 正确组合：state_e = −μ_e^{j−1−N}·W_ee⁻¹(D_e^N·inner)——D_e^N 在解内
                    #（W_ee⁻¹ 不与对角缩放交换，μ_e^{j−1}·W⁻¹(inner) 是错的）；逐模式指数
                    # (j−1−N)+N = j−1 ≤ 0，有界无相消
                    st[.!oe] .= -(μe .^ (j - 1 - N)) .* (W_ee \ (μe .^ N .* inner))
                end
            end
            H[cols(j, a), cols(k, b)] = (Ub * V * st)[a]
        end
        for kk in (N+1):L, a in 1:m, b in 1:m                  # 实时列
            w = (μ .^ (j - 1 - N)) .* Zfull[:, cols(kk, b)]
            H[cols(j, a), cols(kk, b)] = (Ub * V * w)[a]
        end
        H[rows, rows] .+= gates[j][1:m, 1:m]
    end
    # ---- 实时行：从边界态扫掠（全程 O(1)）----
    # 边界态 = V·[Z | ZR]：实时列的传播 D^N 与 V'x 的 D^{−N} 恰好相消
    S = V * Zfull
    for j in (N+1):L
        rows = cols.(j, 1:m)
        H[rows, :] = gates[j][1:m, m+1:end] * S
        H[rows, rows] .+= gates[j][1:m, 1:m]
        S = gates[j][m+1:end, m+1:end] * S
        for a in 1:m
            S[:, cols(j, a)] += gates[j][m+1:end, 1:m][:, a]
        end
    end
    # ---- 归一化 ----
    la = N * sum(ℓv)
    no > 0 && (la += logabsdet(luSoo)[1])
    no < K && (la += logabsdet(luGee)[1])
    return H, la, 1.0 + 0.0im
end

