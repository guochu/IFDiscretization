# =============================================================================
# exactif_util.jl —— 实轴严格核共用工具与 FormB（形态 B）消元原语（内部符号）
#
# 费米（fermions/exact/real.jl）与 BCS（bcs/exact/realtime.jl）两处的共享底层：
# 反对称占位 / Q kernel 缝合 / 数值 Pfaffian / 谱离散，以及 Gaussian cell 重叠闭式
# （`_formb_gauss_cell`）与块三对角 + 角块 Schur 求解（批式核心
# `_formb_chain_schur_batched` + 稠密包装 `_formb_chain_schur`；2026-11-26 落地、
# 2026-12-02 批式化）。原语维度无关。契约与金标准：
#   - 费米实时：test/exact/fermionic_realtime.jl
#   - BCS 实时：test/exact/bcs_realtime.jl
# =============================================================================

# Shared validation for normal / BCS Gaussian real-contour adapters.
function _realtime_validate(β, N, t)
    N >= 1 || throw(ArgumentError("N must be positive"))
    β >= 0 || throw(ArgumentError("β must be nonnegative or Inf"))
    isfinite(t) || throw(ArgumentError("real contour length must be finite"))
end

# ---------------- Keldysh 内嵌约定（2026-12-04 statistics-parameter plan §3.4） ----------------

"跨支 Keldysh 相对号：`_keldysh(b1, b2) = b1 === b2 ? 1 : -1`。

严格实时核容器 `ExactRealCorrelationFunction` 的块存 **Keldysh 内嵌形**——消元
直接给出的均匀形系数（闭合边 −1、跨支块不带号）在后向支场改号 η⁻ → −η⁻、ā⁻ → −ā⁻
下等价于：闭合边系数 +1、核里恰含一条后向腿的项（= 跨支块）变号、同支块不变。
这与冻结核容器 `RealCorrelationFunction` 的跨支约定一致 ⟹ 下游（GTEMPO 消费层、
世界线证书、GaussianStates 扩展）对两种实时容器统一零符号直读。费米与 BCS 严格
核（bcs/exact/realtime.jl 的 pt）与测试侧独立参照共用本函数，勿在消费侧再补翻。"
_keldysh(b1::Symbol, b2::Symbol) = b1 === b2 ? 1 : -1

# ---------------- FormB（形态 B）消元原语（无 kick 严格核；← GTEMPO
# extensions/exactif compact_delta 的 GM 换代移植，2026-11-22 契约换代） ----------------

"反对称占位（1-based）：上三角 += v、下三角 −= v（i≠j）。"
_formb_put!(A::Matrix{ComplexF64}, i::Int, j::Int, value) = begin
    i == j && return A
    if i < j
        A[i, j] += value
        A[j, i] -= value
    else
        A[j, i] -= value
        A[i, j] += value
    end
    A
end

"接口槽（c = 1..N × 支 × (bar, eta)，G 矩阵 1-based 局部索引）。"
_formb_ifslot(c::Int, br::Symbol, stat::Symbol) =
    4 * (c - 1) + (br === :+ ? 1 : 3) + (stat === :bar ? 0 : 1)

_formb_partner(c::Int, br::Symbol, stat::Symbol) =
    _formb_ifslot(c, br, stat === :bar ? :eta : :bar)

"""Q kernel 缝合：把 (bar_imp, eta_imp) IF 对与 bath 输出 bars/输入 etas 经 U
缝合（反对称占位）；trace_bra 翻转输出行（⟨−ψ̄| 迹端约定）。U 行/列序 =
[杂质槽; 浴槽]（杂质 = 首行首列）。"""
function _formb_qadd!(A::Matrix{ComplexF64}, bar_imp::Int, eta_imp::Int,
                      bath_bars::Vector{Int}, bath_etas::Vector{Int}, U::AbstractMatrix;
                      trace_bra::Bool=false)
    m = length(bath_bars)
    size(U) == (m + 1, m + 1) || throw(DimensionMismatch("Q 传播子维度不匹配"))
    _formb_put!(A, bar_imp, eta_imp, U[1, 1])
    for j in eachindex(bath_etas)
        _formb_put!(A, bar_imp, bath_etas[j], U[1, j + 1])
    end
    for i in eachindex(bath_bars)
        value = U[i + 1, 1]
        trace_bra && (value = -value)
        _formb_put!(A, bath_bars[i], eta_imp, value)
        for j in eachindex(bath_etas)
            bath_value = U[i + 1, j + 1]
            trace_bra && (bath_value = -bath_value)
            _formb_put!(A, bath_bars[i], bath_etas[j], bath_value)
        end
    end
    return A
end

"""数值 Pfaffian（Parlett–Reid，O(n³)）——返回 (−1)^{n/2}·Pf（= 主元连乘 A[k+1,k]；
normdelta 与 fixture 锚的既定符号约定，勿改）。

主元 |A[k+1,k]| < 1e-14 时在同列向下找主元并**同时**交换行列；行/列对换 = 奇置换，
Pf(PᵀAP) = −Pf(A)，故每次交换结果变号。2026-11-25 修复：旧版列交换右端索引顺序写反
（`A[:, [kp, r]] = A[:, [kp, r]]` 为空操作）且不记录交换符号——一旦触发主元交换，矩阵
失去反对称性，返回值无意义（非仅差符号）。金标准 test/exact/bcs_realtime.jl「Pfaffian
主元交换回归」。"""
function _formb_pfaffian(A0::Matrix{ComplexF64})
    n = size(A0, 1)
    (n % 2 == 0) || return zero(ComplexF64)
    A = copy(A0)
    pf = one(ComplexF64)
    for k in 1:2:n
        kp = k + 1
        kp > n && break
        if abs(A[kp, k]) < 1e-14
            r = 0
            for i in (kp + 1):n
                abs(A[i, k]) > 1e-14 && (r = i; break)
            end
            r == 0 && return zero(ComplexF64)
            A[[kp, r], :] = A[[r, kp], :]
            A[:, [kp, r]] = A[:, [r, kp]]
            pf = -pf
        end
        piv = A[kp, k]
        for i in (kp + 1):n
            c = A[i, k] / piv
            c == 0 && continue
            for j in (kp + 1):n
                A[i, j] -= c * A[kp, j]
                A[j, i] -= c * A[j, kp]
            end
        end
        pf *= piv
    end
    return pf
end

# --------------------- Gaussian cell 重叠闭式（BCS 粒子字典链的 cell；2026-11-26） ---------------------

"""二次哈密顿量 H = Σh_{ab}c†_ac_b + ½ΣD_{ab}c†_ac†_b + ½ΣD̄_{ab}c_bc_a（h 厄米、D 反对称）
的实时相干态重叠 ⟨−γ̄'|e^{−iδtH}|γ⟩ = c₀·exp(Q)，其中（相干态约定 = FormB 测度/迹约定：
|γ⟩ = Π(1 − c†γ)|0⟩，⟨−γ̄'| = ⟨0|Π(1 − γ̄'c)）

    Q = Σ_{ab}u_{ab}γ̄'_aγ_b + Σ_{a<b}v_{ab}γ̄'_aγ̄'_b + Σ_{a<b}w_{ab}γ_aγ_b

闭式（𝔘 = exp(+iδt·[[h, D],[−D̄, −hᵀ]]) = (UcU†, Uc†U†) 的 Bogoliubov 矩阵，(c; c†) 序）：

    u = conj(𝔘₂₂⁻¹)，v = (𝔘₂₂⁻¹𝔘₂₁)†，w = (𝔘₁₂𝔘₂₂⁻¹)†，|c₀|² = det(I + vv†)^{−1/2}

返回 `(u, v, w, c0sq)`；u/v/w 即指数的二次型系数（数守恒极限 u = e^{−iδt·h}、v = w = 0、
c₀ = 1）。⚠️ 复矩阵一律显式 `transpose`/`adjoint`（`'` 是伴随）。对 Fock 精确提取逐位
（金标准 test/exact/bcs_realtime.jl「闭式 cell」）。"""
function _formb_gauss_cell(h::Matrix{ComplexF64}, D::Matrix{ComplexF64}, δt::Real)
    M = size(h, 1)
    𝔘 = exp(1im * Float64(δt) .* [h D; -conj(D) -transpose(h)])
    U12 = 𝔘[1:M, M+1:end]
    U21 = 𝔘[M+1:end, 1:M]
    U22 = 𝔘[M+1:end, M+1:end]
    iU22 = inv(U22)
    u = conj(iU22)
    va = adjoint(iU22 * U21)
    wa = adjoint(U12 * iU22)
    v = (va .- transpose(va)) ./ 2
    w = (wa .- transpose(wa)) ./ 2
    c0sq = 1 / sqrt(real(det(I + v * adjoint(v))))
    return u, v, w, c0sq
end

# --------------------- 块三对角 + 角块 Schur 求解（BCS 粒子字典链的浴块；2026-11-26；
#                        2026-12-02 批式化：列批 solve → 逐批 Woodbury → 立即收缩） ---------------------

"""块三对角 + 角块 Schur 求解的批式核心（费米实时核与 BCS 核共用引擎）：

    B = T + Σ_{a,b}R[a,b]·(e_{rws[a]}e_{cls[b]}ᵀ − e_{cls[b]}e_{rws[a]}ᵀ)
    T = 块三对角：对角块 D[q]、下块 L[q] = T[q, q−1]（q = 2..Q），上块 = −L[q]ᵀ

`ℓ[q]`（nb×nb）= 下块的 (out, in) 象限（其余象限恒零——相邻位置只经 cell 的 (out,in)
条目耦合，`nb` = 块内 out/in 腿数）。接口 RHS 共 `m` 列，分批 solve → 逐批 Woodbury
→ 交 `consume!(acc, Xb, cols)` 立即收缩（`rhs!(yq, q, cols)` 填位置 q 块的 RHS 列，
nb4 × |cols|；`Xb` = 该批 B⁻¹·rhs 列，已含 Woodbury 修正）——不物化整块 X。
`rhs!` 会被**重复调用**（每批前推/回代各一次）⟹ 必须**幂等**（绝对写入、无副作用）。
峰值内存 = LU 因子 O(Q·nb4²) + W0 O(Q·nb4·nb) + 批级工作集 O(批 × (nb4 + nb)·Q)。
逐块部分主元 LU（O(Q·nb4³)）+ 角块 Woodbury。返回 `(acc, log|det B|)`。

⚠️ **`lu!` 就地销毁 D[q]**（q = 1 对角块按本名改写，源码注明「D[q] 之后不再使用」）：
同一函数体第二次调用（如 Pfaffian 侧再消一次浴）必须重建 D——O(Q·nb4²) 便宜。
列独立 ⟹ 批划分任意（批式核心与物化整块逐位同值，探针
debug/exact_dt_scaling/probe_batched.jl S1b 对拍钉定）。

# 热边配平（`edge_scale`，2026-12-12）

R 是未归一的 Gibbs 权重（e^{−βε}）时，低温下 R ≫ 1：Woodbury 矩阵 `I + Yt·T⁻¹·W` 的 O(1) 部分
靠巨大项相抵消得到，精度指数式丢失；β = Inf 且有占据模时 R 含 Inf，LU 直接抛错。配平写法把
每个模式 k 的热边权重换到占据数形式：`1 + r·κ̄κ = (1 + r)·[(1 − n) + n·κ̄κ]`，n = r/(1+r) ∈ [0,1]，
对应的仍是同一个 B 的对角合同 `B̃ = S·B·S`——只缩放热边腿（首块 out 腿 rws[k] 与末块 in 腿 cls[k]），
缩放因子 `edge_scale[k] = s_k = √(1 − n_k)`。调用方传入**已缩放**的角块 `R̃ = S_a·R·S_b`（费米核
= diag(n)）与 `edge_scale`，本例程按

    B̃ = T + W·Yt，W = [E_a, E_b, E_i1, E_oQ]（4nb 列），

装配：T 保持**满测度**（与 β 无关、恒非奇异——块 LU 永不碰奇异首块），热边腿上的测度条目
`−1 → −s_k` 作为低秩修正进 Woodbury（Yt 含 Σ = diag(1 − s_k)），角块用 R̃。Woodbury 矩阵是 4nb 阶、
条目全在 [0, 1] 量级。接口 RHS 只落在未缩放的腿上（i1 = 首块 in 腿、oQ = 末块 out 腿及其余位置），
所以 `acc = E + C·B̃⁻¹·Cᵀ = E + C·B⁻¹·Cᵀ` 与未配平的同值；`log|det B|` 返回的是 **log|det B̃|**
（相差 2·Σ log s_k，配分比的记账由调用方按 det(S) 换算）。β = Inf 时占据模 s_k = 0：其 (a_k, b_k)
两条腿只剩角块 n_k = 1 的 2×2，T 仍非奇异。要求热边几何为 rws = 1:nb、cls = 末块 in 腿。"""
function _formb_chain_schur_batched(consume!::Fc, acc::Matrix{ComplexF64}, m::Int,
                                    D::Vector{Matrix{ComplexF64}}, ℓ::Vector{Matrix{ComplexF64}},
                                    R::Matrix{ComplexF64}, rws::Vector{Int}, cls::Vector{Int},
                                    rhs!::Fr; colsbatch::Int=0,
                                    edge_scale::Union{Nothing,AbstractVector{<:Real}}=nothing) where {Fc,Fr}
    Q = length(D)
    nb = length(rws)
    length(cls) == nb || throw(DimensionMismatch("角块行列选择子长度不等"))
    nb4 = size(D[1], 1)
    nb4 == 2nb || throw(DimensionMismatch("对角块阶须为 2·nb（out/in 腿数），got $nb4 vs $nb = $nb"))
    all(1 .<= rws .<= nb4) || throw(ArgumentError("角块行腿须落在首位置块内"))
    all((Q - 1) * nb4 .< cls .<= Q * nb4) || throw(ArgumentError("角块列腿须落在末位置块内"))
    scaled = edge_scale !== nothing
    if scaled
        (rws == collect(1:nb) && cls == collect((Q - 1) * nb4 + nb + 1:Q * nb4)) || throw(ArgumentError(
            "edge_scale 只支持热边几何 rws = 1:nb（首块 out 腿）× cls = 末块 in 腿"))
        (length(edge_scale) == nb && all(x -> isfinite(x) && x >= 0, edge_scale)) || throw(ArgumentError(
            "edge_scale 须为长度 nb 的非负有限缩放因子"))
    end
    ldet = 0.0
    # 块 LU：D̃_q = D_q + L_q·D̃_{q−1}⁻¹·L_qᵀ（L 只剩 (out,in) 象限 ⟹ 修正只落 (out,out) 象限）
    # 缓冲跨位置复用（rhsB 先装 L_qᵀ 非零部分、ldiv! 后变 X；fresh = 带修正的 Dq 副本——
    # LU 因子须持独立矩阵 ⟹ fresh 逐位置新分配且**存活于 F**，其余零中间分配）
    rhsB = zeros(ComplexF64, nb4, nb)
    F = Vector{typeof(lu(D[1]))}(undef, Q)
    for q in 1:Q
        Dq = D[q]
        if q ≥ 2
            fill!(rhsB, 0.0)
            rhsB[nb+1:nb4, :] .= transpose(ℓ[q])                    # L_qᵀ 的非零部分（in 行）
            ldiv!(F[q-1], rhsB)                                       # rhsB ← X（nb4 × nb）
            fresh = zeros(ComplexF64, nb4, nb4)
            copyto!(fresh, Dq)
            mul!(view(fresh, 1:nb, 1:nb), ℓ[q], view(rhsB, nb+1:nb4, 1:nb), 1.0, 1.0)
            F[q] = lu!(fresh)                                         # 就地：D[q] 之后不再使用
        else
            F[q] = lu!(Dq)
        end
        ldet += logabsdet(F[q])[1]
    end
    # T 的原始列批求解（前推 + 后推；未含角块 Woodbury；列独立 ⟹ 批划分任意）。
    # 内存设计：批级工作缓冲 X0/Zins/zbuf **跨批复用**（无每批分配垃圾）；前推只存
    # 各位置 z 的 ins 半（Zins，Q·nb × 批——修正项 ℓ·z 只用 ins 半），全 z 走单缓冲
    # 逐位置复用；回代的 y_q 由 fillrhs! 再生成（幂等：绝对写入、无副作用）+ Zins +
    # x_{q+1} 的 out 行重建 ⟹ 不留 Q·nb4 × 批 的 Yq/Zq 全量工作集
    function sweep!(fillrhs!, X0, Zins, zbuf, cols)
        nc = length(cols)
        for q in 1:Q
            zq = view(zbuf, :, 1:nc)
            fill!(zq, 0.0)                                            # 回调只写非零条目——复用缓冲须清零
            fillrhs!(zq, q, cols)
            if q ≥ 2                                                  # L_q·z_{q−1}（只剩 out 行；β=1 原地减，无临时分配）
                mul!(view(zbuf, 1:nb, 1:nc), ℓ[q], view(Zins, (q - 2) * nb+1:(q - 1) * nb, 1:nc), -1.0, 1.0)
            end
            ldiv!(F[q], zq)                                           # z_q 就地
            view(Zins, (q - 1) * nb+1:q * nb, 1:nc) .= view(zbuf, nb+1:nb4, 1:nc)
        end
        for q in Q:-1:1
            dst = view(X0, (q - 1) * nb4 + 1:q * nb4, 1:nc)
            fill!(dst, 0.0)                                           # X0 跨批复用 ⟹ 清零（回调只写非零条目）
            fillrhs!(dst, q, cols)
            if q ≥ 2
                mul!(view(X0, (q - 1) * nb4+1:(q - 1) * nb4 + nb, 1:nc),
                     ℓ[q], view(Zins, (q - 2) * nb+1:(q - 1) * nb, 1:nc), -1.0, 1.0)
            end
            if q < Q
                mul!(view(X0, (q - 1) * nb4 + nb+1:q * nb4, 1:nc),
                     transpose(ℓ[q+1]), view(X0, q * nb4+1:q * nb4 + nb, 1:nc), 1.0, 1.0)
            end
            ldiv!(F[q], dst)                                          # x_q 就地
        end
        X0
    end
    cb = colsbatch > 0 ? colsbatch : clamp(cld(128 * 2^20, 16 * nb4 * Q), 1, m)   # 批 ~128 MB（BLAS 效率与峰值内存折中）
    nw = scaled ? 4nb : 2nb                                           # Woodbury 列数（配平 = 热边腿 + 两端测度伙伴腿）
    nbuf = max(cb, nw)                                                # 角块批固定 nw 列 ⟹ 缓冲按大者开
    X0 = zeros(ComplexF64, nb4 * Q, nbuf)                             # 批级缓冲（跨批复用；短批用 1:nc 视图）
    Zins = zeros(ComplexF64, nb * Q, nbuf)
    zbuf = zeros(ComplexF64, nb4, nbuf)
    W0M = zeros(ComplexF64, nb4 * Q, nbuf)
    if scaled
        # 配平热边（见 docstring）：腿段 ra = 首块 out（a）、ri = 首块 in（i1）、ro = 末块 out（oQ）、rb = 末块 in（b）
        ra, ri = 1:nb, nb+1:2nb
        ro, rb = (Q - 1) * nb4+1:(Q - 1) * nb4+nb, (Q - 1) * nb4+nb+1:Q * nb4
        Σ = Diagonal(1.0 .- Float64.(edge_scale))                      # 测度条目改动量 σ_k = 1 − s_k（见 applyYt）
        "Yt·A（A 的行 = 浴腿）。W·Yt 在 (a_k, i1_k)、(oQ_k, b_k) 上给 +σ_k、其转置位置给 −σ_k（满测度 −1 → −s_k），
        (a_k, b_l) 上给 R[k,l]、(b_k, a_l) 上给 −R[l,k] ⟹ 行组 a：R·A[b] + Σ·A[i1]；b：−Rᵀ·A[a] − Σ·A[oQ]；
        i1：−Σ·A[a]；oQ：+Σ·A[b]"
        applyYt(A) = [R * A[rb, :] + Σ * A[ri, :]; -transpose(R) * A[ra, :] - Σ * A[ro, :];
                      -Σ * A[ra, :]; Σ * A[rb, :]]                        # 4nb × size(A, 2)
        function edgefill!(yq, q, cols)                               # W = [E_a, E_b, E_i1, E_oQ] 的 RHS 列
            for (j, c) in enumerate(cols)
                if q == 1
                    c ≤ nb && (yq[c, j] = 1.0)
                    2nb < c ≤ 3nb && (yq[nb + c - 2nb, j] = 1.0)
                elseif q == Q
                    nb < c ≤ 2nb && (yq[nb + c - nb, j] = 1.0)
                    c > 3nb && (yq[c - 3nb, j] = 1.0)
                end
            end
            yq
        end
        sweep!(edgefill!, X0, Zins, zbuf, 1:nw)
        W0 = X0[:, 1:nw]                                              # T⁻¹·W（跨批稳定；索引切片 = 副本）
        FS = lu(I + applyYt(W0))                                      # I + Yt·T⁻¹·W（4nb 阶，条目 O(1)）
        for c0 in 1:cb:m
            cols = c0:min(c0 + cb - 1, m)
            nc = length(cols)
            sweep!(rhs!, X0, Zins, zbuf, cols)
            mul!(view(W0M, :, 1:nc), W0, FS \ applyYt(view(X0, :, 1:nc)))
            X0v = view(X0, :, 1:nc)
            X0v .-= view(W0M, :, 1:nc)
            consume!(acc, X0v, cols)
        end
        return acc, ldet + logabsdet(FS)[1]
    end
    function cornerfill!(yq, q, cols)
        for a in 1:nb
            if q == 1
                j = findfirst(==(a), cols);  j === nothing || (yq[rws[a], j] = 1.0)
            elseif q == Q
                j = findfirst(==(nb + a), cols); j === nothing || (yq[cls[a] - (Q - 1) * nb4, j] = 1.0)
            end
        end
        yq
    end
    sweep!(cornerfill!, X0, Zins, zbuf, 1:nw)
    W0 = X0[:, 1:nw]                                                  # T⁻¹·[E_rws | E_cls]（角块列副本，跨批稳定）
    # Woodbury：B = T + W·Yt（W = [E_rws, E_cls]、Yt = [E_cls·Rᵀ | −E_rws·R]）。
    # Yt 只有 2nb·nb 个非零 ⟹ 角块应用按稀疏式取行 Yt·A = [R·A[cls, :]; −Rᵀ·A[rws, :]]，
    # 省 O(Q·nb4·nb·nc) 的稠密 gemm 与 2nb×nb4Q 存储（FS 的算式同值、舍入路径微移 ≤ ulp）
    YW = [R * W0[cls, :]; -transpose(R) * W0[rws, :]]                 # = Yt·W0（2nb × 2nb）
    FS = lu(I + YW)
    for c0 in 1:cb:m
        cols = c0:min(c0 + cb - 1, m)
        nc = length(cols)
        sweep!(rhs!, X0, Zins, zbuf, cols)
        YA = [R * X0[cls, 1:nc]; -transpose(R) * X0[rws, 1:nc]]       # = Yt·X0（2nb × nc）
        mul!(view(W0M, :, 1:nc), W0, FS \ YA)                         # Woodbury 修正项
        X0v = view(X0, :, 1:nc)
        X0v .-= view(W0M, :, 1:nc)
        consume!(acc, X0v, cols)
    end
    return acc, ldet + logabsdet(FS)[1]
end

"""块三对角 + 角块的 Schur 求解（稠密 Ct 接口；物化整块 X = B⁻¹·Ct，O(Q·nb4·m) 内存——
批式核心 `_formb_chain_schur_batched` 的稠密包装；`edge_scale` = 热边配平缩放因子，语义见批式核心）。
返回 `(X, logdetB)`（配平时 logdetB = log|det B̃|）。
⚠️ `lu!` 就地销毁 D[q]——同一函数体第二次调用必须重建 D（见批式核心 docstring）。"""
function _formb_chain_schur(D::Vector{Matrix{ComplexF64}}, ℓ::Vector{Matrix{ComplexF64}},
                            R::Matrix{ComplexF64}, rws::Vector{Int}, cls::Vector{Int},
                            Ct::Matrix{ComplexF64}; edge_scale::Union{Nothing,AbstractVector{<:Real}}=nothing)
    nb4 = size(D[1], 1)
    m = size(Ct, 2)
    X = Matrix{ComplexF64}(undef, nb4 * length(D), m)
    rhs!(yq, q, cols) = (@views yq .= Ct[(q - 1) * nb4 + 1:q * nb4, cols])
    consume!(acc, Xb, cols) = (@views acc[:, cols] .= Xb; acc)
    return _formb_chain_schur_batched(consume!, X, m, D, ℓ, R, rws, cls, rhs!; edge_scale=edge_scale)
end

# ------------------------------ 谱离散（原 eigensolve.jl；GL-M 求积节点，
# 浴 h₀ 按需内联构造；← QuAPI/exactif/test/exactif_api.jl 原样移植） -------

"GL-M 求积节点上的谱数据（求积节点，非物理模式）。μ = 谱平移。"
function _quad_nodes(f::AbstractBoundedFunction, μ::Real, M::Int)
    lb, ub = lowerbound(f), upperbound(f)
    xs, ws = gauss_legendre(M)
    half = (ub - lb) / 2
    Es = [(lb + ub) / 2 + half * x - μ for x in xs]
    wΓ = [half * w * f((lb + ub) / 2 + half * x) for (x, w) in zip(xs, ws)]
    Vsq = sqrt.(max.(wΓ, 0.0))
    return Es, Vsq, wΓ
end

# 离散谱 = 物理模式直取（严格核的浴侧是二次型——离散浴下核天然精确，无求积
# 误差；模式数 = 谱线数，gfsolver 的 nbath 不消费，EDToulouseSolver docstring
# 「离散谱 = 谱线数目」的实装。此前缺失：DiracDelta 走 GL 路径在 f(ϵ) 求值处
# 抛「can not call to a delta function」、DiscreteSpectrum 的 ±Inf 撑界静默产
# 出 Inf/NaN——两者都不该被静默拒收/污染，2026-11-21 补齐）。
# 死模过滤契约沿用：wΓ ≤ 0 的线剔除（α = 0 线 = 死模，K ≥ 1 守卫不变）。
_quad_nodes(f::DiracDelta, μ::Real, ::Int) =
    ([f.ω - μ], [sqrt(max(f.α, 0.0))], [Float64(f.α)])

_quad_nodes(f::DiscreteSpectrum, μ::Real, ::Int) =
    (collect(Float64.(frequencies(f))) .- μ,
     sqrt.(max.(spectrumvalues(f), 0.0)),
     collect(Float64.(spectrumvalues(f))))
