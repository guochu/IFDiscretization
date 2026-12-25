# =============================================================================
# _pfaffian.jl —— 数值 Pfaffian（Parlett–Reid，O(n³)）——单元测试 helper
#
# 通用线性代数例程（原 src/exactif_util.jl 的消元名下例程，2026-12-25 随
# 后端收口迁入测试侧，函数体逐字保留；src/ 不再需要它）。返回 (−1)^{n/2}·Pf
#（= 主元连乘 A[k+1,k]；世界线求值器 pf_std 与 normdelta 锚的既定符号约定）。
#
# 主元 |A[k+1,k]| < 1e-14 时在同列向下找主元并**同时**交换行列；行/列对换 = 奇置换，
# Pf(PᵀAP) = −Pf(A)，故每次交换结果变号。2026-11-25 修复：旧版列交换右端索引顺序写反
# （`A[:, [kp, r]] = A[:, [kp, r]]` 为空操作）且不记录交换符号——一旦触发主元交换，矩阵
# 失去反对称性，返回值无意义（非仅差符号）。金标准 test/exact/bcs_realtime.jl「Pfaffian
# 主元交换回归」。
# =============================================================================
function pfaffian(A0::Matrix{ComplexF64})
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
