# thermal/_references.jl —— 独立稠密浴图参照。
# 局部门与生产实现相同；保留全部浴变量后一次求解，不调用稀疏图或循环递推。

"单接口稠密浴图；seam 指定实时间热闭合，缺省为反周期闭合。"
function thermal_ref_dense(gates; seam=nothing)
    L = length(gates)
    K = size(first(gates), 1) - 1
    R = seam === nothing ? Matrix{ComplexF64}(I, K, K) : seam
    M = Matrix{ComplexF64}(I, L * K, L * K)
    V = zeros(ComplexF64, L, L * K)
    W = zeros(ComplexF64, L * K, L)
    for (j, u) in enumerate(gates)
        before = (j - 1) * K + 1:j * K
        next = mod(j, L)
        after = next * K + 1:(next + 1) * K
        S = j == L ? -R : Matrix{ComplexF64}(I, K, K)
        M[after, before] -= S * u[2:end, 2:end]
        V[j, before] = u[1, 2:end]
        W[after, j] = S * u[2:end, 1]
    end
    return diagm([u[1, 1] for u in gates]) + V * (M \ W), det(M)
end

"256 位单接口浴图与对偶字典；使用相同的 Float64 局部门以隔离求解误差。"
function thermal_ref_precise(gates, logZB)
    return setprecision(BigFloat, 256) do
        gs = map(u -> Complex{BigFloat}.(u), gates)
        L = length(gs)
        K = size(first(gs), 1) - 1
        M = Matrix{Complex{BigFloat}}(I, L * K, L * K)
        V = zeros(Complex{BigFloat}, L, L * K)
        W = zeros(Complex{BigFloat}, L * K, L)
        for (j, u) in enumerate(gs)
            before = (j - 1) * K + 1:j * K
            after = mod(j, L) * K + 1:(mod(j, L) + 1) * K
            sign = j == L ? -1 : 1
            M[after, before] -= sign * u[2:end, 2:end]
            V[j, before] = u[1, 2:end]
            W[after, j] = sign * u[2:end, 1]
        end
        H = diagm([u[1, 1] for u in gs]) + V * (M \ W)
        d = Matrix{Complex{BigFloat}}(I, L, L) - inv(H)
        nd = det(M) * det(H) * exp(-BigFloat(logZB))
        return Matrix{ComplexF64}(d), ComplexF64(nd)
    end
end

"256 位双接口 BCS coherent 浴图；不经过生产实现的稀疏消浴。"
function thermal_ref_bcs_coherent(gates)
    return setprecision(BigFloat, 256) do
        gs = map(x -> Complex{BigFloat}.(x), gates)
        L = length(gs)
        K = size(first(gs), 1) - 2
        M = Matrix{Complex{BigFloat}}(I, L * K, L * K)
        V = zeros(Complex{BigFloat}, 2L, L * K)
        W = zeros(Complex{BigFloat}, L * K, 2L)
        D = zeros(Complex{BigFloat}, 2L, 2L)
        for (j, u) in enumerate(gs)
            pre = (j - 1) * K + 1:j * K
            nxt = mod(j, L) * K + 1:(mod(j, L) + 1) * K
            ids = [j, L + j]
            s = j == L ? -1 : 1
            M[nxt, pre] -= s * u[3:end, 3:end]
            V[ids, pre] = u[1:2, 3:end]
            W[nxt, ids] = s * u[3:end, 1:2]
            D[ids, ids] = u[1:2, 1:2]
        end
        H = D + V * (M \ W)
        return H, det(M)
    end
end
