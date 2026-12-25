# thermal/spectral.jl —— 均匀虚时轮廓的谱接缝（:cycle 的低温稳定分支）。
# 参照 = 独立稠密浴图（BigFloat 位数随 β|ε| 选：256 位覆盖 β|ε| ≲ 150，之后 512+ 位）。
# 测试温度点固定 δτ、让 Nτ 随 β 增长（δτ ≥ 16 的点不现实——Float64 门自身带噪声）。
@testset "费米/BCS 热轮廓：谱接缝（:cycle 均匀虚时分支）" begin

    _log1pexp(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))

    "独立稠密单接口浴图（位数 prec；相干核 + det M）。"
    function spectral_ref_normal(gates, logZB; prec=256)
        setprecision(BigFloat, prec) do
            gs = map(u -> Complex{BigFloat}.(u), gates)
            L = length(gs)
            K = size(first(gs), 1) - 1
            M = Matrix{Complex{BigFloat}}(I, L*K, L*K)
            V = zeros(Complex{BigFloat}, L, L*K)
            W = zeros(Complex{BigFloat}, L*K, L)
            for (j, u) in enumerate(gs)
                before = (j-1)*K+1:j*K
                nxt = mod(j, L)
                after = nxt*K+1:(nxt+1)*K
                s = j == L ? -1 : 1
                M[after, before] -= s * u[2:end, 2:end]
                V[j, before] = u[1, 2:end]
                W[after, j] = s * u[2:end, 1]
            end
            H = diagm([u[1, 1] for u in gs]) + V * (M \ W)
            nd = det(M) * det(H) * exp(-BigFloat(logZB))
            return H, I - inv(H), nd
        end
    end

    "独立稠密双接口 BCS 浴图（相干核 + log|det M|）。"
    function spectral_ref_bcs(gates; prec=256)
        setprecision(BigFloat, prec) do
            gs = map(u -> Complex{BigFloat}.(u), gates)
            L = length(gs)
            K = size(first(gs), 1) - 2
            M = Matrix{Complex{BigFloat}}(I, L*K, L*K)
            V = zeros(Complex{BigFloat}, 2L, L*K)
            W = zeros(Complex{BigFloat}, L*K, 2L)
            D = zeros(Complex{BigFloat}, 2L, 2L)
            for (j, u) in enumerate(gs)
                pre = (j-1)*K+1:j*K
                nxt = mod(j, L)
                after = nxt*K+1:(nxt+1)*K
                ids = [j, L + j]
                s = j == L ? -1 : 1
                M[after, pre] -= s * u[3:end, 3:end]
                V[ids, pre] = u[1:2, 3:end]
                W[after, ids] = s * u[3:end, 1:2]
                D[ids, ids] = u[1:2, 1:2]
            end
            return D + V * (M \ W), log(abs(det(M)))
        end
    end

    # ---- 谱接缝 vs 独立稠密浴图：m=1 实耦合 / 复耦合 / m=2 BCS，δτ = 4 固定 ----
    @testset "谱接缝 vs 独立稠密浴图（字典 ≤ 1e-12；nd ≤ 1e-11；logdet ≤ 1e-11）" begin
        δτ = 4.0
        E = [-0.8, -0.25, 0.35, 0.9]
        for (tag, ev, logZB, bcs) in (
                ("m=1 实耦合", IFD._normal_spectral_data(semicircular(1.0), 0.0, EDToulouseSolver(4))[2],
                 β -> IFD._normal_logZB(IFD._quad_nodes(semicircular(1.0), 0.0, 4)[1], β), false),
                ("m=1 复耦合", begin
                     es, vs, _ = IFD._quad_nodes(semicircular(1.0), 0.0, 4)
                     vs2 = vs .* exp.([0.3, 1.1, 2.0, 0.7] .* im)
                     h = zeros(ComplexF64, 5, 5)
                     h[1, 2:end] .= conj.(vs2); h[2:end, 1] .= vs2
                     h[2:end, 2:end] .= Diagonal(es)
                     eigen(Hermitian(h))
                 end,
                 β -> IFD._normal_logZB(IFD._quad_nodes(semicircular(1.0), 0.0, 4)[1], β), false),
                ("m=2 BCS", IFD._bcs_spectral_data(semicircular(1.0), 0.3 + 0.2im, 0.0, EDToulouseSolver(4))[2],
                 nothing, true))
            for β in (16.0, 64.0, 256.0)
                Nτ = round(Int, β / δτ)
                gates = fill(IFD._gaussian_gate(ev, δτ), Nτ)
                prec = β ≤ 64 ? 256 : 512
                if bcs
                    Hr, lbr = spectral_ref_bcs(gates; prec)
                    H, lb, ph = IFD._gaussian_coherent(gates, 2, :cycle)
                    @test H ≈ ComplexF64.(Hr) atol=1e-11 rtol=1e-12
                    @test abs(lb - lbr) ≤ 1e-11
                    @test ph ≈ 1.0
                else
                    logZBv = logZB(β)
                    Hr, dr, ndr = spectral_ref_normal(gates, logZBv; prec)
                    H, lb, ph = IFD._gaussian_coherent(gates, 1, :cycle)
                    d, nd = IFD._normal_gaussian_dual(H, lb, ph, logZBv)
                    @test H ≈ ComplexF64.(Hr) atol=1e-11 rtol=1e-12
                    @test d ≈ ComplexF64.(dr) atol=1e-12 rtol=1e-12
                    @test abs(nd - ndr) ≤ 1e-11 * abs(ndr)   # β=256 实测 7.7e-12（计划探针表 β=256 也是 2e-12）
                end
            end
        end
    end

    # ---- 一致性：Δτ ≡ Δm(Nt=0)；大 β 与 :global 的相干核一致（无溢出） ----
    @testset "一致性：Δτ ≡ Δm(Nt=0)；β → 2048 与 :global 相干核一致" begin
        δτ = 4.0
        for (f, M) in ((semicircular(1.0), 8), (DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36]), 2))
            for β in (16.0, 64.0)
                corr, nd = exact_fermionic_Δτ(f; β, N=round(Int, β / δτ), gfsolver=EDToulouseSolver(M))
                reduced, rnd = exact_fermionic_Δm(f; β, Nτ=round(Int, β / δτ), Nt=0, t=0.0,
                                                  gfsolver=EDToulouseSolver(M))
                @test IFD.branch(reduced, :τ, :τ) ≈ IFD.branch(corr, :τ, :τ)
                @test rnd ≈ nd
            end
        end
        # β = 1024/2048：谱接缝与 :global 的相干核相对差 ≤ 1e-12（BigFloat 参照太贵，
        # 用双后端互检——两者装配路径独立，探针已各自对独立参照钉过）
        for β in (1024.0, 2048.0)
            Nτ = round(Int, β / δτ)
            ev = IFD._normal_spectral_data(semicircular(1.0), 0.0, EDToulouseSolver(8))[2]
            gates = fill(IFD._gaussian_gate(ev, δτ), Nτ)
            Hs, ls, ps = IFD._gaussian_coherent(gates, 1, :cycle)
            Hg, lg, pg = IFD._gaussian_coherent(gates, 1, :global)
            # β·|ε| ≈ 1e3–2e3 处两个后端各自的舍入放大（:global 自身噪声主导），
            # 实测 β=1024 rel 7.8e-13 / β=2048 rel 5.7e-12、la 4.5e-11
            @test norm(Hs .- Hg) / norm(Hg) ≤ 1e-11
            @test abs(ls - lg) ≤ 1e-10
            @test all(isfinite, Hs)
        end
    end

    # ---- 混合轴谱-实分解（L 形 :cycle 的低温稳定分支，2026-12-25 落地）----
    # 验证门（IFD plan/exact-cycle-low-temperature-plan.md §5.3）在 debug/ 探针里对
    # 512/1024 位独立参照过门（rel(H) ≤ 6e-14、rel(nd) ≤ 6.1e-13）；此处以 :global
    # 互检钉回归。门不正定守卫（δτ 过大）保留。
    @testset "混合轴谱-实分解：:cycle vs :global ≤ 1e-12；δτ 过大门不正定报错" begin
        β = 64.0
        f = semicircular(1.0)
        for (Nt, tv) in ((2, 0.4), (1, 0.8)), Δ in (nothing, 0.3 + 0.2im)
            exact = Δ === nothing ? exact_fermionic_Δm : exact_bcs_Δm
            extra = Δ === nothing ? (;) : (; Δ)
            gl, gn = exact(f; β, Nτ=16, Nt, t=tv, extra..., gfsolver=EDToulouseSolver(8; backend=:global))
            cy, cn = exact(f; β, Nτ=16, Nt, t=tv, extra..., gfsolver=EDToulouseSolver(8; backend=:cycle))
            @test cn ≈ gn atol=1e-12 rtol=1e-12
            fields = Δ === nothing ? (nothing,) : (:uu, :dd, :ud, :du)
            for field in fields, a in (:τ, :+, :-), b in (:τ, :+, :-)
                x = field === nothing ? cy : getproperty(cy, field)
                g = field === nothing ? gl : getproperty(gl, field)
                @test IFD.branch(x, a, b) ≈ IFD.branch(g, a, b) atol=1e-12 rtol=1e-12
            end
        end
        # 门不正定：δτ·Λ 大到 Float64 门出现非正本征值（探针 debug/thermal_cycle_lowtemp：
        # E4/W4 谱在 δτ = 32 时 B 有 −1.8e-5 的本征值）
        E4 = [-0.8, -0.25, 0.35, 0.9]
        V4 = sqrt.([0.04, 0.03, 0.02, 0.05])
        h = zeros(ComplexF64, 5, 5)
        h[1, 2:end] .= conj.(V4); h[2:end, 1] .= V4
        h[2:end, 2:end] .= Diagonal(E4)
        ev = eigen(Hermitian(h))
        gates = fill(IFD._gaussian_gate(ev, 32.0), 16)
        @test_throws ArgumentError IFD._gaussian_coherent(gates, 1, :cycle)
        # :global 不受影响（同一点上可用）
        H, lb, ph = IFD._gaussian_coherent(gates, 1, :global)
        @test all(isfinite, H)
    end
end
