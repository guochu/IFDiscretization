# Test-only adapter: physical normal-bath dual with a configurable solve batch.
function thermal_test_sparse(gates, logZB; batch=64)
    H, lb, phase = IFD._gaussian_sparse(gates, 1; batch)
    IFD._normal_gaussian_dual(H, lb, phase, logZB)
end

# thermal/sparse.jl —— 强主元批量求解与低温核，对照 256 位独立浴图。
@testset "费米热轮廓：稀疏后端" begin
    @testset "缩放、主元与批量求解" begin
        rng = Random.MersenneTwister(20261223)
        for n in (1, 7, 31), nr in (1, 3, 64)
            A = SparseArrays.sprandn(rng, ComplexF64, n, n, 0.3) +
                SparseArrays.spdiagm(0 => ones(ComplexF64, n))
            scales = n == 1 ? [1.0] : 10.0 .^ range(-2, 2; length=n)
            A = SparseArrays.spdiagm(0 => scales) * A
            R = randn(rng, ComplexF64, n, nr)
            fac = IFD._gaussian_factors(A)
            X = IFD._gaussian_sparse_solve(fac, R)
            @test norm(A * X - R) / norm(R) < 1e-11
            @test norm(X - Matrix(A) \ R) / norm(X) < 1e-11
        end
    end

    @testset "低温 imag / mixed 公开接口" begin
        E = [-0.8, -0.25, 0.35, 0.9]
        weights = [0.04, 0.03, 0.02, 0.05]
        for β in (2.0, 64.0), mixed in (false, true)
            Nτ = 16
            Nt = mixed ? 2 : 0
            t = mixed ? 0.4 : 0.0
            bath = discretefermionicbath(E, weights; β)
            es, ev = IFD._normal_spectral_data(bath.spectrum, 0.0, IFD.EDToulouseSolver(4))
            gates = vcat(fill(IFD._gaussian_gate(ev, β / Nτ), Nτ),
                         fill(IFD._gaussian_gate(ev, 0.2im), Nt),
                         fill(IFD._gaussian_gate(ev, -0.2im), Nt))
            lb = IFD._normal_logZB(es, β)
            ref, refnd = thermal_ref_precise(gates, lb)
            # 纯虚时 :cycle（谱接缝）与 :global 都显式跑；混合轴在稳定化落地前
            # 只有 :global，:cycle 必须被低温守卫拦成 ArgumentError（2026-12-25）
            backends = mixed ? (:global,) : (:global, :cycle)
            for backend in backends
                solver = IFD.EDToulouseSolver(4; backend)
                c, nd = mixed ? IFD.exact_fermionic_Δm(bath.spectrum; β, Nτ, Nt, t, gfsolver=solver) :
                                IFD.exact_fermionic_Δτ(bath.spectrum; β, N=Nτ, gfsolver=solver)
                if mixed
                    inds = Dict(:τ => collect(1:Nτ), :+ => collect(Nτ+1:Nτ+Nt),
                                :- => collect(Nτ+2Nt:-1:Nτ+Nt+1))
                    for a in (:τ, :+, :-), b in (:τ, :+, :-)
                        @test IFD.branch(c, a, b) ≈ ref[inds[a], inds[b]] rtol = 1e-10 atol = 1e-11
                    end
                    @test IFD.Δm(bath; Nτ, Nt, t, scheme=IFD.ExactEqualDistantKernel(solver)) ≈ c
                else
                    @test IFD.branch(c, :τ, :τ) ≈ ref rtol = 1e-10 atol = 1e-11
                    @test IFD.Δτ(bath; N=Nτ, scheme=IFD.ExactEqualDistantKernel(solver)) ≈ c
                end
                @test nd ≈ refnd rtol = 1e-10
            end
            mixed && β > 8 && @test_throws ArgumentError IFD.exact_fermionic_Δm(bath.spectrum;
                β, Nτ, Nt, t, gfsolver=IFD.EDToulouseSolver(4; backend=:cycle))
            for batch in (1, 7, 64)
                d, n = thermal_test_sparse(gates, lb; batch)
                @test d ≈ ref rtol = 1e-10 atol = 1e-11
                @test n ≈ refnd rtol = 1e-10
            end
        end
    end

    @testset "空浴、单门闭合与局部奇异浴块" begin
        for L in (1, 3)
            d, n = thermal_test_sparse(fill(ones(ComplexF64, 1, 1), L), 0.0)
            @test norm(d) < 1e-14
            @test n ≈ 1
        end
        u = ComplexF64[0 -im; -im 0]
        h = ComplexF64[0 1; 1 0]
        for gates in ([exp(-0.4h)], [exp(-0.4h), u, Matrix(u')])
            ref, nref = thermal_ref_precise(gates, log(2.0))
            d, n = thermal_test_sparse(gates, log(2.0))
            @test d ≈ ref atol = 1e-12
            @test n ≈ nref atol = 1e-12
        end
        @test_throws ArgumentError thermal_test_sparse([ones(1, 1)], 0.0; batch=0)
        @test_throws ArgumentError thermal_test_sparse(Matrix{ComplexF64}[], 0.0)
        @test_throws ArgumentError thermal_test_sparse([ones(2, 2), ones(3, 3)], 0.0)
        @test_throws ArgumentError thermal_test_sparse([fill(Inf, 2, 2)], 0.0)
    end
end
