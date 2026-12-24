# exact/bcs_thermal.jl —— BCS 热轮廓公开接口、普通浴极限及参数守卫。
@testset "BCS 热轮廓：公开接口与 Δ=0 极限" begin
    for mixed in (false, true), Nτ in (1, 3)
        β = 2.0
        Nt = 2
        t = 0.3
        bath = discretebcsbath([-0.4, 0.7], [0.03, 0.05]; β, Δ=0.0)
        c, nd = mixed ? exact_bcs_Δm(bath.spectrum; β, Nτ, Nt, t) :
                        exact_bcs_Δτ(bath.spectrum; β, N=Nτ)
        n, nn = mixed ? exact_fermionic_Δm(bath.spectrum; β, Nτ, Nt, t) :
                        exact_fermionic_Δτ(bath.spectrum; β, N=Nτ)
        bs = mixed ? (:τ, :+, :-) : (:τ,)
        for a in bs, b in bs
            @test branch(c.uu, a, b) ≈ branch(n, a, b) atol = 2e-12
            @test branch(c.dd, a, b) ≈ branch(n, a, b) atol = 2e-12
            @test norm(branch(c.ud, a, b)) < 2e-12
            @test norm(branch(c.du, a, b)) < 2e-12
        end
        @test nd ≈ nn^2 rtol = 2e-12
        frombath = mixed ? IFDiscretization.Δm(bath; Nτ, Nt, t, scheme=ExactEqualDistantKernel()) :
                           IFDiscretization.Δτ(bath; N=Nτ, scheme=ExactEqualDistantKernel())
        @test frombath.uu ≈ c.uu
    end

    bath = discretebcsbath([0.3], [0.04]; β=2.0, Δ=0.4 + 0.2im)
    c, nd = exact_bcs_Δτ(bath.spectrum; β=2.0, N=3, Δ=bath.Δ)
    m, mnd = exact_bcs_Δm(bath.spectrum; β=2.0, Nτ=3, Nt=0, t=0.0, Δ=bath.Δ)
    @test c.uu ≈ m.uu
    @test c.ud ≈ m.ud
    @test nd ≈ mnd

    # 有限正 β、匹配步长、μ=0 与合法求解器参数。
    for β in (0.0, -1.0, Inf, NaN)
        @test_throws ArgumentError exact_bcs_Δτ(bath.spectrum; β, N=2, Δ=bath.Δ)
    end
    @test_throws ArgumentError exact_bcs_Δτ(bath.spectrum; β=2.0, N=0)
    @test_throws ArgumentError exact_bcs_Δτ(bath.spectrum; β=2.0, N=2, δτ=0.3)
    @test_throws ArgumentError exact_bcs_Δτ(bath.spectrum; β=2.0, N=2, μ=0.1)
    @test_throws ArgumentError exact_bcs_Δτ(bath.spectrum; β=2.0, N=2, Δ=Inf)
    @test_throws ArgumentError exact_bcs_Δτ(bath.spectrum; β=2.0, N=2, gfsolver=EDToulouseSolver(0))
    @test_throws ArgumentError exact_bcs_Δm(bath.spectrum; β=2.0, Nτ=2, Nt=0, t=0.1)
    @test_throws ArgumentError exact_bcs_Δm(bath.spectrum; β=2.0, Nτ=2, Nt=1, t=0.0)
end
