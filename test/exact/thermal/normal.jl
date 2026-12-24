# thermal/normal.jl —— 普通费米热轮廓：图、对偶字典及容器契约。
@testset "费米热轮廓：独立浴图、对偶字典与容器" begin
    for V in ([0.2, 0.17], ComplexF64[0.2 + 0.1im, 0.17 - 0.03im]), N in (1, 3)
        E = [-0.3, 0.5]
        β = 2.0
        dt = 0.13
        h = ComplexF64[0 V'; V diagm(E)]
        U = exp(-im * dt * h)
        T = exp(-β / N * h)
        for gates in (fill(T, N), vcat(fill(T, N), fill(U, N), fill(Matrix(U'), N)))
            H, lb, p = IFD._gaussian_cycle(gates, 1)
            Hr, c = thermal_ref_dense(gates)
            @test H ≈ Hr atol = 1e-12
            @test p * exp(lb) ≈ c atol = 1e-12
            d, nd = IFD._normal_gaussian_dual(H, lb, p, 0.0)
            @test d ≈ I - inv(Hr) atol = 1e-12
            @test nd ≈ c * det(Hr) atol = 1e-11
        end

        # 实轴字典锚：公开谱存 |V|²；反向支从轮廓顺序恢复物理步号。
        gates = vcat(fill(U, N), fill(Matrix(U'), N))
        R = diagm(exp.(-β * E))
        H, lb, p = IFD._gaussian_cycle(gates, 1; boundary=(left=Matrix{ComplexF64}(I, length(E), length(E)), right=R))
        d, nd = IFD._normal_gaussian_dual(H, lb, p, IFD._normal_logZB(E, β))
        bath = discretefermionicbath(E, abs2.(V); β)
        c, refnd = IFD.exact_fermionic_Δt(bath.spectrum; β, N, t=N * dt)
        perm = vcat(1:N, 2N:-1:N+1)
        dd = d[perm, perm]
        @test nd ≈ refnd atol = 1e-12
        for (ia, a) in enumerate((:+, :-)), (ib, b) in enumerate((:+, :-))
            @test dd[(ia-1)*N+1:ia*N, (ib-1)*N+1:ib*N] ≈ IFD.branch(c, a, b) atol = 1e-12
        end
    end

    # 局部实时间浴块奇异，整体闭合浴图仍可求解。
    h = ComplexF64[0 1; 1 0]
    u = exp(-im * pi / 2 * h)
    gates = [exp(-0.4 * h), u, Matrix(u')]
    H, lb, p = IFD._gaussian_cycle(gates, 1)
    Hr, c = thermal_ref_dense(gates)
    @test H ≈ Hr atol = 1e-12
    @test p * exp(lb) ≈ c atol = 1e-12

    for N in (1, 3), w in (0.0, 0.0625)
        bath = discretefermionicbath([0.3], [w]; β=1.0)
        a, nd = IFD.exact_fermionic_Δτ(bath.spectrum; β=1.0, N)
        b, ndb = IFD.exact_fermionic_Δm(bath.spectrum; β=1.0, Nτ=N, Nt=0, t=0.0)
        @test IFD.branch(a, :τ, :τ) ≈ IFD.branch(b, :τ, :τ)
        @test nd ≈ ndb
        @test a ≈ b
        @test size(IFD.Δτ(bath; N, scheme=IFD.ExactEqualDistantKernel())) == (N, N)
        if w == 0
            @test norm(a.data) < 1e-12
            @test nd ≈ 1 atol = 1e-12
        end
    end

    bath = discretefermionicbath([0.3], [0.0625]; β=1.0)
    c, nd = IFD.exact_fermionic_Δm(bath.spectrum; β=1.0, Nτ=3, Nt=2, t=0.4)
    for a in (:τ, :+, :-), b in (:τ, :+, :-)
        @test size(IFD.branch(c, a, b)) == (a === :τ ? 3 : 2, b === :τ ? 3 : 2)
    end
    @test IFD.Δm(bath; Nτ=3, Nt=2, t=0.4, scheme=IFD.ExactEqualDistantKernel()) ≈ c
    @test norm(IFD.branch(c, :τ, :+)) > 0
    @test norm(IFD.branch(c, :+, :τ)) > 0
    @test_throws ArgumentError IFD.branch(c, :bad, :τ)
    @test_throws ArgumentError IFD.exact_fermionic_Δτ(bath.spectrum; β=Inf, N=3)
    @test_throws ArgumentError IFD.exact_fermionic_Δτ(bath.spectrum; β=1.0, N=3, δτ=0.2)
    @test_throws ArgumentError IFD.exact_fermionic_Δm(bath.spectrum; β=1.0, Nτ=3, Nt=0, t=0.1)
end
