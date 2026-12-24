# thermal/bcs_graph.jl —— BCS 相位字典及双接口稀疏图。
@testset "BCS 热轮廓：零耦合、相位与独立浴图" begin
    for mixed in (false, true)
        β = 2.0
        Nτ = 3
        Nt = 2
        t = 0.4
        zero_bath = discretebcsbath([0.3], [0.0]; β, Δ=0.3 + 0.2im)
        z, nd = mixed ? IFD.exact_bcs_Δm(zero_bath.spectrum; β, Nτ, Nt, t, Δ=zero_bath.Δ) :
                        IFD.exact_bcs_Δτ(zero_bath.spectrum; β, N=Nτ, Δ=zero_bath.Δ)
        for channel in (z.uu, z.dd, z.ud, z.du)
            @test iszero(channel)
        end
        @test nd ≈ 1

        f = discretefermionicbath([-0.4, 0.7], [0.03, 0.05]; β).spectrum
        kernel(Δ) = mixed ? IFD.exact_bcs_Δm(f; β, Nτ, Nt, t, Δ) :
                            IFD.exact_bcs_Δτ(f; β, N=Nτ, Δ)
        c, n = kernel(0.4)
        cp, np = kernel(0.4exp(0.37im))
        for a in (mixed ? (:τ, :+, :-) : (:τ,)), b in (mixed ? (:τ, :+, :-) : (:τ,))
            @test IFD.branch(cp.uu, a, b) ≈ IFD.branch(c.uu, a, b) atol = 1e-12
            @test IFD.branch(cp.dd, a, b) ≈ IFD.branch(c.dd, a, b) atol = 1e-12
            @test IFD.branch(cp.ud, a, b) ≈ exp(0.37im) * IFD.branch(c.ud, a, b) atol = 1e-12
            @test IFD.branch(cp.du, a, b) ≈ exp(-0.37im) * IFD.branch(c.du, a, b) atol = 1e-12
        end
        @test n ≈ np
    end

    # 256 位参照使用相同的 Float64 门，只检验消浴与字典，不混入时间离散误差。
    for β in (2.0, 32.0, 64.0), mixed in (false, true)
        Nτ = 16
        Nt = mixed ? 2 : 0
        Δ = 0.3 + 0.2im
        bath = discretebcsbath([-0.4, 0.7], [0.03, 0.05]; β, Δ)
        es, ev = IFD._bcs_spectral_data(bath.spectrum, Δ, 0.0, IFD.EDToulouseSolver(2))
        gates = vcat(fill(IFD._gaussian_gate(ev, β / Nτ), Nτ),
                     fill(IFD._gaussian_gate(ev, 0.2im), Nt),
                     fill(IFD._gaussian_gate(ev, -0.2im), Nt))
        Hr, br = thermal_ref_bcs_coherent(gates)
        for batch in (1, 7, 64)
            H, lb, phase = IFD._gaussian_sparse(gates, 2; batch)
            @test H ≈ ComplexF64.(Hr) rtol = 1e-11 atol = 1e-11
            @test phase * exp(lb) ≈ ComplexF64(br) rtol = 1e-11
        end
    end
end
