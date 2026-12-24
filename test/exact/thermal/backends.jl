# thermal/backends.jl —— 两个公开后端与独立稠密浴图逐块对照。
@testset "费米热轮廓：backend 选择" begin
    β = 2.0
    μ = 0.1
    scheme = IFD.ExactEqualDistantKernel(IFD.EDToulouseSolver(4))
    for weights in ([0.04, 0.03], [0.0, 0.0]), Nτ in (1, 3), Nt in (0, 2)
        bath = discretefermionicbath([-0.3, 0.5], weights; β, μ)
        t = Nt == 0 ? 0.0 : 0.4
        es, ev = IFD._normal_spectral_data(bath.spectrum, μ, scheme.solver)
        gates = fill(IFD._gaussian_gate(ev, β / Nτ), Nτ)
        if Nt > 0
            append!(gates, fill(IFD._gaussian_gate(ev, im * t / Nt), Nt))
            append!(gates, fill(IFD._gaussian_gate(ev, -im * t / Nt), Nt))
        end
        H, bathdet = thermal_ref_dense(gates)
        ref = Matrix{ComplexF64}(I, size(H)...) - H \ Matrix{ComplexF64}(I, size(H)...)
        refnd = bathdet * det(H) * exp(-IFD._normal_logZB(es, β))
        inds = Dict(:τ => collect(1:Nτ))
        if Nt > 0
            inds[:+] = collect(Nτ+1:Nτ+Nt)
            inds[:-] = collect(Nτ+2Nt:-1:Nτ+Nt+1)
        end
        for backend in (:sparse, :cycle)
            selected = IFD.ExactEqualDistantKernel(IFD.EDToulouseSolver(4; backend))
            if Nt == 0
                corr, nd = IFD.exact_fermionic_Δτ(bath.spectrum;
                    β, N=Nτ, μ, gfsolver=selected.solver)
                routed = IFD.Δτ(bath; N=Nτ, scheme=selected)
                reduced, reduced_nd = IFD.exact_fermionic_Δm(bath.spectrum;
                    β, Nτ, Nt=0, t=0.0, μ, gfsolver=selected.solver)
                @test reduced ≈ corr
                @test reduced_nd ≈ nd
                @test IFD.Δm(bath; Nτ, Nt=0, t=0.0, scheme=selected) ≈ corr
            else
                corr, nd = IFD.exact_fermionic_Δm(bath.spectrum;
                    β, Nτ, Nt, t, μ, gfsolver=selected.solver)
                routed = IFD.Δm(bath; Nτ, Nt, t, scheme=selected)
            end
            @test routed ≈ corr
            @test nd ≈ refnd atol = 1e-11 rtol = 1e-11
            for a in keys(inds), b in keys(inds)
                @test IFD.branch(corr, a, b) ≈ ref[inds[a], inds[b]] atol = 1e-11 rtol = 1e-11
            end
        end
    end

    @testset "非法后端及关键字守卫" begin
        bath = discretefermionicbath([0.3], [0.0625]; β)
        for (Nt, t) in ((0, 0.0), (2, 0.4))
            @test_throws MethodError IFD.exact_fermionic_Δm(bath.spectrum;
                β, Nτ=3, Nt, t, backend=:bogus)
            @test_throws MethodError IFD.Δm(bath; Nτ=3, Nt, t, scheme, backend=:bogus)
        end
        @test_throws MethodError IFD.exact_fermionic_Δτ(bath.spectrum; β, N=3, backend=:bogus)
        @test_throws MethodError IFD.Δτ(bath; N=3, scheme, backend=:bogus)
        for backend in (:sparse, :cycle, :bogus)
            @test_throws MethodError IFD.Δτ(bath; N=3, backend)
            @test_throws MethodError IFD.Δm(bath; Nτ=3, Nt=2, t=0.4, backend)
        end
        for test_scheme in (IFD.QuAPI(), scheme)
            @test_throws MethodError IFD.Δτ(bath; N=3, scheme=test_scheme, backned=:cycle)
            @test_throws MethodError IFD.Δm(bath; Nτ=3, Nt=2, t=0.4, scheme=test_scheme, backned=:cycle)
        end
        @test IFD.Δτ(bath; N=3) ≈ IFD.Δτ(bath; N=3, scheme=IFD.QuAPI())
        @test IFD.Δm(bath; Nτ=3, Nt=2, t=0.4) ≈ IFD.Δm(bath; Nτ=3, Nt=2, t=0.4, scheme=IFD.QuAPI())
    end
end
