# Solver configuration covers each supported contour and rejects unused choices.
@testset "EDToulouseSolver: contour backends and solver-only configuration" begin
    @test EDToulouseSolver(4).nbath == 4
    @test EDToulouseSolver(4).backend === :default
    @test ExactEqualDistantKernel().solver.backend === :default
    @test EDToulouseSolver(Int32(4)) == EDToulouseSolver(4)
    @test EDToulouseSolver(4.0; backend=:cycle) == EDToulouseSolver(4; backend=:cycle)
    @test_throws ArgumentError EDToulouseSolver(4; backend=:bogus)

    β = 2.0
    bath = discretefermionicbath([-0.3, 0.5], [0.04, 0.03]; β)
    bcs = bcsbath(bath; Δ=0.3+0.2im)
    for b in (bath, bcs), contour in (:imag, :mixed, :real)
        default = contour === :real ? :formb : :sparse
        solver = EDToulouseSolver(4; backend=default)
        scheme = ExactEqualDistantKernel(solver)
        direct(s) = if b === bath
            contour === :imag ? exact_fermionic_Δτ(b.spectrum; β, N=3, gfsolver=s) :
            contour === :mixed ? exact_fermionic_Δm(b.spectrum; β, Nτ=3, Nt=2, t=0.4, gfsolver=s) :
                                 exact_fermionic_Δt(b.spectrum; β, N=2, t=0.4, gfsolver=s)
        else
            contour === :imag ? exact_bcs_Δτ(b.spectrum; β, N=3, Δ=b.Δ, gfsolver=s) :
            contour === :mixed ? exact_bcs_Δm(b.spectrum; β, Nτ=3, Nt=2, t=0.4, Δ=b.Δ, gfsolver=s) :
                                 exact_bcs_Δt(b.spectrum; β, N=2, t=0.4, Δ=b.Δ, gfsolver=s)
        end
        routed(sc) = contour === :imag ? IFD.Δτ(b; N=3, scheme=sc) :
                     contour === :mixed ? IFD.Δm(b; Nτ=3, Nt=2, t=0.4, scheme=sc) :
                                          IFD.Δt(b; N=2, t=0.4, scheme=sc)
        corr, nd = direct(solver)
        ref, refnd = direct(EDToulouseSolver(4))
        result = routed(scheme)
        @test nd == refnd
        for field in (b === bath ? (nothing,) : (:uu, :dd, :ud, :du))
            c = field === nothing ? corr : getproperty(corr, field)
            r = field === nothing ? ref : getproperty(ref, field)
            z = field === nothing ? result : getproperty(result, field)
            @test c == r
            @test z == c
        end
        supported = contour === :real ? (:formb, :cycle, :sparse) : (:sparse, :cycle)
        for backend in supported
            selected = EDToulouseSolver(4; backend)
            c, z = direct(selected)
            r = routed(ExactEqualDistantKernel(selected))
            @test z ≈ refnd atol=1e-11 rtol=1e-11
            for field in (b === bath ? (nothing,) : (:uu, :dd, :ud, :du))
                x = field === nothing ? c : getproperty(c, field)
                y = field === nothing ? ref : getproperty(ref, field)
                v = field === nothing ? r : getproperty(r, field)
                for a in (contour === :imag ? (:τ,) : contour === :real ? (:+, :-) : (:τ, :+, :-)),
                    br in (contour === :imag ? (:τ,) : contour === :real ? (:+, :-) : (:τ, :+, :-))
                    @test branch(x, a, br) ≈ branch(y, a, br) atol=1e-11 rtol=1e-11
                    @test branch(v, a, br) == branch(x, a, br)
                end
            end
        end
        for backend in setdiff((:formb, :sparse, :cycle), supported)
            unsupported = EDToulouseSolver(4; backend)
            @test_throws ArgumentError direct(unsupported)
            @test_throws ArgumentError routed(ExactEqualDistantKernel(unsupported))
        end
    end

    @testset "Standalone backend keyword is rejected" begin
        for b in (bath, bcs), contour in (:imag, :mixed, :real)
            args = contour === :imag ? (; N=3) :
                   contour === :mixed ? (; Nτ=3, Nt=2, t=0.4) : (; N=2, t=0.4)
            exact = b === bath ?
                (contour === :imag ? exact_fermionic_Δτ : contour === :mixed ? exact_fermionic_Δm : exact_fermionic_Δt) :
                (contour === :imag ? exact_bcs_Δτ : contour === :mixed ? exact_bcs_Δm : exact_bcs_Δt)
            route = contour === :imag ? IFD.Δτ : contour === :mixed ? IFD.Δm : IFD.Δt
            extra = b === bath ? (;) : (; Δ=b.Δ)
            configured = contour === :real ? :formb : :sparse
            for backend in (:cycle, nothing)
                for solver in (EDToulouseSolver(4), EDToulouseSolver(4; backend=configured))
                    @test_throws MethodError exact(b.spectrum; β, args..., extra..., gfsolver=solver, backend)
                    @test_throws MethodError route(b; args..., scheme=ExactEqualDistantKernel(solver), backend)
                end
            end
        end
        # Reject even an explicitly supplied nothing before the mixed contour reduces.
        for backend in (:cycle, nothing)
            @test_throws MethodError exact_fermionic_Δm(bath.spectrum;
                β, Nτ=3, Nt=0, t=0.0, backend)
            @test_throws MethodError IFD.Δm(bath; Nτ=3, Nt=0, t=0.0,
                scheme=ExactEqualDistantKernel(), backend)
        end
        for backend in (:sparse, :cycle)
            solver = EDToulouseSolver(4; backend)
            reduced, rn = exact_bcs_Δm(bcs.spectrum;
                β, Nτ=3, Nt=0, t=0.0, Δ=bcs.Δ, gfsolver=solver)
            imag, zn = exact_bcs_Δτ(bcs.spectrum; β, N=3, Δ=bcs.Δ, gfsolver=solver)
            @test rn == zn
            for field in (:uu, :dd, :ud, :du)
                @test getproperty(reduced, field) == getproperty(imag, field)
            end
        end
    end
end
