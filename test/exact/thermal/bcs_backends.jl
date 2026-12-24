# Both public BCS thermal backends, including reduction and zero-pairing anchors.
@testset "BCS thermal: cycle and sparse physical channels" begin
    for β in (0.2, 2., 8.), Nτ in (1, 4), Nt in (0, 2), Δ in (0., 0.3+0.2im),
        f in (discretefermionicbath([-.4,.7], [.03,.05]; β).spectrum, semicircular())
        args = Nt == 0 ? (; N=Nτ) : (; Nτ, Nt, t=.4)
        fn = Nt == 0 ? exact_bcs_Δτ : exact_bcs_Δm
        brs = Nt == 0 ? (:τ,) : (:τ, :+, :-)
        sparse, sn = fn(f; β, args..., Δ, gfsolver=EDToulouseSolver(8; backend=:sparse))
        cycle, cn = fn(f; β, args..., Δ, gfsolver=EDToulouseSolver(8; backend=:cycle))
        @test cn ≈ sn atol=2e-10 rtol=2e-10
        for field in (:uu, :dd, :ud, :du), a in brs, b in brs
            @test branch(getproperty(cycle,field),a,b) ≈ branch(getproperty(sparse,field),a,b) atol=2e-10 rtol=2e-10
        end
        if iszero(Δ)
            normalfn = Nt == 0 ? exact_fermionic_Δτ : exact_fermionic_Δm
            for backend in (:sparse, :cycle)
                c, nd = backend === :sparse ? (sparse,sn) : (cycle,cn)
                normal, nn = normalfn(f; β, args..., gfsolver=EDToulouseSolver(8; backend))
                @test nd ≈ nn^2 atol=2e-10 rtol=2e-10
                for a in brs, b in brs
                    @test branch(c.uu,a,b) ≈ branch(normal,a,b) atol=2e-10 rtol=2e-10
                    @test branch(c.dd,a,b) ≈ branch(normal,a,b) atol=2e-10 rtol=2e-10
                    @test norm(branch(c.ud,a,b)) < 2e-10
                    @test norm(branch(c.du,a,b)) < 2e-10
                end
            end
        end
    end
    for backend in (:sparse, :cycle), Nt in (0,2)
        β=2.; f=discretefermionicbath([.3],[0.];β).spectrum
        c,n = Nt == 0 ? exact_bcs_Δτ(f;β,N=3,Δ=.3+.2im,gfsolver=EDToulouseSolver(4;backend)) :
            exact_bcs_Δm(f;β,Nτ=3,Nt,t=.4,Δ=.3+.2im,gfsolver=EDToulouseSolver(4;backend))
        @test n≈1 atol=1e-12
        @test all(iszero,(c.uu,c.dd,c.ud,c.du))
    end
    # Compare coherent elimination and the four-channel dictionary with the
    # independent 256-bit graph in the stable moderate-temperature range.
    for β in (0.2,2.,8.), Nτ in (1,8), Nt in (0,2)
        Δ=.3+.2im
        f=discretefermionicbath([-.4,.7],[.03,.05];β).spectrum
        es,ev=IFD._bcs_spectral_data(f,Δ,0.,EDToulouseSolver(2))
        gates=vcat(fill(IFD._gaussian_gate(ev,β/Nτ),Nτ),
            fill(IFD._gaussian_gate(ev,.2im),Nt),fill(IFD._gaussian_gate(ev,-.2im),Nt))
        Hr,zr=thermal_ref_bcs_coherent(gates)
        shift=sum(e -> β*hypot(e,abs(Δ))+2log1p(exp(-β*hypot(e,abs(Δ)))),es)
        L=size(Hr,1)÷2; A=Hr[1:L,1:L]; B=Hr[1:L,L+1:end]
        C=Hr[L+1:end,1:L]; D=Hr[L+1:end,L+1:end]; ai=inv(A)
        refs=(I-ai,-ai*B,-C*ai,I-transpose(D-C*ai*B))
        nr=ComplexF64(zr*det(A)*exp(-BigFloat(shift)))
        for backend in (:sparse,:cycle)
            H,lb,p=IFD._gaussian_coherent(gates,2,backend)
            @test H≈ComplexF64.(Hr) atol=2e-10 rtol=2e-10
            @test p*exp(lb)≈ComplexF64(zr) atol=2e-10 rtol=2e-10
            channels,nd=IFD._bcs_gaussian_dual(H,lb,p,shift)
            @test nd≈nr atol=2e-10 rtol=2e-10
            for (got,ref) in zip(channels,refs)
                @test got≈ComplexF64.(ref) atol=2e-10 rtol=2e-10
            end
        end
    end
end
