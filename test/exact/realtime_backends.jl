# Dense bath-variable oracle: intentionally no production graph assembly or recurrence.
# Generic element type also permits a 256-bit audit of the same unitary gates.
function _rt_dense_oracle(gates, m, nbar, n)
    T = eltype(first(gates))
    L = length(gates); K = size(n, 1)
    M = zeros(T, (L+1)*K, (L+1)*K)
    V = zeros(T, m*L, (L+1)*K)
    W = zeros(T, (L+1)*K, m*L)
    D = zeros(T, m*L, m*L)
    M[1:K, 1:K] = nbar
    M[1:K, L*K+1:end] = n
    for j in 1:L
        before = (j-1)*K+1:j*K
        after = j*K+1:(j+1)*K
        idx = collect(j:L:m*L)
        M[after, before] = -gates[j][m+1:end, m+1:end]
        M[after, after] = Matrix{T}(I, K, K)
        V[idx, before] = gates[j][1:m, m+1:end]
        W[after, idx] = gates[j][m+1:end, 1:m]
        D[idx, idx] = gates[j][1:m, 1:m]
    end
    return D + V*(M\W), det(M)
end

@testset "Real backends: dense normalized-seam oracle" begin
    rng = MersenneTwister(57328)
    for m in (1, 2), K in (1, 3), N in (1, 3), β in (0., 2., 1e4, Inf)
        # Noncommuting bath occupation and gate blocks exercise the BCS seam.
        q = Matrix(qr(randn(rng, ComplexF64, K, K)).Q)
        es = K == 1 ? [-0.7] : collect(range(-0.7, 0.4; length=K))
        n = q * Diagonal(IFD.fermidirac.(β, es)) * q'
        nb = q * Diagonal(IFD.fermidirac.(β, .-es)) * q'
        a = randn(rng, ComplexF64, m+K, m+K)
        u = exp(-0.2im * (a+a'))
        gates = vcat(fill(u, N), fill(Matrix(u'), N))
        H, z = _rt_dense_oracle(gates, m, nb, n)
        for backend in (:cycle, :sparse)
            h, la, phase = IFD._gaussian_coherent(gates, m, backend; boundary=(left=nb, right=n))
            @test h ≈ H atol=2e-12 rtol=2e-12
            @test phase*exp(la) ≈ z atol=2e-12 rtol=2e-12
        end
    end
    # A local bath block may be exactly singular. Neither route inverts it.
    u = ComplexF64[0 im; im 0]
    for occ in (0., 0.5), backend in (:cycle, :sparse)
        gates = [u, Matrix(u')]
        nb = fill(1-occ, 1, 1); n = fill(occ, 1, 1)
        h, la, phase = IFD._gaussian_coherent(gates, 1, backend; boundary=(left=nb, right=n))
        H, z = _rt_dense_oracle(gates, 1, nb, n)
        @test h ≈ H atol=1e-14
        @test phase*exp(la) ≈ z atol=1e-14
    end
    # The global coherent bath chart can still be singular when all occupied
    # bath amplitudes vanish. Local-block singularity and seam singularity differ.
    for backend in (:cycle, :sparse)
        @test_throws LinearAlgebra.SingularException IFD._gaussian_coherent(
            [u, Matrix(u')], 1, backend; boundary=(left=zeros(1,1), right=ones(1,1)))
    end
    setprecision(256) do
        u = Complex{BigFloat}[3//5 (4//5)*im; (4//5)*im 3//5]
        gates = vcat(fill(u, 5), fill(Matrix(u'), 5))
        for occ in (big"0", big"0.5", big"0.99999999999999999999", big"1")
            nb = fill(1-occ, 1, 1); n = fill(occ, 1, 1)
            H, z = _rt_dense_oracle(gates, 1, nb, n)
            for backend in (:cycle, :sparse)
                h, la, phase = IFD._gaussian_coherent(
                    Matrix{ComplexF64}.(gates), 1, backend;
                    boundary=(left=ComplexF64.(nb), right=ComplexF64.(n)))
                @test h ≈ ComplexF64.(H) atol=2e-12 rtol=2e-12
                @test phase*exp(la) ≈ ComplexF64(z) atol=2e-12 rtol=2e-12
            end
        end
    end
end

@testset "Real backends: physical four-channel dictionary and normalization" begin
    for Δ in (nothing, 0.0, 0.3+0.2im), β in (0., 2., 64., 1e4, Inf), N in (1, 3),
        (spectrum, μ, nbath) in ((discretefermionicbath([-0.3, 0., 0.5], [0.04, 0.02, 0.03]; β).spectrum, 0., 4),
                                (semicircular(), Δ === nothing ? 0.1 : 0., 8))
        exact = Δ === nothing ? exact_fermionic_Δt : exact_bcs_Δt
        extra = Δ === nothing ? (;) : (; Δ)
        ref, refnd = exact(spectrum; β, N, t=0.6, μ, extra..., gfsolver=EDToulouseSolver(nbath))
        for backend in (:cycle, :sparse)
            c, nd = exact(spectrum; β, N, t=0.6, μ, extra..., gfsolver=EDToulouseSolver(nbath; backend))
            @test nd ≈ refnd atol=2e-10 rtol=2e-10
            for field in (Δ === nothing ? (nothing,) : (:uu, :dd, :ud, :du)), a in (:+, :-), b in (:+, :-)
                x = field === nothing ? c : getproperty(c, field)
                y = field === nothing ? ref : getproperty(ref, field)
                @test branch(x, a, b) ≈ branch(y, a, b) atol=2e-10 rtol=2e-10
            end
        end
    end
    for backend in (:cycle, :sparse)
        s = EDToulouseSolver(4; backend)
        f = discretefermionicbath([0.3], [0.04]; β=2.).spectrum
        @test_throws ArgumentError exact_fermionic_Δt(f; β=-1., N=2, t=.4, gfsolver=s)
        @test_throws ArgumentError exact_fermionic_Δt(f; β=NaN, N=2, t=.4, gfsolver=s)
        @test_throws ArgumentError exact_fermionic_Δt(f; β=2., N=0, t=.4, gfsolver=s)
        @test_throws ArgumentError exact_bcs_Δt(f; β=2., N=2, t=Inf, gfsolver=s)
        @test_throws ArgumentError exact_bcs_Δt(f; β=2., N=2, t=.4, μ=.1, gfsolver=s)
        for exact in (exact_fermionic_Δt, exact_bcs_Δt)
            c, nd = exact(f; β=2., N=2, t=0., gfsolver=s)
            @test nd ≈ 1 atol=1e-12
            fields = exact === exact_fermionic_Δt ? (nothing,) : (:uu, :dd, :ud, :du)
            for field in fields, a in (:+, :-), b in (:+, :-)
                x = field === nothing ? c : getproperty(c, field)
                @test norm(branch(x, a, b)) < 1e-12
            end
        end
    end
end
