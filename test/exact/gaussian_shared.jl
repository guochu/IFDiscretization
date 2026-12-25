@testset "Shared Gaussian engines: trace and general seams" begin
    rng = MersenneTwister(721349)
    # Compare the compressed trace graph with independent explicit-endpoint
    # assembly. L=1 exercises diagonal and closure entries in the same block.
    for m in (1, 2), K in (0, 1, 3), L in (1, 4)
        a = randn(rng, ComplexF64, m+K, m+K)
        h = (a+a')/2
        gates = [exp(-λ*h) for λ in range(0.03, 0.12; length=L+1)[1:L]]
        id = Matrix{ComplexF64}(I, K, K)
        ref, z = _rt_dense_oracle(gates, m, id, id)
        for backend in (:cycle, :global)
            H, lb, phase = IFD._gaussian_coherent(gates, m, backend)
            @test H ≈ ref atol=2e-12 rtol=2e-12
            @test exp(lb)*phase ≈ z atol=2e-12 rtol=2e-12
            explicit, elb, ep = IFD._gaussian_coherent(gates, m, backend;
                boundary=(left=id, right=id))
            @test explicit ≈ H atol=2e-12 rtol=2e-12
            @test exp(elb)*ep ≈ exp(lb)*phase atol=2e-12 rtol=2e-12
        end
        @test size(IFD._gaussian_local_graph(gates, m).M) == (L*K, L*K)
        @test size(IFD._gaussian_local_graph(gates, m;
            boundary=(left=id, right=id)).M) == ((L+1)*K, (L+1)*K)
    end
    for backend in (:cycle, :global)
        @test_throws ArgumentError IFD._gaussian_coherent(Matrix{ComplexF64}[], 1, backend)
        @test_throws ArgumentError IFD._gaussian_coherent([ones(2,2)], 0, backend)
        @test_throws ArgumentError IFD._gaussian_coherent([ones(2,2),ones(3,3)], 1, backend)
        @test_throws ArgumentError IFD._gaussian_coherent([fill(Inf,2,2)], 1, backend)
        @test_throws DimensionMismatch IFD._gaussian_coherent([ones(2,2)], 1, backend;
            boundary=(left=ones(2,2), right=ones(2,2)))
        @test_throws ArgumentError IFD._gaussian_coherent([ones(2,2)], 1, backend;
            boundary=(left=fill(NaN,1,1), right=ones(1,1)))
    end
    @test_throws ArgumentError IFD._gaussian_coherent([ones(1,1)], 1, :bogus)
    @test_throws ArgumentError IFD._gaussian_sparse([ones(1,1)], 1; batch=0)
end
