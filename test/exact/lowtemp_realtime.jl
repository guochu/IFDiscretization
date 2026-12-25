# =============================================================================
# exact/lowtemp_realtime.jl —— 低温 / 零温金标准（:global 与 :cycle，费米 + BCS 实时严格核）
#
# 两条实轴严格核的热边自 2026-12-12 起按**占据数写法**装配：热边 = 占据数矩阵
# （boundary = n / n̄，条目 O(1)），配分因子走对数/归一化接缝——β = Inf（真空浴
# FermionicVacuum / BCSVacuum）且有占据模、任意大的有限 β 都不出 Inf / NaN、
# 不相消。2026-12-12 之前的热边是未归一的 Gibbs 权重 e^{−βε}（β|ε| ≳ 709 溢出、
# normdelta 相对误差随 β 指数增长），该历史写法只存在于 2026-12-24 之前的 git
# 提交里；消浴引擎为 :global（缺省）与 :cycle（test/exact/realtime_backends.jl
# 的稠密归一化接缝 oracle 对两者都钉过，含 256 位审计）。
# 本文件钉：
#   L1  费米 β = Inf：世界线消费 == Fock ED 门序列链（Z ≡ 1、n̄；真空 / 占据初态）
#   L2  费米 大 β：核与 normdelta 收敛到零温值；normdelta 实值
#   L3  费米 零温 / 大 β 核 == 稠密归一化接缝 oracle（_rt_dense_oracle，独立求解路径）
#   L5  BCS β = Inf：ED 端到端证书（bcs_realtime.jl T8 同款；Δ ∈ {0, 实, 复}）+ 大 β
#   L6  BCS Δ = 0 锚（β = Inf / 大 β）：uu/dd == 费米核、normdelta == 费米²
#   L8  守卫（β < 0 / NaN）+ 统一入口吃真空浴对象
# L1 / L2 / L5 / L6 / L8 的公开入口对 (:global, :cycle) 两个后端都显式跑
# （2026-12-25 后端收口 T2.5：缺省是 :global，:cycle 不靠缺省覆盖）。
# 参照机器沿用：_worldline.jl、_fermion_ed_chain.jl、_bcs_ed_chain.jl（β = Inf 时基态权重 = 1）、
# realtime_backends.jl 的 _rt_dense_oracle。
# 铁律同 bcs_realtime.jl：参照侧不做谱恒等式加速；全套件单线程。
# 谱的 GL 节点数一律取偶数（半圆 μ = 0 上没有恰在费米面的节点）；ε = 0 的情形由 GL-1 单节点谱覆盖。
# =============================================================================
using Random: MersenneTwister

@testset "低温 / 零温（费米 + BCS 实时严格核，β = Inf 与大 β；:global 与 :cycle）" begin

    fermi_spectra = [(DiracDelta(ω=-0.7, α=0.25), 1, "单模（占据）"),
                     (DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36]), 2, "双线（含负能量）"),
                     (bounded(ω -> 1.0 + 0.5 * ω, -1.0, 1.0), 4, "GL-4 非对称（半满）"),
                     (semicircular(1.0), 6, "GL-6 半圆（μ = 0）")]
    bcs_spectra = [(bounded(ω -> 0.15, -3.0, 3.0), 1, "GL-1（单节点 ε = 0）"),
                   (DiracDelta(ω=-0.8, α=0.4), 1, "单模（占据对）"),
                   (DiscreteSpectrum([-1.3, 0.2, 0.8], [0.2025, 0.11, 0.36]), 3, "三线（含负能量）"),
                   (bounded(ω -> 1.0, -1.0, 1.0), 2, "GL-2（半满）")]
    blkdev(x, y) = maximum(maximum(abs.(branch(x, b1, b2) .- branch(y, b1, b2)))
                           for b1 in (:+, :-), b2 in (:+, :-))
    allfinite(x) = all(all(isfinite, branch(x, b1, b2)) for b1 in (:+, :-), b2 in (:+, :-))
    kernerr(x, y) = max(blkdev(x.uu, y.uu), blkdev(x.dd, y.dd), blkdev(x.ud, y.ud), blkdev(x.du, y.du))
    kernfinite(x) = all(allfinite(b) for b in (x.uu, x.dd, x.ud, x.du))

    # ---------------- L1 / L2 / L3 费米 ----------------
    @testset "L1 费米 β = Inf：世界线消费 == Fock ED 门序列链（Z ≡ 1、n̄；真空 / 占据初态）" begin
        for backend in (:global, :cycle), (f, M, tag) in fermi_spectra, order in (1, 2),
            N in (2, 3), occ in (false, true), εd in (0.3, -0.5)
            cells, links = ed_native_schedule(order, N, 0.4)
            kernel, nd = exact_fermionic_Δt(f; β=Inf, N=N, t=0.4 * N,
                                            gfsolver=IFD.EDToulouseSolver(M; backend))
            @test allfinite(kernel)
            @test isfinite(nd)
            Z, nif = fermi_worldline(kernel, nd, N, links, εd; occupied=occ)
            Zed, ned = fermion_ed_chain(f, M, cells, links, Inf, εd;
                                        ρ0v=(occ ? ComplexF64[0 0; 0 1] : ComplexF64[1 0; 0 0]))
            @test abs(Zed - 1) < 1e-12                        # 参照侧自检（幺正）
            @test abs(Z - 1) < 1e-12
            @test abs(nif - ned) < 1e-11
        end
        for backend in (:global, :cycle), (f, M, tag) in fermi_spectra       # 大有限 β 抽查
            cells, links = ed_native_schedule(2, 2, 0.4)
            kernel, nd = exact_fermionic_Δt(f; β=1.0e6, N=2, t=0.8,
                                            gfsolver=IFD.EDToulouseSolver(M; backend))
            Z, nif = fermi_worldline(kernel, nd, 2, links, 0.3)
            _, ned = fermion_ed_chain(f, M, cells, links, 1.0e6, 0.3)
            @test abs(Z - 1) < 1e-12
            @test abs(nif - ned) < 1e-11
        end
    end

    @testset "L2 费米 大 β：核与 normdelta 收敛到零温值；normdelta 实值" begin
        for backend in (:global, :cycle), (f, M) in ((DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36]), 2),
                                                     (semicircular(1.0), 32), (semicircular(1.0), 64))
            K0, nd0 = exact_fermionic_Δt(f; β=Inf, N=4, t=2.0,
                                         gfsolver=IFD.EDToulouseSolver(M; backend))
            for βv in (20.0, 100.0, 1.0e4, 1.0e6)
                K, nd = exact_fermionic_Δt(f; β=βv, N=4, t=2.0,
                                           gfsolver=IFD.EDToulouseSolver(M; backend))
                @test allfinite(K)
                @test isfinite(nd) && abs(real(nd)) > 0
                @test abs(imag(nd)) <= 1e-13 * abs(real(nd))
                βv == 1.0e6 || continue
                @test blkdev(K, K0) < 1e-12
                @test abs(nd - nd0) < 1e-12 * abs(nd0)
            end
        end
    end

    # L3：独立参照 = 稠密归一化接缝 oracle（realtime_backends.jl 的 _rt_dense_oracle；
    # 装配/求解与生产路径独立，含 256 位审计覆盖）。生产的门序列、热边与对偶层在此共享，
    # 只把「消浴 + 接缝行列式」换成整块稠密求解。
    @testset "L3 费米 零温 / 大 β 核 == 稠密归一化接缝 oracle" begin
        for backend in (:global, :cycle), (f, M, tag) in fermi_spectra, N in (1, 3),
            μv in (0.0, 0.3), βv in (Inf, 1.0e4)
            t = 0.4 * N
            k1, nd1 = exact_fermionic_Δt(f; β=βv, N=N, t=t, μ=μv,
                                         gfsolver=IFD.EDToulouseSolver(M; backend))
            es, ev = IFD._normal_spectral_data(f, μv, IFD.EDToulouseSolver(M))
            u = IFD._gaussian_gate(ev, im * t / N)
            gates = vcat(fill(u, N), fill(Matrix(u'), N))
            n = Matrix{ComplexF64}(Diagonal(IFD.fermidirac.(Float64(βv), es)))
            nbar = Matrix{ComplexF64}(Diagonal(IFD.fermidirac.(Float64(βv), .-es)))
            Hr, zr = _rt_dense_oracle(gates, 1, nbar, n)
            d2, nd2 = IFD._normal_gaussian_dual(Hr, log(abs(zr)), zr / abs(zr), 0.0)
            k2 = IFD._realtime_container(d2, N)
            @test blkdev(k1, k2) < 1e-12
            @test abs(nd1 - nd2) < 1e-12 * max(1.0, abs(nd2))
        end
    end

    # ---------------- L5 / L6 BCS ----------------
    @testset "L5 BCS β = Inf：ED 端到端证书（Z ≡ 1、n̄↑、n̄↓、反常关联；Δ ∈ {0, 实, 复}）+ 大 β" begin
        for backend in (:global, :cycle), (f, M, tag) in bcs_spectra, Δv in (0.0, 0.3, 0.2 + 0.15im),
            order in (1, 2), N in (1, 2), εd in (0.3, -0.5)
            cells, links = ed_native_schedule(order, N, 0.3)
            kern, nd = exact_bcs_Δt(f; β=Inf, N=N, t=0.3 * N, Δ=Δv,
                                    gfsolver=IFD.EDToulouseSolver(M; backend))
            @test kernfinite(kern)
            @test isfinite(nd)
            Z, nu, ndn, a1, a2 = bcs_worldline_particle(kern, nd, N, links, εd)
            εs, Vs = ed_bath_modes(f, IFD.EDToulouseSolver(M))
            _, nue, nde, a1e, a2e = bcs_ed_chain(εs, Vs, Δv, Inf, cells, links, εd)
            @test abs(Z - 1) < 1e-11
            @test abs(nu - nue) < 1e-11
            @test abs(ndn - nde) < 1e-11
            @test abs(a1 - a1e) < 1e-11
            @test abs(a2 - a2e) < 1e-11
        end
        for backend in (:global, :cycle), (f, M, tag) in bcs_spectra, Δv in (0.0, 0.3, 0.2 + 0.15im)
            cells, links = ed_native_schedule(2, 1, 0.3)
            kern, nd = exact_bcs_Δt(f; β=1.0e6, N=1, t=0.3, Δ=Δv,
                                    gfsolver=IFD.EDToulouseSolver(M; backend))
            kern0, nd0 = exact_bcs_Δt(f; β=Inf, N=1, t=0.3, Δ=Δv,
                                      gfsolver=IFD.EDToulouseSolver(M; backend))
            @test kernerr(kern, kern0) < 1e-11
            @test abs(nd - nd0) < 1e-11 * abs(nd0)
            Z, nu, ndn, a1, a2 = bcs_worldline_particle(kern, nd, 1, links, 0.3)
            εs, Vs = ed_bath_modes(f, IFD.EDToulouseSolver(M))
            _, nue, nde, a1e, a2e = bcs_ed_chain(εs, Vs, Δv, 1.0e6, cells, links, 0.3)
            @test abs(Z - 1) < 1e-11
            @test abs(nu - nue) < 1e-11 && abs(ndn - nde) < 1e-11
            @test abs(a1 - a1e) < 1e-11 && abs(a2 - a2e) < 1e-11
        end
    end

    @testset "L6 BCS Δ = 0 锚（β = 50 / 1e6 / Inf）：uu/dd == 费米核、normdelta == 费米²" begin
        for backend in (:global, :cycle), (f, M, tag) in bcs_spectra, β in (50.0, 1.0e6, Inf), N in (1, 3)
            kern, nd = exact_bcs_Δt(f; β=β, N=N, t=0.3 * N, Δ=0.0,
                                    gfsolver=IFD.EDToulouseSolver(M; backend))
            fkern, fnd = exact_fermionic_Δt(f; β=β, N=N, t=0.3 * N,
                                            gfsolver=IFD.EDToulouseSolver(M; backend))
            @test blkdev(kern.uu, fkern) < 1e-12
            @test blkdev(kern.dd, fkern) < 1e-12
            @test maximum(maximum(abs.(branch(kern.ud, b1, b2))) for b1 in (:+, :-), b2 in (:+, :-)) == 0.0
            @test maximum(maximum(abs.(branch(kern.du, b1, b2))) for b1 in (:+, :-), b2 in (:+, :-)) == 0.0
            @test abs(nd - fnd^2) < 1e-11 * max(1.0, abs(fnd^2))
        end
    end

    # ---------------- L8 守卫与统一入口 ----------------
    @testset "L8 守卫（β < 0 / NaN）+ 统一入口吃真空浴对象（两个后端）" begin
        f = semicircular(1.0)
        for backend in (:global, :cycle)
            solver(M) = IFD.EDToulouseSolver(M; backend)
            @test_throws ArgumentError exact_fermionic_Δt(f; β=-1.0, N=2, t=0.6, gfsolver=solver(8))
            @test_throws ArgumentError exact_fermionic_Δt(f; β=NaN, N=2, t=0.6, gfsolver=solver(8))
            @test_throws ArgumentError exact_bcs_Δt(f; β=-1.0, N=2, t=0.6, gfsolver=solver(8))
            @test_throws ArgumentError exact_bcs_Δt(f; β=NaN, N=2, t=0.6, gfsolver=solver(8))
            e = ExactEqualDistantKernel(solver(8))
            vac = fermionicvacuum(f; μ=0.3)
            dvac = discretefermionicvacuum([-0.7, 1.3], [0.2025, 0.36]; μ=0.3)
            bvac = bcsvacuum(f; Δ=0.4)
            @test vac.β == Inf && dvac.β == Inf && bvac.β == Inf
            @test Δt(vac; N=4, t=0.8, scheme=e) == exact_fermionic_Δt(f; β=Inf, N=4, t=0.8, μ=0.3, gfsolver=solver(8))[1]
            @test Δt(dvac; N=4, t=0.8, scheme=e) ==
                  exact_fermionic_Δt(dvac.spectrum; β=Inf, N=4, t=0.8, μ=0.3, gfsolver=solver(8))[1]
            xc = Δt(bvac; N=4, t=0.8, scheme=e)
            yc = exact_bcs_Δt(f; β=Inf, N=4, t=0.8, Δ=0.4, gfsolver=solver(8))[1]
            @test xc.uu == yc.uu && xc.dd == yc.dd && xc.ud == yc.ud && xc.du == yc.du
        end
    end

end
println("低温 / 零温金标准通过 ✓（:global 与 :cycle；费米 L1–L3 + BCS L5–L6 + 守卫 L8）")
