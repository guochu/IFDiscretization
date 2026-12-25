# =============================================================================
# exact/bcs_realtime.jl —— BCS 实时 ExactEqualDistantKernel 金标准（粒子字典）
#
# exact_bcs_Δt（粒子字典，归一化接缝高斯消浴；旧块三对角 Schur 链装配已随
# 2026-12-25 后端收口退役）的包内锚定阶梯：
#
#   T0d 结构化装配 == **独立** Fock 稠密参照（_bcs_physical_ref.jl：Fock cell + Fock 热边
#       + 稠密 B\Cᵀ）：四块 × 四支对 + normdelta 机器精度。
#   T8  ED 端到端证书（冻结核字面放置语义 = GTEMPO AnomalousPairing 四键消费，最锐利）：
#       世界线消费（_worldline.jl）的 Z ≡ 1、n̄↑、n̄↓、⟨d↓d↑⟩、⟨d†↑d†↓⟩ == Fock ED
#       门序列链（4·4^K 维，_bcs_ed_chain.jl）：一般谱 × Δ ∈ {0, 实, 复} × orders {1, 2}
#       × N × ε_d——闭式 cell / 热边 / 结构化 Schur / ν 闭式 / 四块读出一并终裁。
#   T1  Δ=0 退化（全部谱）：uu == dd == exact_fermionic_Δt（谱 ε）逐位；ud/du ≡ 0。
#   T2  normdelta：Δ=0 时 ν = ν_ferm²；V→0 极限 ν → 1（核平凡）。
#   T3  结构：Δ≠0 Pf(G) 非零 / ud,du Δ-连续 / 复 Δ。
#   T4  守卫：μ≠0 / 零谱 / 相干态图表奇异（|c₀|² → 0）/ N < 1 / 离散谱直取。
#   T5  参照自检：退役 raw 收缩闭式（_bcs_raw_reference.jl）== 16 维 Fock ED 轮廓收缩。
#   T6  分派：Δt(BCSBath; scheme=ExactEqualDistantKernel(s)) == 直连 [1] 逐位。
#   T7  Pfaffian 主元交换回归：测试侧 pfaffian（_pfaffian.jl）触发主元交换 == 定义式。
#
# 消费契约 = 冻结核字面放置语义（两味皆物理粒子；见 src/bcs/exact/realtime.jl 头注）。
# 铁律：参照侧（ED 链 / Fock 稠密参照 / raw 参照）禁任何谱恒等式加速；全套件单线程。
# =============================================================================

using Random: MersenneTwister
include(joinpath(@__DIR__, "_bcs_ed_utils.jl"))
include(joinpath(@__DIR__, "_bcs_raw_reference.jl"))

const β = 2.0
const δt_B = 0.3

@testset "BCS 实时 ExactEqualDistantKernel 金标准（粒子字典）" begin

    f1 = bounded(ω -> 0.15, -3.0, 3.0)                        # GL-1（单节点 ε=0）
    f2 = bounded(ω -> 1.0, -1.0, 1.0)                         # GL-2（对称）
    fd = DiracDelta(ω=0.8, α=0.4)                             # 非对称单模
    f3 = DiscreteSpectrum([-1.3, 0.2, 0.8], [0.2025, 0.11, 0.36])   # 三线（含负能量）
    fa = bounded(ω -> exp(-(ω - 0.3)^2 / 0.8), -2.0, 2.0)    # 非对称 GL-3
    Δs = (0.0, 0.3, 0.2 + 0.15im)
    solver(M) = IFD.EDToulouseSolver(M)
    bcs_kernel(f, M, N, Δv; t=N * δt_B) = exact_bcs_Δt(f; β=β, N=N, t=t, Δ=Δv, gfsolver=solver(M))
    blkerr(x, y) = maximum(maximum(abs.(branch(x, b1, b2) - branch(y, b1, b2)))
                           for b1 in (:+, :-), b2 in (:+, :-))
    kernerr(x, y) = max(blkerr(x.uu, y.uu), blkerr(x.dd, y.dd), blkerr(x.ud, y.ud), blkerr(x.du, y.du))
    spectra = [(f1, 1), (f2, 2), (fd, 1), (f3, 3), (fa, 3)]

    # ---- T0d 结构化装配 == 独立 Fock 稠密参照 ----
    @testset "T0d exact_bcs_Δt == 独立 Fock 稠密参照（四块 + normdelta）" begin
        for (f, M) in spectra, Δv in Δs, N in (1, 2, 3)
            εs, Vs = ed_bath_modes(f, solver(M))
            kern, nd = bcs_kernel(f, M, N, Δv)
            rk, rnd, _, _ = bcs_chain_dense_ref(εs, Vs, Δv, β, N, δt_B)
            @test kernerr(kern, rk) < 1e-11
            @test abs(nd - rnd) < 1e-11 * max(1.0, abs(rnd))
        end
    end

    # ---- N3 Keldysh 嵌入层单独钉（2026-12-04 statistics-parameter plan §4.3）----
    # 容器块 = Keldysh 内嵌形：branch == _keldysh × 均匀形切片；均匀参照 =
    # 独立 Fock 稠密参照的 pre-embed 块（return_uniform）。
    @testset "N3 Keldysh 嵌入层：branch == _keldysh × 均匀形切片（四味块 × 四支对）" begin
        for (f, M) in spectra, Δv in Δs, N in (1, 2, 3)
            εs, Vs = ed_bath_modes(f, solver(M))
            kern, nd = bcs_kernel(f, M, N, Δv)
            rk, rnd, _, _, unif = bcs_chain_dense_ref(εs, Vs, Δv, β, N, δt_B;
                                                      return_uniform=true)
            for (name, blk) in ((:uu, kern.uu), (:dd, kern.dd), (:ud, kern.ud), (:du, kern.du))
                for b1 in (:+, :-), b2 in (:+, :-)
                    # 裸核契约（2026-11-28）：uu/dd 同支等时对角 +1 在容器化后补加
                    #（ud/du 反常键无吸收）——期望值 = Keldysh 内嵌 + barefix
                    expected = IFD._keldysh(b1, b2) .* unif[name][(b1, b2)]
                    if (name === :uu || name === :dd) && b1 === b2
                        expected += Matrix{ComplexF64}(I, N, N)
                    end
                    @test IFD.branch(blk; b1=b1, b2=b2) ≈ expected atol=1e-11
                    # 参照容器自身同式（均匀 → 内嵌 + barefix 的恒等式，参照侧自检）
                    expected_rk = IFD._keldysh(b1, b2) .* unif[name][(b1, b2)]
                    if (name === :uu || name === :dd) && b1 === b2
                        expected_rk += Matrix{ComplexF64}(I, N, N)
                    end
                    @test IFD.branch(getproperty(rk, name); b1=b1, b2=b2) == expected_rk
                end
            end
        end
    end

    # ---- T8 ED 端到端证书（冻结核字面放置语义）：世界线消费 == Fock ED 门序列链 ----
    @testset "T8 ED 端到端证书（冻结核字面放置语义）：Z≡1、n̄↑、n̄↓、反常关联 == ED" begin
        for (f, M) in spectra, Δv in Δs, order in (1, 2), N in (1, 2, 3), εd in (0.3, -0.5, 0.8)
            cells, links = ed_native_schedule(order, N, δt_B)
            kern, nd = bcs_kernel(f, M, N, Δv)
            Z, nu, ndn, a1, a2 = bcs_worldline_particle(kern, nd, N, links, εd)
            εs, Vs = ed_bath_modes(f, solver(M))
            _, nue, nde, a1e, a2e = bcs_ed_chain(εs, Vs, Δv, β, cells, links, εd)
            @test abs(Z - 1) < 1e-11
            @test abs(nu - nue) < 1e-11
            @test abs(ndn - nde) < 1e-11
            @test abs(a1 - a1e) < 1e-11
            @test abs(a2 - a2e) < 1e-11
        end
    end

    # ---- T1 Δ=0 退化（全部谱）：uu == dd == 费米核逐位、ud/du ≡ 0 ----
    @testset "T1 Δ=0 退化：uu == dd == 费米核（谱 ε）逐位、ud/du ≡ 0" begin
        for (f, M) in spectra, N in (1, 2, 4)
            kern, nd = bcs_kernel(f, M, N, 0.0)
            fkern, fnd = exact_fermionic_Δt(f; β=β, N=N, t=N * δt_B, μ=0, gfsolver=solver(M))
            @test blkerr(kern.uu, fkern) < 1e-12
            @test blkerr(kern.dd, fkern) < 1e-12
            @test maximum(maximum(abs.(branch(kern.ud, b1, b2))) for b1 in (:+, :-), b2 in (:+, :-)) == 0.0
            @test maximum(maximum(abs.(branch(kern.du, b1, b2))) for b1 in (:+, :-), b2 in (:+, :-)) == 0.0
            @test abs(nd - fnd^2) < 1e-11 * max(1.0, abs(fnd^2))     # T2：normdelta = 费米²
        end
    end

    # ---- T2 normdelta：V→0 极限 ν → 1（核平凡；Δ≠0、cell 真空振幅 ≠ 1） ----
    @testset "T2 normdelta：V→0 极限 ν → 1（Δ≠0）" begin
        for N in (1, 3), Δv in (0.3, 0.2 + 0.15im)
            f = DiracDelta(ω=0.8, α=1e-6)
            εs, Vs = ed_bath_modes(f, solver(1))
            kern, nd = bcs_kernel(f, 1, N, Δv)
            _, rnd, G, _ = bcs_chain_dense_ref(εs, Vs, Δv, β, N, δt_B)
            @test abs(nd - rnd) < 1e-11 * max(1.0, abs(rnd))
            ν = rnd / pf_std(G)
            @test abs(ν - 1) < 1e-6
        end
    end

    # ---- T3 结构：Δ≠0 Pf 非零 / Δ-连续 / 复 Δ ----
    @testset "T3 结构：Pf 非零、Δ-连续、复 Δ" begin
        for Δv in (0.3, 0.2 + 0.15im)
            kern, nd = bcs_kernel(fd, 2, 3, Δv; t=0.6)
            @test abs(nd) > 1e-12
            @test all(isfinite, branch(kern.uu, :+, :+))
            @test all(isfinite, branch(kern.ud, :+, :-))
            @test all(isfinite, branch(kern.du, :-, :+))
            @test all(isfinite, branch(kern.dd, :-, :-))
        end
        kern1, _ = bcs_kernel(fd, 2, 3, 0.3; t=0.6)
        kern2, _ = bcs_kernel(fd, 2, 3, 0.3 + 1e-7; t=0.6)
        @test blkerr(kern1.ud, kern2.ud) < 1e-5
        @test blkerr(kern1.du, kern2.du) < 1e-5
        # 小 Δ 下反常交叉块幅度随 Δ 缩（连续归零的粗界）
        kern3, _ = bcs_kernel(fd, 2, 3, 0.001; t=0.6)
        @test maximum(abs.(branch(kern3.ud, :+, :+))) < 0.05
        # 容器腿基 = 胞号 c = 1..N（2026-11-30 去零占位：块是 N×N，没有置零的首行首列——此前断言
        # 「点 1 置零」）。单模浴的四块在全部分支对上稠密无零（9/9 非零）⟹ 首行 / 首列不再恒零。
        # 裸核 +1（抵消 Schur 装配隐含的 −1，对角不 ≈ 1）是否落在首胞由端到端证书 T8（Z≡1）与
        # T0d（对独立 Fock 稠密参照）钉住，不在此处按数值判
        for blk in (kern1.uu, kern1.dd, kern1.ud, kern1.du), b1 in (:+, :-), b2 in (:+, :-)
            Bk = branch(blk, b1, b2)
            @test size(Bk) == (3, 3)
            @test all(!iszero, Bk)
        end
    end

    # ---- T4 守卫：μ≠0 / 零谱 / N < 1 / 离散谱直取 ----
    @testset "T4 守卫" begin
        @test_throws ArgumentError exact_bcs_Δt(f1; β=β, N=2, t=0.6, Δ=0.3, μ=0.5,
                                                gfsolver=solver(2))
        @test_throws ArgumentError exact_bcs_Δt(bounded(ω -> 0.0, -1.0, 1.0); β=β, N=2,
                                                t=0.6, Δ=0.3, gfsolver=solver(4))
        @test_throws ArgumentError exact_bcs_Δt(f1; β=β, N=0, t=0.6, Δ=0.3, gfsolver=solver(2))
        # 离散谱直取（不抛 GL 求积错误）
        kern, nd = exact_bcs_Δt(DiracDelta(ω=0.5, α=0.3); β=β, N=2, t=0.6, Δ=0.3,
                                gfsolver=solver(8))
        @test abs(nd) > 1e-12
    end

    # ---- T5 参照自检：退役 raw 收缩闭式 == 16 维 Fock ED（参照面自证） ----
    @testset "T5 raw 参照自检：raw 闭式 == Fock ED（1 模，实/复 Δ）" begin
        Wb = 3.0
        fr = bounded(ω -> 0.15, -Wb, Wb)
        edmake = bcs_ed_factory(fr, β)
        N, t = 3, 0.6
        for Δv in (0.3, 0.2 + 0.15im)
            ed, opH, ρ = edmake(Δv; Nt=N, t=t, Nτ=1)
            ex = raw_reference_bcs_Δt(fr; β=β, N=N, t=t, Δ=Δv, gfsolver=solver(1))
            worst = 0.0
            for (blk, p, q) in bcs_blocks(ex), b1 in (:+, :-), b2 in (:+, :-)
                B = branch(blk, b1, b2)
                for i in 0:N, j in 0:N
                    worst = max(worst, abs(B[i+1, j+1] - ed((b1, i), (b2, j), p, q)))
                end
            end
            @test worst < 1e-12
        end
    end

    # ---- T6 分派：统一入口 == 直连 [1] 逐位 ----
    @testset "T6 分派：Δt(BCSBath; scheme=Exact) == 直连" begin
        bC = BCSBath(f2, β=β, μ=0.0, Δ=0.4)
        e = ExactEqualDistantKernel(solver(8))
        x = Δt(bC, N=3, t=0.6, scheme=e)
        y = exact_bcs_Δt(f2; β=β, N=3, t=0.6, Δ=0.4, gfsolver=solver(8))
        @test x isa BCSCorrelationFunction{ExactRealCorrelationFunction{Fermion}}
        @test x.uu == y[1].uu && x.dd == y[1].dd && x.ud == y[1].ud && x.du == y[1].du
        # QuAPI 分派不受影响
        q = Δt(bC, N=3, t=0.6)
        @test q isa BCSCorrelationFunction
    end

    # ---- T7 Pfaffian 主元交换回归（2026-11-25 修复：列交换空操作 + 无符号追踪；
#      2026-12-25 起被测对象 = 测试侧 pfaffian（test/exact/_pfaffian.jl）） ----
    @testset "T7 Pfaffian 主元交换回归：触发交换 == 定义式" begin
        pf_ref(A::Matrix{ComplexF64}) = begin          # 定义式（首行展开）
            n = size(A, 1)
            n == 0 && return one(ComplexF64)
            sum((-1.0)^j * A[1, j] * pf_ref(A[[i for i in 2:n if i != j], [i for i in 2:n if i != j]])
                for j in 2:n)
        end
        sign_of(n) = (-1.0)^(n ÷ 2)                     # 包内约定 = (−1)^{n/2}·Pf
        A4 = zeros(ComplexF64, 4, 4)                    # A[2,1] = 0 ⟹ 首步即触发交换
        A4[3, 1] = 1; A4[4, 2] = 2; A4[4, 3] = 3
        A4 = A4 - transpose(A4)
        @test pfaffian(A4) ≈ sign_of(4) * pf_ref(A4) atol=1e-14
        @test pf_ref(A4) ≈ -2 atol=1e-14
        for n in (6, 8, 10), trial in 1:8
            R = randn(ComplexF64, n, n); A = R - transpose(R)
            A[2, 1] = 0; A[1, 2] = 0                     # 人造零主元
            A[n, n-1] = 0; A[n-1, n] = 0
            @test pfaffian(A) ≈ sign_of(n) * pf_ref(A) atol=1e-10 * (1 + abs(pf_ref(A)))
        end
    end

end
println("BCS 实时金标准通过 ✓（T0d 独立 Fock 稠密参照 + T8 ED 端到端证书（冻结核字面放置语义）+ T1 Δ=0 退化 + T2 ν 锚 + T3/T4 结构守卫 + T5 raw 参照自检 + T6 分派 + T7 Pfaffian 回归）")
