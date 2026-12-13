# =============================================================================
# exact/lowtemp_realtime.jl —— 严格核的低温 / 零温金标准（2026-12-12 热边配平）
#
# 2026-12-12 之前两条实轴严格核的热边用未归一的 Gibbs 权重 e^{−βε}：
#   · β = Inf（零温浴 FermionicVacuum / BCSVacuum）且有占据模 ⟹ LAPACK 抛
#     `matrix contains Infs or NaNs`（全空的真空浴可以用——R = 0）；
#   · 有限 β 下配分比的相对误差随 β 近似指数增长（半满连续谱 GL-64 实测 β = 20 时
#     1e-13–1e-11、β = 30 时 1e-9–1e-7，β ≈ 35 溢出成 NaN；BCS 的 Z_B = ∏(1+r)² 在
#     β·Σ_{ε<0}|ε| ≳ 355 溢出，Δ = 0 的占据对上角块 e^{|βε|} 在 β|ε| ≳ 709 为 Inf）。
# 修复 = 热边配平：`_formb_chain_schur_batched(; edge_scale)`、`exact_fermionic_Δt` 的占据数
# 写法 + `_fermion_partition_ratio`、`exact_bcs_Δt` 的 `_bcs_pair_edge`。本文件钉：
#   L0  例程层：edge_scale = 全 1 + 原始 R ≡ 旧路径（逐位）；配平模式 == 整块稠密 LU（含零缩放）
#   L1  费米 β = Inf：世界线消费 == Fock ED 门序列链（Z ≡ 1、n̄；真空 / 占据初态）
#   L2  费米 大 β：核与 normdelta 收敛到零温值；normdelta 实值
#   L3  费米 零温 / 大 β 核 == 稠密整块 LU 参照（不分子块的独立求解路径；配平矩阵直接物化）
#   L4  配分比 `_fermion_partition_ratio`：对高精度 BigFloat 的原式（位宽随 β·max|ε| 调）与 T = 0 解析极限
#   L5  BCS β = Inf：ED 端到端证书（bcs_realtime.jl T8 同款；Δ ∈ {0, 实, 复}）+ 大 β
#   L6  BCS Δ = 0 锚（β = Inf / 大 β）：uu/dd == 费米核、normdelta == 费米²
#   L7  BCS 热边条目 `_bcs_pair_edge`：与 `_bcs_pair_gibbs`（T0 对 Fock 验证）同一组比值；
#       β = Inf = 偶宇称基态投影子
#   L8  守卫（β < 0 / NaN、edge_scale 长度与几何）+ 统一入口吃真空浴对象
# 参照机器沿用：_worldline.jl、_fermion_ed_chain.jl、_bcs_ed_chain.jl（β = Inf 时基态权重 = 1）。
# 铁律同 bcs_realtime.jl：参照侧不做谱恒等式加速；全套件单线程。
# 谱的 GL 节点数一律取偶数（半圆 μ = 0 上没有恰在费米面的节点）；ε = 0 的情形由 GL-1 单节点谱覆盖。
# =============================================================================
using Random: MersenneTwister

@testset "低温 / 零温：热边配平（费米 + BCS 实时严格核，β = Inf 与大 β）" begin

    solver(M) = IFD.EDToulouseSolver(M)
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

    # ---------------- L0 例程层 ----------------
    @testset "L0 例程层：edge_scale = 全 1 ≡ 旧路径（逐位）；配平模式 == 整块 LU（含零缩放）" begin
        rng = MersenneTwister(20261212)
        for (Q, nb, m) in ((3, 1, 2), (5, 2, 4), (7, 3, 6)), trial in 1:2
            nb4 = 2nb
            asym() = (Mx = randn(rng, ComplexF64, nb4, nb4); Mx - transpose(Mx))
            D0 = [begin
                      Dq = asym()
                      for i in 1:nb
                          Dq[i, nb+i] -= 4; Dq[nb+i, i] += 4       # 测度主导
                      end
                      Dq
                  end for _ in 1:Q]
            ℓ0 = [randn(rng, ComplexF64, nb, nb) .* 0.3 for _ in 1:Q]
            R = randn(rng, ComplexF64, nb, nb) .* 0.2
            rws = collect(1:nb)
            cls = collect((Q - 1) * nb4 + nb + 1:Q * nb4)
            Ct = randn(rng, ComplexF64, nb4 * Q, m)
            Xa, la = IFD._formb_chain_schur(deepcopy(D0), deepcopy(ℓ0), R, rws, cls, Ct)
            Xb, lb = IFD._formb_chain_schur(deepcopy(D0), deepcopy(ℓ0), R, rws, cls, Ct; edge_scale=ones(nb))
            @test Xa == Xb                                  # 全 1 缩放 = 旧路径，逐位
            @test la == lb
            # 整块参照：T（满测度，这里是 −4 + 随机反对称部分）+ 角块 R；配平只给热边腿上的测度条目
            # 加 (1 − s_k)（生产里测度恰为 −1，等价于 −1 → −s_k）
            B = zeros(ComplexF64, nb4 * Q, nb4 * Q)
            for q in 1:Q, i in 1:nb4, j in 1:nb4
                B[(q-1)*nb4+i, (q-1)*nb4+j] = D0[q][i, j]
            end
            for q in 2:Q
                Lq = [zeros(ComplexF64, nb, nb) ℓ0[q]; zeros(ComplexF64, nb, nb4)]   # (out,in) 象限
                B[(q-1)*nb4+1:q*nb4, (q-2)*nb4+1:(q-1)*nb4] .= Lq
                B[(q-2)*nb4+1:(q-1)*nb4, (q-1)*nb4+1:q*nb4] .= -transpose(Lq)
            end
            for a in 1:nb, b in 1:nb
                B[rws[a], cls[b]] += R[a, b]; B[cls[b], rws[a]] -= R[a, b]
            end
            s = trial == 1 ? ones(nb) : vcat(0.0, rand(rng, nb - 1))    # 含 0 = T = 0 的占据模
            σ = 1 .- s
            for k in 1:nb
                B[k, nb+k] += σ[k]; B[nb+k, k] -= σ[k]                   # 首块 (a_k, i1_k)：测度 + (1 − s_k)
                B[cls[k], cls[k]-nb] -= σ[k]; B[cls[k]-nb, cls[k]] += σ[k]   # 末块 (oQ_k, b_k)
            end
            cond(B) < 1e13 || continue
            Xc, lc = IFD._formb_chain_schur(deepcopy(D0), deepcopy(ℓ0), R, rws, cls, Ct; edge_scale=s)
            @test maximum(abs.(B * Xc - Ct)) < 1e-10 * max(1.0, maximum(abs, Ct))
            @test abs(lc - logabsdet(B)[1]) < 1e-10
        end
    end

    # ---------------- L1 / L2 / L3 / L4 费米 ----------------
    @testset "L1 费米 β = Inf：世界线消费 == Fock ED 门序列链（Z ≡ 1、n̄；真空 / 占据初态）" begin
        for (f, M, tag) in fermi_spectra, order in (1, 2), N in (2, 3), occ in (false, true), εd in (0.3, -0.5)
            cells, links = ed_native_schedule(order, N, 0.4)
            kernel, nd = exact_fermionic_Δt(f; β=Inf, N=N, t=0.4 * N, gfsolver=solver(M))
            @test allfinite(kernel)
            @test isfinite(nd)
            Z, nif = fermi_worldline(kernel, nd, N, links, εd; occupied=occ)
            Zed, ned = fermion_ed_chain(f, M, cells, links, Inf, εd;
                                        ρ0v=(occ ? ComplexF64[0 0; 0 1] : ComplexF64[1 0; 0 0]))
            @test abs(Zed - 1) < 1e-12                        # 参照侧自检（幺正）
            @test abs(Z - 1) < 1e-12
            @test abs(nif - ned) < 1e-11
        end
        for (f, M, tag) in fermi_spectra                       # 大有限 β 抽查
            cells, links = ed_native_schedule(2, 2, 0.4)
            kernel, nd = exact_fermionic_Δt(f; β=1.0e6, N=2, t=0.8, gfsolver=solver(M))
            Z, nif = fermi_worldline(kernel, nd, 2, links, 0.3)
            _, ned = fermion_ed_chain(f, M, cells, links, 1.0e6, 0.3)
            @test abs(Z - 1) < 1e-12
            @test abs(nif - ned) < 1e-11
        end
    end

    @testset "L2 费米 大 β：核与 normdelta 收敛到零温值；normdelta 实值" begin
        for (f, M) in ((DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36]), 2), (semicircular(1.0), 32),
                       (semicircular(1.0), 64))
            K0, nd0 = exact_fermionic_Δt(f; β=Inf, N=4, t=2.0, gfsolver=solver(M))
            for βv in (20.0, 100.0, 1.0e4, 1.0e6)
                K, nd = exact_fermionic_Δt(f; β=βv, N=4, t=2.0, gfsolver=solver(M))
                @test allfinite(K)
                @test isfinite(nd) && abs(real(nd)) > 0
                @test abs(imag(nd)) <= 1e-13 * abs(real(nd))
                βv == 1.0e6 || continue
                @test blkdev(K, K0) < 1e-12
                @test abs(nd - nd0) < 1e-12 * abs(nd0)
            end
        end
    end

    @testset "L3 费米 零温 / 大 β 核 == 稠密整块 LU 参照（不分子块）" begin
        for (f, M, tag) in fermi_spectra, N in (1, 3), μv in (0.0, 0.3), βv in (Inf, 1.0e4)
            t = 0.4 * N
            k1, nd1 = exact_fermionic_Δt(f; β=βv, N=N, t=t, μ=μv, gfsolver=solver(M))
            k2, nd2 = _exrt_formb_kernel_dense(f; β=βv, N=N, t=t, μ=μv, gfsolver=solver(M), balanced=true)
            @test blkdev(k1, k2) < 1e-12
            @test abs(nd1 - nd2) < 1e-12 * max(1.0, abs(nd2))
        end
    end

    @testset "L4 配分比 _fermion_partition_ratio：对高精度原式与 T = 0 解析极限" begin
        # 参照 = 原式 det(I + B·R·B†)/det(I + R) 的高精度求值（_exrt_ν_big，位宽 256 + 1.5·β·max|ε|）。
        # 固定 256 位不够：未配平写法的抵消误差 ∝ 2^{−p}·e^{β·max|ε|}，β = 200、max|ε| = 1 时 256 位实测
        # 给出 −2.75e7（真值 0.82）——这也是旧 Float64 写法在低温下失效的同一个机制。
        for (f, M) in ((DiracDelta(ω=-0.7, α=0.25), 1), (DiscreteSpectrum([-0.7, 1.3], [0.2025, 0.36]), 2),
                       (semicircular(1.0), 64)),
            N in (1, 4), μv in (0.0, 0.3)
            Es, Vsq, wΓ = IFD._quad_nodes(f, μv, M)
            keep = wΓ .> 0
            εs, Vs = Es[keep], Vsq[keep]
            K = length(εs)
            h = zeros(ComplexF64, K + 1, K + 1)
            for k in 1:K
                h[1, k+1] = conj(Vs[k]); h[k+1, 1] = Vs[k]; h[k+1, k+1] = εs[k]
            end
            U = exp(-1im * (2.0 / N) .* h)
            Bprod = Matrix{ComplexF64}(I, K, K)
            for c in 1:N
                Bprod = U[2:end, 2:end] * Bprod            # 链乘序 = cells 升序左乘（与 src 同）
            end
            for βv in (2.0, 20.0, 50.0, 200.0)
                νref = _exrt_ν_big(Bprod, εs, βv)
                @test νref > 0
                @test abs(IFD._fermion_partition_ratio(Bprod, εs, βv) - νref) ≤ 1e-13 * νref
            end
            occ = findall(<(0), εs)                         # T = 0：占据模上的 B†B 子块
            ν0 = isempty(occ) ? 1.0 : real(det((Bprod' * Bprod)[occ, occ]))
            @test abs(IFD._fermion_partition_ratio(Bprod, εs, Inf) - ν0) ≤ 1e-13 * ν0
            gap = minimum(abs, εs)                          # 大 β：配平形收敛到零温解析值（差 ∝ e^{−β·gap}）
            @test abs(IFD._fermion_partition_ratio(Bprod, εs, 1.0e4) - ν0) ≤ 1e-13 + 100 * K * exp(-1.0e4 * gap)
        end
    end

    # ---------------- L5 / L6 / L7 BCS ----------------
    @testset "L5 BCS β = Inf：ED 端到端证书（Z ≡ 1、n̄↑、n̄↓、反常关联；Δ ∈ {0, 实, 复}）+ 大 β" begin
        for (f, M, tag) in bcs_spectra, Δv in (0.0, 0.3, 0.2 + 0.15im), order in (1, 2), N in (1, 2), εd in (0.3, -0.5)
            cells, links = ed_native_schedule(order, N, 0.3)
            kern, nd = exact_bcs_Δt(f; β=Inf, N=N, t=0.3 * N, Δ=Δv, gfsolver=solver(M))
            @test kernfinite(kern)
            @test isfinite(nd)
            Z, nu, ndn, a1, a2 = bcs_worldline_particle(kern, nd, N, links, εd)
            εs, Vs = ed_bath_modes(f, solver(M))
            _, nue, nde, a1e, a2e = bcs_ed_chain(εs, Vs, Δv, Inf, cells, links, εd)
            @test abs(Z - 1) < 1e-11
            @test abs(nu - nue) < 1e-11
            @test abs(ndn - nde) < 1e-11
            @test abs(a1 - a1e) < 1e-11
            @test abs(a2 - a2e) < 1e-11
        end
        for (f, M, tag) in bcs_spectra, Δv in (0.0, 0.3, 0.2 + 0.15im)
            cells, links = ed_native_schedule(2, 1, 0.3)
            kern, nd = exact_bcs_Δt(f; β=1.0e6, N=1, t=0.3, Δ=Δv, gfsolver=solver(M))
            kern0, nd0 = exact_bcs_Δt(f; β=Inf, N=1, t=0.3, Δ=Δv, gfsolver=solver(M))
            @test kernerr(kern, kern0) < 1e-11
            @test abs(nd - nd0) < 1e-11 * abs(nd0)
            Z, nu, ndn, a1, a2 = bcs_worldline_particle(kern, nd, 1, links, 0.3)
            εs, Vs = ed_bath_modes(f, solver(M))
            _, nue, nde, a1e, a2e = bcs_ed_chain(εs, Vs, Δv, 1.0e6, cells, links, 0.3)
            @test abs(Z - 1) < 1e-11
            @test abs(nu - nue) < 1e-11 && abs(ndn - nde) < 1e-11
            @test abs(a1 - a1e) < 1e-11 && abs(a2 - a2e) < 1e-11
        end
    end

    @testset "L6 BCS Δ = 0 锚（β = 50 / 1e6 / Inf）：uu/dd == 费米核、normdelta == 费米²" begin
        for (f, M, tag) in bcs_spectra, β in (50.0, 1.0e6, Inf), N in (1, 3)
            kern, nd = exact_bcs_Δt(f; β=β, N=N, t=0.3 * N, Δ=0.0, gfsolver=solver(M))
            fkern, fnd = exact_fermionic_Δt(f; β=β, N=N, t=0.3 * N, gfsolver=solver(M))
            @test blkdev(kern.uu, fkern) < 1e-12
            @test blkdev(kern.dd, fkern) < 1e-12
            @test maximum(maximum(abs.(branch(kern.ud, b1, b2))) for b1 in (:+, :-), b2 in (:+, :-)) == 0.0
            @test maximum(maximum(abs.(branch(kern.du, b1, b2))) for b1 in (:+, :-), b2 in (:+, :-)) == 0.0
            @test abs(nd - fnd^2) < 1e-11 * max(1.0, abs(fnd^2))
        end
    end

    @testset "L7 BCS 热边条目 _bcs_pair_edge：与 _bcs_pair_gibbs 同一组比值；β = Inf = 基态投影子" begin
        for ε in (-1.3, -0.2, 0.0, 0.8), Δv in (0.3, 0.2 + 0.15im, 0.0), βv in (0.5, 2.0, 8.0, 40.0)
            g = IFD._bcs_pair_gibbs(ε, Δv, βv)                 # 未配平写法（T0 对 Fock 矩阵指数验证）
            a = real(g[1, 1])
            N = a + g[2, 2] + abs(g[4, 1])
            e = IFD._bcs_pair_edge(ε, Δv, βv)
            tol = 1e-13 * max(a, real(g[2, 2]), abs(g[4, 1]), abs(g[1, 4]))
            @test abs(e.s2 * N - a) ≤ tol                       # 配平 = 同一组权重除以 N
            @test abs(e.corner * N - g[2, 2]) ≤ tol
            @test abs(e.vout * N - g[4, 1]) ≤ tol
            @test abs(e.win * N + g[1, 4]) ≤ tol
            @test e.f ≈ N^2 / (a * real(tr(g))) rtol=1e-12
        end
        for ε in (-1.3, -0.2, 0.0, 0.8), Δv in (0.3, 0.2 + 0.15im)
            E = sqrt(ε^2 + abs2(Δv))
            T = ComplexF64[-ε conj(Δv); Δv ε] ./ E
            Pm = (Matrix{ComplexF64}(I, 2, 2) .- T) ./ 2         # 偶宇称基态投影子（能量 ε − E）
            N0 = real(Pm[1, 1]) + abs(Pm[2, 1])
            e0 = IFD._bcs_pair_edge(ε, Δv, Inf)
            @test all(isfinite, (e0.s2, real(e0.corner), imag(e0.corner), abs(e0.vout), abs(e0.win), e0.f))
            @test e0.s2 ≈ real(Pm[1, 1]) / N0 rtol=1e-13      # 参照侧 (1 + ε/E)/2 在 ε < 0 处有 ~1e-15 的相对舍入
            @test e0.corner == 0                                 # 奇态权重 e^{−βE} → 0
            @test e0.vout ≈ Pm[2, 1] / N0 rtol=1e-13
            @test e0.win ≈ -Pm[1, 2] / N0 rtol=1e-13
            @test e0.f ≈ N0^2 / real(Pm[1, 1]) rtol=1e-13        # Z = P₋[1,1] + P₋[2,2] = 1
        end
        for ε in (-1.3, 0.0, 0.8)                                # Δ = 0：两个独立费米模
            e0 = IFD._bcs_pair_edge(ε, 0.0, Inf)
            @test e0.s2 == fermidirac(Inf, -ε)
            @test e0.corner == fermidirac(Inf, ε)
            @test e0.vout == 0 && e0.win == 0 && e0.f == 1
        end
    end

    # ---------------- L8 守卫与统一入口 ----------------
    @testset "L8 守卫（β < 0 / NaN、edge_scale）+ 统一入口吃真空浴对象" begin
        f = semicircular(1.0)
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
        # 例程层守卫
        Q, nb = 3, 2
        nb4 = 2nb
        D = [zeros(ComplexF64, nb4, nb4) for _ in 1:Q]
        ℓ = [zeros(ComplexF64, nb, nb) for _ in 1:Q]
        for q in 1:Q, m in 1:nb
            IFD._formb_put!(D[q], m, nb + m, -1.0)
        end
        R = zeros(ComplexF64, nb, nb)
        Ct = zeros(ComplexF64, nb4 * Q, 2)
        rws = collect(1:nb)
        cls = collect((Q - 1) * nb4 + nb + 1:Q * nb4)
        @test_throws ArgumentError IFD._formb_chain_schur(D, ℓ, R, rws, cls, Ct; edge_scale=ones(nb + 1))
        @test_throws ArgumentError IFD._formb_chain_schur(D, ℓ, R, rws, cls, Ct; edge_scale=[-0.1, 1.0])
        @test_throws ArgumentError IFD._formb_chain_schur(D, ℓ, R, rws .+ 1, cls, Ct; edge_scale=ones(nb))
        X0, _ = IFD._formb_chain_schur(D, ℓ, R, rws, cls, Ct)          # R = 0（全空真空浴）：两种模式同值
        X1, _ = IFD._formb_chain_schur(D, ℓ, R, rws, cls, Ct; edge_scale=ones(nb))
        @test X0 == X1
    end

end
println("低温 / 零温金标准通过 ✓（热边配平：β = Inf 含占据模 + 大 β；费米 L0–L4 + BCS L5–L7 + 守卫 L8）")
