# =============================================================================
# test/api/particles.jl —— 容器统计参数 P 的契约钉（N1，2026-12-04
# statistics-parameter plan §4.3）
#
# 覆盖：particletype 全入口（九个装配入口 + 严格核两个 + fermion_Δiw_to_Δτ）、
# 算术保 P、跨统计相加 MethodError、不带 P 构造的明确报错、BCS 构造器收
# 玻色块抛错、腿指标访问器统计错配 MethodError（与 runtests.jl 基础设施互补）。
# =============================================================================

@testset "particletype：九个装配入口 + 严格核 + fermion_Δiw_to_Δτ" begin
	β = 2.0
	f = semicircular()
	fb = bounded(ω -> exp(-ω), 0.5, 3.0)

	@test particletype(typeof(fermionic_Δτ(f, β=β, N=4))) == Fermion
	@test particletype(typeof(fermionic_Δt(f, β=β, N=4, t=1.0))) == Fermion
	@test particletype(typeof(fermionic_Δm(f, β=β, t=1.0, Nt=3, Nτ=4))) == Fermion
	@test particletype(typeof(bosonic_Δτ(fb, β=β, N=4))) == Boson
	@test particletype(typeof(bosonic_Δt(fb, β=β, N=4, t=1.0))) == Boson
	@test particletype(typeof(bosonic_Δm(fb, β=β, t=1.0, Nt=3, Nτ=4))) == Boson
	@test particletype(typeof(bcs_Δτ(f, β=β, N=4, Δ=0.3))) == Fermion
	@test particletype(typeof(bcs_Δt(f, β=β, N=4, t=1.0, Δ=0.3))) == Fermion
	@test particletype(typeof(bcs_Δm(f, β=β, t=1.0, Nt=3, Nτ=4, Δ=0.3))) == Fermion

	ek, _ = exact_fermionic_Δt(f, β=β, N=3, t=0.6, gfsolver=EDToulouseSolver(8))
	@test ek isa ExactRealCorrelationFunction{Fermion}
	@test particletype(typeof(ek)) == Fermion
	bk, _ = exact_bcs_Δt(f, β=β, N=3, t=0.6, Δ=0.3, gfsolver=EDToulouseSolver(8))
	@test particletype(typeof(bk)) == Fermion
	@test bk.uu isa ExactRealCorrelationFunction{Fermion}

	Δiw = [1.0 / (im * ω) for ω in IFD.ifrequencies(β, 4)]
	@test particletype(typeof(fermion_Δiw_to_Δτ(Δiw, β=β, N=4))) == Fermion
end

@testset "算术保 P；跨统计相加 MethodError；不带 P 构造有明确报错" begin
	β = 2.0
	f = semicircular()
	fb = bounded(ω -> exp(-ω), 0.5, 3.0)
	x = fermionic_Δτ(f, β=β, N=4)
	y = bosonic_Δτ(fb, β=β, N=4)

	# 算术重建同 P 同存储型
	@test (-x) isa typeof(x) && (x + x) isa typeof(x) && transpose(x) isa typeof(x)
	rt = fermionic_Δt(f, β=β, N=4, t=1.0)
	@test (-rt) isa typeof(rt) && (rt + rt) isa typeof(rt) && transpose(rt) isa typeof(rt)
	mt = fermionic_Δm(f, β=β, t=1.0, Nt=3, Nτ=4)
	@test (-mt) isa typeof(mt) && (mt + mt) isa typeof(mt) && transpose(mt) isa typeof(mt)
	rtb = bosonic_Δt(fb, β=β, N=4, t=1.0)
	@test (-rtb) isa typeof(rtb) && (rtb + rtb) isa typeof(rtb)

	# 跨统计相加 = MethodError（现在会静默算出无统计含义的和）
	@test_throws MethodError x + y
	@test_throws MethodError rt + rtb

	# 不带 P 的构造：明确报错（P 无法从数据推断）
	@test_throws ArgumentError ImagCorrelationFunction(x.data)
	@test_throws ArgumentError RealCorrelationFunction(branch(rt, :+, :-), branch(rt, :-, :+))
	@test_throws ArgumentError ExactRealCorrelationFunction(zeros(ComplexF64, 2, 2),
	                                                        zeros(ComplexF64, 2, 2),
	                                                        zeros(ComplexF64, 2, 2),
	                                                        zeros(ComplexF64, 2, 2))
	# BCS 构造器收玻色块 = 抛错（D3 单参数：C<:AbstractCorrelationFunction{Fermion}）
	# 关键字式 = kwarg 类型注解 TypeError；位置式 = 参数约束 MethodError
	@test_throws TypeError BCSCorrelationFunction(uu=y, ud=y, du=y, dd=y)
	@test_throws MethodError BCSCorrelationFunction(y, y, y, y)
end

@testset "腿指标访问器的统计错配 = MethodError" begin
	β = 2.0
	f = semicircular()
	fb = bounded(ω -> exp(-ω), 0.5, 3.0)
	x = fermionic_Δτ(f, β=β, N=4)
	y = bosonic_Δτ(fb, β=β, N=4)
	gi = GrassmannContourIndex(2; branch=:τ, conj=false)      # a₂
	gā = GrassmannContourIndex(3; branch=:τ, conj=true)       # ā₃
	bi = BosonicContourIndex(1; branch=:τ)

	# 正配：费米容器 ↔ GrassmannContourIndex（a-ā 取 Δ[i.j, j.j]）、玻色 ↔ BosonicContourIndex
	@test x[gi, gā] == branch(x)[2, 3]
	@test x[gā, gi] == -branch(x)[3, 2]
	@test y[bi, bi] == branch(y)[1, 1]
	# 错配 = MethodError（2026-12-04 起访问器按统计收紧）
	@test_throws MethodError x[bi, bi]
	@test_throws MethodError y[gi, gā]
end
