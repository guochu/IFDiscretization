println("------------------------------------")
println("|      Imaginary-time Δτ           |")
println("------------------------------------")

# ← QuAPI/test/api/imagtime.jl 移植：去掉 deprecated 对照块；无穷温窗测试集（infinite_Δτ，
#   src/infinitetime/）在文件末尾——前两个照 QuAPI 原样（只改容器写法），其后是本仓的钉



@testset "fermionic Δτ" begin
	β = 5
	for f in (semicircular(), DiracDelta(ω=0.5))
		for μ in (-0.3, 0, 0.3)
			corr1 = fermionic_Δτ(f, β=β, N=10, μ=μ)

			corr3 = transpose(corr1)
			for i in 1:size(corr3, 1), j in 1:size(corr3, 2)
				@test branch(corr1)[i, j] == branch(corr3)[j, i]
			end
		end
	end
	f1, f2 = semicircular(), DiracDelta(ω=0.5)
	for μ in (-0.3, 0, 0.3)
		corr1 = fermionic_Δτ(f1, β=β, N=5, μ=μ)
		corr2 = fermionic_Δτ(f2, β=β, N=5, μ=μ)

		corr3 = corr1 + corr2
		for i in 1:size(corr3, 1), j in 1:size(corr3, 2)
			@test branch(corr3)[i, j] ≈ branch(corr1)[i, j] + branch(corr2)[i, j]
		end
	end
end

@testset "bosonic Δτ" begin
	β = 5
	for f in (Leggett(), DiracDelta(ω=0.5))
		for μ in (-0.3, 0)
			corr1 = bosonic_Δτ(f, β=β, N=10, μ=μ)

			corr3 = transpose(corr1)
			for i in 1:size(corr3, 1), j in 1:size(corr3, 2)
				@test branch(corr1)[i, j] == branch(corr3)[j, i]
			end
		end
	end
	f1, f2 = Leggett(), DiracDelta(ω=0.5)

	for μ in (-0.3, 0)
		corr1 = bosonic_Δτ(f1, β=β, N=10, μ=μ)
		corr2 = bosonic_Δτ(f2, β=β, N=10, μ=μ)

		corr3 = corr1 - corr2
		for i in 1:size(corr3, 1), j in 1:size(corr3, 2)
			@test branch(corr3)[i, j] ≈ branch(corr1)[i, j] - branch(corr2)[i, j]
		end
	end
end

@testset "CorrelationMatrix" begin
	A = CorrelationMatrix([1.0+0im, 0.5, 0.2], [0.5+0im, 0.3, 0.1])
	B = CorrelationMatrix([1.0+0im, 0.5, 0.2], [0.5+0im, 0.3, 0.1])
	C = CorrelationMatrix([1.0+0im, 0.5, 0.2], [0.5+0im, 0.3, 0.1+1.0e-9im])
	@test A == B
	@test A != C
	@test A ≈ B
	@test A ≈ C atol=1.0e-8
	@test !isapprox(A, C, atol=1.0e-12)
	@test iszero(A - A)
	@test !iszero(A)
	@test transpose(A)[1, 2] == A[2, 1]
	@test (A + B)[1, 3] ≈ 2*A[1, 3]
	@test (-A)[2, 1] ≈ -A[2, 1]
end

@testset "fermion_Δiw_to_Δτ" begin
	β = 5.0
	N = 20
	ω0 = 1.0
	nmax = 2000

	# analytic benchmark: for a single fermionic level at the grand-canonical effective energy ω0-μ the
	# (巨正则极点 ε−μ，教科书约定 1/(iω+μ−ε)；2026-11-20 方向修复——此前离散族
	# 实现为 ω0+μ，与 bounded 族及物理极点相反)
	# Matsubara-domain hybridization Δ(iωₙ) = 1/(iωₙ-(ω0-μ)) reproduces
	# fermionic_Δτ(DiracDelta(ω=ω0); μ) via the doubly-integrated Matsubara
	# sum.  The two storage conventions split the diagonal differently, so the
	# materialized Δ[i,j] matrices are compared.
	for μ in (0.0, 0.3)
		Δiw = [1/(im*ω - (ω0-μ)) for ω in ifrequencies(β, nmax)]
		m1 = Matrix(fermion_Δiw_to_Δτ(Δiw, β=β, N=N).data)
		m2 = Matrix(fermionic_Δτ(DiracDelta(ω=ω0), β=β, N=N, μ=μ).data)
		@test m1 ≈ m2 atol=1.0e-8
	end

	# an odd number of Matsubara frequencies is rejected
	@test_throws ArgumentError fermion_Δiw_to_Δτ([1.0, 2.0, 3.0], β=β, N=N)

	# zero hybridization gives the zero correlation matrix
	@test iszero(fermion_Δiw_to_Δτ(zeros(2), β=β, N=N))

	# homogeneity: scaling the hybridization scales the output linearly
	Δiw = [1/(im*ω - ω0) for ω in ifrequencies(β, nmax)]
	c1 = fermion_Δiw_to_Δτ(3 .* Δiw, β=β, N=N)
	c2 = fermion_Δiw_to_Δτ(Δiw, β=β, N=N)
	for i in 1:N, j in 1:N
		@test branch(c1)[i, j] ≈ 3*branch(c2)[i, j]
	end

	# a real, even hybridization gives a symmetric Toeplitz matrix
	Δiw = [2ω0/(ω0^2 + ω^2) for ω in ifrequencies(β, nmax)]
	c3 = fermion_Δiw_to_Δτ(Δiw, β=β, N=N)
	@test transpose(c3) == c3

	# raw-vector benchmark (Dirac): point-mass spectra are reproduced exactly,
	# equal time included, for either sign of μ.  The diagonal is split 50/50
	# between ηⱼₖ[1] and ηₖⱼ[1] by construction, while fermionic_Δτ splits it
	# into the two triangle integrals, so only lags ≥ 2 and the diagonal sum
	# agree at the raw-vector level (the materialized matrices above already
	# pin the sum).  Pole position ω0−μ（巨正则 ε−μ；2026-11-20 方向修复——`spectrumshift` 此前把
# DiracDelta 移为 ω → ω+μ，与 bounded 族及物理极点相反，见 bounded 块注释）。
	# DiracDelta as ω → ω+μ.
	for μ in (-0.3, 0.0, 0.3)
		Δiw = [1/(im*ω - (ω0-μ)) for ω in ifrequencies(β, nmax)]
		c1 = fermion_Δiw_to_Δτ(Δiw, β=β, N=N)
		c2 = fermionic_Δτ(DiracDelta(ω=ω0), β=β, N=N, μ=μ)
		@test c1.data.ηⱼₖ[2:end] ≈ c2.data.ηⱼₖ[2:end] atol=1.0e-8
		@test c1.data.ηₖⱼ[2:end] ≈ c2.data.ηₖⱼ[2:end] atol=1.0e-8
		@test c1.data.ηⱼₖ[1] + c1.data.ηₖⱼ[1] ≈ c2.data.ηⱼₖ[1] + c2.data.ηₖⱼ[1] atol=1.0e-8
	end

	# generic (bounded) spectra: `spectrumshift` moves them the opposite way,
	# f(ε+μ), so the physical Matsubara pole sits at ε−μ and the values are
	# the Hilbert transform at z = iω+μ.  Δ(iωₙ) below is the closed form for
	# the semicircular density (2/π)√(1−ε²) on [−1,1], branch fixed by
	# Im√z = Im z.  With it, the full kernel — equal time included — matches
	# fermionic_Δτ to truncation accuracy for either sign of μ.
	sc_mw(ω, μ) = begin
		z = im*ω + μ
		s = sqrt(complex(z)^2 - 1)
		sign(imag(s)) == sign(ω) || (s = -s)
		2*(z - s)
	end
	fsc = semicircular()
	for μ in (-0.3, 0.0, 0.3)
		Δiw = [sc_mw(ω, μ) for ω in ifrequencies(β, nmax)]
		c1 = fermion_Δiw_to_Δτ(Δiw, β=β, N=N)
		c2 = fermionic_Δτ(fsc, β=β, N=N, μ=μ)
		@test c1.data.ηⱼₖ[2:end] ≈ c2.data.ηⱼₖ[2:end] atol=1.0e-8
		@test c1.data.ηₖⱼ[2:end] ≈ c2.data.ηₖⱼ[2:end] atol=1.0e-8
		@test c1.data.ηⱼₖ[1] + c1.data.ηₖⱼ[1] ≈ c2.data.ηⱼₖ[1] + c2.data.ηₖⱼ[1] atol=1.0e-8
	end

	# a hybridization that is not conjugate-symmetric, Δ(−iω) ≠ conj(Δ(iω)),
	# cannot give a real Δτ kernel and is rejected
	ωs = ifrequencies(β, div(nmax, 10))
	Δiw = zeros(ComplexF64, length(ωs))
	Δiw[length(ωs)÷2+1:end] .= [1/(im*ω - ω0) for ω in ωs[length(ωs)÷2+1:end]]
	@test_throws ErrorException fermion_Δiw_to_Δτ(Δiw, β=β, N=N)

	# a single time slice keeps only the equal-time element
	Δiw = [1/(im*ω - (ω0-0.3)) for ω in ifrequencies(β, nmax)]
	c1 = fermion_Δiw_to_Δτ(Δiw, β=β, N=1)
	c2 = fermionic_Δτ(DiracDelta(ω=ω0), β=β, N=1, μ=0.3)
	@test (c1.data.ηⱼₖ[1] + c1.data.ηₖⱼ[1]) ≈ (c2.data.ηⱼₖ[1] + c2.data.ηₖⱼ[1]) atol=1.0e-8
end

# ---------------------------------------------------------------------------
# μ 折叠契约守卫（2026-11-20）：spectrumshift = 化学势吸收（参数平移 f(ε+μ)，
# 支撑集 ω − μ）。契约恒等式：Δ(f, β, N, μ) ≡ Δ(shift(f, μ), β, N, 0)。
# 离散族（DiracDelta/DiscreteSpectrum）曾以几何平移 ω+μ 实现（方向相反——有限
# μ 的离散 bath 核全体错；μ=0 时 no-op 不可见，结构断言（转置/可加）不设防）。
# 此 testset 固化修复后的方向；fhand 一律手工构造（不经 spectrumshift 原语，
# 防止以 primitive 自证）。
# ---------------------------------------------------------------------------

@testset "spectrumshift μ 吸收契约（Δτ: Δ(f,μ) ≡ Δ(shift(f,μ),0)）" begin
	β = 5; μ = 0.3
	# DiracDelta / DiscreteSpectrum（修复焦点；逐位）
	for (f, fhand) in ((DiracDelta(ω=0.5), DiracDelta(ω=0.5 - μ)),
	                   (DiscreteSpectrum([0.3, 0.9], [0.5, 0.2]),
	                    DiscreteSpectrum([0.3 - μ, 0.9 - μ], [0.5, 0.2])))
		@test branch(fermionic_Δτ(f, β=β, N=10, μ=μ)) ==
		      branch(fermionic_Δτ(fhand, β=β, N=10, μ=0))
		@test branch(bosonic_Δτ(f, β=β, N=10, μ=μ)) ==
		      branch(bosonic_Δτ(fhand, β=β, N=10, μ=0))
	end
	# bounded（generic 语义锚；未受 bug 影响，防未来反向）
	f = semicircular()
	fhand = bounded(ε -> f.f(ε + μ), lowerbound(f) - μ, upperbound(f) - μ)
	@test branch(fermionic_Δτ(f, β=β, N=10, μ=μ)) ==
	      branch(fermionic_Δτ(fhand, β=β, N=10, μ=0))
end

# ---------------------------------------------------------------------------
# 无穷温窗（infinite_Δτ；src/infinitetime/，2026-12-05 自 QuAPI 移植）。
# 前两个 testset 照 QuAPI/test/api/imagtime.jl 的同名 testset 原样，只改容器写法：cache 经转换构造器
# ImagCorrelationFunction(x) 变成标准容器。费米连续谱零温虚时核是代数尾部，缺省窗口内到不了阈值
# rtol·δτ²（δτ = 0.1 时即 1e-6）⟹ 调用必告警，包一层 @test_warn "can not decay"（玻色 Leggett 核在窗口
# 内衰减，无告警）。其后是移植的钉（plan/infinitetime-port-plan.md §5.3 N1 / N6 / N7 / N8 / N10）。
# 帽绑定（rtol = 0 ⟹ 判据恒不可达）的调用用 @test_logs：既压掉输出又钉住告警。
# ---------------------------------------------------------------------------

"两个 Toeplitz 块的前缀逐位比较（x 长 n；y 取前 n 个 lag）"
_inft_pfx(x, y, n) = x.ηⱼₖ == y.ηⱼₖ[1:n] && x.ηₖⱼ == y.ηₖⱼ[1:n]

@testset "infinite fermionic Δτ" begin
	tol = 2.0e-2
	β = 100
	δτ = 0.1
	N = round(Int, β/δτ)
	Nh = div(N, 2)
	spec = semicircular()
	for μ in (-0.3, 0, 0.5)
		bath1 = fermionicbath(spec, β=β, μ=μ)
		bath2 = FermionicVacuum(spec, μ=μ)
		corr1 = Δτ(bath1, N=N)
		corr2 = @test_warn "can not decay" infinite_Δτ(bath2, δτ=δτ, β=β)
		corr2 = ImagCorrelationFunction(corr2)

		m1 = corr1.data[1:Nh, 1:Nh]
		m2 = corr2.data[1:Nh, 1:Nh]

		@test norm(m1 - m2) / norm(m1) < tol
	end
end

@testset "infinite bosonic Δτ" begin
	tol = 2.0e-2
	β = 100
	δτ = 0.1
	N = round(Int, β/δτ)
	Nh = div(N, 2)
	spec = Leggett()

	bath1 = bosonicbath(spec, β=β)
	bath2 = BosonicVacuum(spec)
	corr1 = Δτ(bath1, N=N)
	x = @test_nowarn infinite_Δτ(bath2, δτ=δτ, β=β)     # Leggett 零温虚时核是 τ⁻² 代数尾，缺省 rtol = 1e-4 在 δτ = 0.1 的阈值就是 1e-6，实测 699 节点；rtol ≤ 1e-5 需要 t ≳ 223 > β = 100，会变成帽绑定
	corr2 = ImagCorrelationFunction(x)

	m1 = corr1.data[1:Nh, 1:Nh]
	m2 = corr2.data[1:Nh, 1:Nh]

	@test norm(m1 - m2) / norm(m1) < tol

end

@testset "无穷温窗：零温浴帽绑定 ≡ 有限 Δτ 前缀（逐位；N1）" begin
	# 帽 = (m−1)·δτ ⟹ 恰好 m 个 lag；逐 lag 值 = fermionic / bosonic_Δτ 的同一批求积 ⟹ 与有限核前缀逐位 ==；
	# 转换构造器返回副本，统计随浴
	m, δτ = 5, 0.2
	for (tag, bath) in (("费米 分立模 μ=0", discretefermionicvacuum([1.0], [0.5]; μ=0.0)),
						("费米 分立模 μ=0.3", discretefermionicvacuum([1.0], [0.5]; μ=0.3)),
						("费米 连续谱 μ=-0.3", FermionicVacuum(semicircular(); μ=-0.3)),
						("玻色 Leggett μ=0", BosonicVacuum(Leggett())),
						("玻色 Leggett μ=-0.3", BosonicVacuum(Leggett(); μ=-0.3)))
		x = @test_logs (:warn, r"can not decay") infinite_Δτ(bath; δτ=δτ, rtol=0.0, β=(m - 1) * δτ)
		inf = ImagCorrelationFunction(x)
		fin = Δτ(bath; N=m, δτ=δτ)
		@test IFD.current_size(x) == m
		@test IFD.current_temperature(x) == m * δτ
		@test inf.data == fin.data
		@test inf isa ImagCorrelationFunction{particletype(typeof(bath))}
		@test inf.data.ηⱼₖ !== x.data.ηⱼₖ && inf.data.ηₖⱼ !== x.data.ηₖⱼ
	end
end

@testset "无穷温窗：衰减命中、compute! 续长、窗口帽与告警（N6）" begin
	bath = discretefermionicvacuum([1.0], [0.5]; μ=0.0)
	δτ = 0.2
	# 分立零温虚时核指数衰减 ⟹ 缺省 rtol 判据命中（无帽告警），远早于窗口帽停止
	x = @test_nowarn infinite_Δτ(bath; δτ=δτ)
	@test IFD.current_size(x) > 1 && IFD.current_size(x) < 100     # 实测 44（单模 e^{−ωτ} 衰减；帽 = 1001）
	@test max(abs(x.ηⱼₖ[end]), abs(x.ηₖⱼ[end])) <= 1.0e-4 * δτ^2 &&
		  max(abs(x.ηⱼₖ[end-1]), abs(x.ηₖⱼ[end-1])) > 1.0e-4 * δτ^2      # 停在第一个 ≤ rtol·δτ² 的 lag
	@test IFD.current_temperature(x) == IFD.current_size(x) * δτ
	# compute! 续长：已衰减则不动（同 rtol 幂等）；更小 rtol 继续增长
	n1 = IFD.current_size(x)
	n2 = @test_nowarn IFD.compute!(x; rtol=1.0e-4, β=100 * δτ)
	@test n2 == n1 == IFD.current_size(x)
	n3 = @test_nowarn IFD.compute!(x; rtol=1.0e-10, β=200 * δτ)
	@test n3 > n1 && IFD.current_size(x) == n3
	@test max(abs(x.ηⱼₖ[end]), abs(x.ηₖⱼ[end])) <= 1.0e-10 * δτ^2
	# （rtol = 1e-10 的阈值 4e-12 比旧的绝对 1e-10 紧 25 倍，单模核 τ ≈ 22.3 才达标 ⟹ 窗口 20 不够、40 有余）
	# 窗口帽：判据不可达（rtol = 0）⟹ 截在帽上并告警；节点数 = round(窗口/δτ) + 1
	y = @test_logs (:warn, r"can not decay.*β=") infinite_Δτ(bath; δτ=δτ, rtol=0.0, β=10 * δτ)
	@test IFD.current_size(y) == round(Int, 10 * δτ / δτ) + 1 == 11
	@test IFD.current_temperature(y) == 11 * δτ
	# 非整数帽：四舍六入五取偶
	z = @test_logs (:warn, r"can not decay") infinite_Δτ(bath; δτ=δτ, rtol=0.0, β=10.6 * δτ)
	@test IFD.current_size(z) == 12                            # round(10.6) + 1
end

@testset "无穷温窗：窗口帽守卫（N7）" begin
	# QuAPI 无守卫（窗口 < δ/2 时给 1 节点 cache 并告警）；本包三条守卫抛 ArgumentError
	bath = discretefermionicvacuum([1.0], [0.5]; μ=0.0)
	@test_throws ArgumentError infinite_Δτ(bath; δτ=0.2, β=0.1)       # 窗口 < δ/2（maxiter = round(0.5) = 0）
	@test_throws ArgumentError infinite_Δτ(bath; δτ=0.2, β=0.0)       # 窗口 ≤ 0
	@test_throws ArgumentError infinite_Δτ(bath; δτ=0.0, β=1.0)       # δ ≤ 0
	@test_throws ArgumentError infinite_Δτ(bath; δτ=-0.2, β=1.0)
	bbath = bosonicbath(Leggett(); β=2.0)
	@test_throws ArgumentError infinite_Δt(bbath; δt=0.2, t=0.1)
	@test_throws ArgumentError infinite_Δt(bbath; δt=0.0, t=1.0)
	@test_throws ArgumentError infinite_Δt(bbath; δt=0.2, t=0.0)
	vbath = bcsvacuum(DiracDelta(ω=1.0, α=0.5); Δ=0.6)
	@test_throws ArgumentError infinite_Δτ(vbath; δτ=0.2, β=0.1)
	@test_throws ArgumentError infinite_Δt(vbath; δt=0.2, t=0.1)
	@test_throws MethodError infinite_Δτ(bath; δτ=0.2, atol=1.0e-6)    # 旧关键字名不保留别名
end

@testset "无穷温窗：虚轴只收零温浴（N8）" begin
	# 有限 β 浴的虚时 lag 公式越过 τ = β 后不衰减反而增长——没有「无穷虚时核」可言，与 QuAPI 相同：裸 MethodError
	J2(ω) = 0.2 * sqrt(max(1 - ω^2, 0.0)) / π
	fbath = fermionicbath(spectrum(J2; lb=-1.0, ub=1.0); β=1.0, μ=0.0)
	@test_throws MethodError infinite_Δτ(fbath; δτ=0.2)
	@test_throws MethodError infinite_Δτ(bcsbath(fermionicbath(DiracDelta(ω=1.0, α=0.5); β=100.0, μ=0.0), Δ=0.6); δτ=0.2)
	@test_throws MethodError infinite_Δτ(bosonicbath(Leggett(); β=2.0); δτ=0.2)
	# 零温浴可用（费米 / 玻色 / BCS 三族）；实轴对有限 β 浴照常
	x = @test_logs (:warn, r"can not decay") infinite_Δτ(FermionicVacuum(spectrum(J2; lb=-1.0, ub=1.0); μ=0.0); δτ=0.2, rtol=0.0, β=1.0)
	@test x isa IFD.InfiniteImagCorrelationCache
	x = @test_logs (:warn, r"can not decay") infinite_Δτ(BosonicVacuum(Leggett()); δτ=0.2, rtol=0.0, β=1.0)
	@test x isa IFD.InfiniteImagCorrelationCache
	x = @test_nowarn infinite_Δτ(bcsvacuum(DiracDelta(ω=1.0, α=0.5); Δ=0.6); δτ=0.2)
	@test x isa IFD.InfiniteBCSImagCorrelationCache
	x = @test_logs (:warn, r"can not decay") infinite_Δt(fbath; δt=0.1, rtol=0.0, t=1.0)
	@test x isa IFD.InfiniteRealCorrelationCache
	x = @test_logs (:warn, r"can not decay") infinite_Δt(bcsbath(fermionicbath(spectrum(J2; lb=-1.0, ub=1.0); β=1.0, μ=0.0), Δ=0.6); δt=0.1, rtol=0.0, t=1.0)
	@test x isa IFD.InfiniteBCSRealCorrelationCache
end

@testset "无穷温窗：InfiniteTEMPO 虚轴消费面（N10）" begin
	# InfiniteTEMPO/src/correlations.jl 对后端的虚轴用法（QuAPI → 本包）：cache 类型按不带参数的名进方法签名；
	# x.ηⱼₖ / x.ηₖⱼ 是 Vector{Float64}，CorrelationMatrix{Float64}(x.ηⱼₖ, x.ηₖⱼ) 可构造；关键字 rtol / β 透传
	_inft_whichside(x::IFD.InfiniteImagCorrelationCache) = :imag
	_inft_whichside(x::IFD.InfiniteRealCorrelationCache) = :real
	@test _inft_whichside(IFD.InfiniteImagCorrelationCache(BosonicVacuum(Leggett()), 0.1)) === :imag
	@test _inft_whichside(IFD.InfiniteRealCorrelationCache(bosonicbath(Leggett(); β=2.0), 0.1)) === :real
	m, δτ = 9, 0.1
	for (tag, bath) in (("Leggett 真空", BosonicVacuum(Leggett())),
						("半圆真空 μ=-2", BosonicVacuum(semicircular(); μ=-2.0)),
						("离散真空", discretebosonicvacuum([1.0], [0.5])))
		x = @test_logs (:warn, r"can not decay") infinite_Δτ(bath; δτ=δτ, rtol=0.0, β=(m - 1) * δτ)
		@test x.ηⱼₖ isa Vector{Float64} && x.ηₖⱼ isa Vector{Float64}
		rc = ImagCorrelationFunction{Boson}(CorrelationMatrix{Float64}(x.ηⱼₖ, x.ηₖⱼ))   # InfiniteTEMPO 的消费行原样
		conv = ImagCorrelationFunction(x)
		@test rc.data == conv.data && rc isa ImagCorrelationFunction{Boson}
		@test conv.data.ηⱼₖ !== x.ηⱼₖ                                   # 转换构造器给副本
	end
	# 关键字透传：只给 rtol 的常用形，与给 rtol + β 的一致（Leggett 真空虚时核是代数尾部，rtol = 1e-8 在
	# δτ = 0.1 的阈值 1e-10 判据不可达 ⟹ 帽绑定）
	b = BosonicVacuum(Leggett())
	x = @test_logs (:warn, r"can not decay") infinite_Δτ(b; δτ=0.1, rtol=1.0e-8)
	@test IFD.current_size(x) == 2001
	x = @test_logs (:warn, r"can not decay") infinite_Δτ(b; δτ=0.1, rtol=1.0e-8, β=200)
	@test IFD.current_size(x) == 2001
	x = @test_logs (:warn, r"can not decay") infinite_Δτ(b; δτ=0.1, rtol=1.0e-8, β=5.0)
	@test IFD.current_size(x) == 51
end

@testset "无穷温窗：截断点与步长无关（阈值 = rtol·δτ²）" begin
	# 旧判据（绝对 atol）的截断时刻随 δτ 漂：51 / 87 / 144 / 231 节点 ⟹ 10.0 / 8.6 / 7.15 / 5.75；
	# 阈值 = rtol·δτ² 是连续 hybridization function 的幅度阈 ⟹ 截断时刻与步长无关
	bath = discretefermionicvacuum([1.0], [0.5]; μ=0.0)
	rtol = 1.0e-4
	tK = Float64[]
	for δτ in (0.2, 0.1, 0.05, 0.025)
		x = @test_nowarn infinite_Δτ(bath; δτ=δτ, rtol=rtol)
		thr = rtol * δτ^2
		@test max(abs(x.ηⱼₖ[end]), abs(x.ηₖⱼ[end])) <= thr &&
			  max(abs(x.ηⱼₖ[end-1]), abs(x.ηₖⱼ[end-1])) > thr      # 停在第一个 ≤ 阈值的 lag
		push!(tK, (IFD.current_size(x) - 1) * δτ)
	end
	# 实测节点数 44 / 87 / 172 / 342 ⟹ t_K = 8.6 / 8.6 / 8.55 / 8.525
	@test maximum(abs, tK .- tK[end]) <= 0.2
end
