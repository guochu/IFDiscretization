println("------------------------------------")
println("|        Real-time Δt              |")
println("------------------------------------")

# ← QuAPI/test/api/realtime.jl 移植：去掉 deprecated 对照块；无穷温窗测试集（infinite_Δt，
#   src/infinitetime/）在文件末尾——前四个照 QuAPI 原样（只改容器写法；QuAPI. 限定名 → IFD.），
#   其后是本仓的钉


@testset "fermionic Δt" begin
	β = 5
	for f in (semicircular(), DiracDelta(ω=0.5))
		for μ in (-0.3, 0, 0.3)
			x = fermionic_Δt(f, β=β, t=2, N=10, μ=μ)

			z = transpose(x)
			for i in 1:size(z, 1), b1 in (:+, :-)
				for j in 1:size(z, 2), b2 in (:+, :-)
					@test branch(x; b1=b1, b2=b2)[i, j] == branch(z; b1=b2, b2=b1)[j, i]
				end
			end
		end
	end

	f1, f2 = semicircular(), DiracDelta(ω=0.5)

	for μ in (-0.3, 0, 0.4)
		x = fermionic_Δt(f1, β=β, t=2, N=10, μ=μ)
		y = fermionic_Δt(f2, β=β, t=2, N=10, μ=μ)

		z = x + y
		for i in 1:size(z, 1), b1 in (:+, :-)
			for j in 1:size(z, 2), b2 in (:+, :-)
				@test branch(z; b1=b1, b2=b2)[i, j] ≈ branch(x; b1=b1, b2=b2)[i, j] + branch(y; b1=b1, b2=b2)[i, j]
			end
		end
	end
end

@testset "cross-block sharing at μ ≠ 0 (unified convention vs historical formulas)" begin
	# The two-matrix diagonal storage derives the cross blocks as pure sign
	# combinations of the stored halves.  This is structural (the historical
	# four-block construction shared literally identical quadratures between
	# blocks), NOT a thermal identity — but pin it at μ ≠ 0 and for a
	# complex-valued spectrum against independently recomputed historical
	# formulas, since the μ = 0 checks elsewhere do not cover it.
	β, t, N = 2.0, 1.0, 6
	δt = t / N
	for μ in (-0.3, 0.3)
		for (tag, f) in (("real", semicircular()),
		                 ("complex", IFD.get_all_fs(semicircular(), 0.2 + 0.45im)[2]))
			x = fermionic_Δt(f; β=β, N=N, t=t, μ=μ)
			gpm = branch(x, :+, :-); gmp = branch(x, :-, :+)
			g₁ = ε -> fermidirac(β, μ - ε); g₂ = ε -> fermidirac(β, ε - μ)
			fk(d) = IFD._fⱼₖ_r_disperse(f, identity, d, δt)
			fjj = IFD._fⱼⱼ_r_disperse(f, identity, δt)
			fkk = IFD._fₖₖ_r_disperse(f, identity, δt)
			hist_c = [quadgkwrapper(fjj * g₂)]; hist_b = [quadgkwrapper(fkk * g₂)]
			hist_a = [quadgkwrapper(-fjj * g₁)]; hist_d = [quadgkwrapper(-fkk * g₁)]
			for i in 1:N
				push!(hist_c, quadgkwrapper(fk(i) * g₂));  push!(hist_b, quadgkwrapper(fk(-i) * g₂))
				push!(hist_a, quadgkwrapper(-fk(i) * g₁)); push!(hist_d, quadgkwrapper(-fk(-i) * g₁))
			end
			@test gpm.ηⱼₖ ≈ -hist_c atol=1.0e-12
			@test gpm.ηₖⱼ ≈ -hist_b atol=1.0e-12
			@test gmp.ηⱼₖ ≈ -hist_a atol=1.0e-12
			@test gmp.ηₖⱼ ≈ -hist_d atol=1.0e-12
		end
	end
end

@testset "RealCorrelationFunction single-parametric type & general-matrix storage" begin
	# single type parameter: both diagonal blocks share one matrix type
	x = fermionic_Δt(semicircular(); β=2.0, N=6, t=1.0)
	@test x isa RealCorrelationFunction{Fermion, CorrelationMatrix{ComplexF64}}

	# two-matrix constructor with dense matrices (cross pair): cross branches
	# return the stored blocks; diagonal branches derived by the sector rule
	# through _G₊₊/_G₋₋ — triangles exact (bitwise vs the Toeplitz derivation)
	d = RealCorrelationFunction{Fermion}(Matrix(branch(x, :+, :-)), Matrix(branch(x, :-, :+)))
	@test branch(d, :+, :-) == Matrix(branch(x, :+, :-))
	@test branch(d, :-, :+) == Matrix(branch(x, :-, :+))
	for (b1, b2) in ((:+, :+), (:-, :-))
		mg = branch(d, b1, b2); mt = branch(x, b1, b2)
		n = size(mg, 1)
		@test maximum(abs.(mg[i,j] - mt[i,j]) for i in 1:n, j in 1:n if i != j) == 0
	end

	# four-matrix CorrelationMatrix constructor: consistent cross blocks are
	# accepted (and reduced); inconsistent ones throw
	ok4 = RealCorrelationFunction{Fermion}(branch(x, :+, :+), branch(x, :+, :-),
	                                      branch(x, :-, :+), branch(x, :-, :-))
	@test ok4 == x
	# branch returns the stored cross block itself — deep-copy before corrupting
	bad = deepcopy(branch(x, :+, :-)); bad.ηⱼₖ .*= 2
	@test_throws ArgumentError RealCorrelationFunction{Fermion}(branch(x, :+, :+), bad,
	                                                           branch(x, :-, :+), branch(x, :-, :-))
	# four general (non-Toeplitz) matrices: sector-consistent input is
	# accepted (zeros are trivially consistent); random blocks throw
	Z = zeros(ComplexF64, 7, 7)
	@test RealCorrelationFunction{Fermion}(Z, Z, Z, Z) isa RealCorrelationFunction{Fermion, Matrix{ComplexF64}}
	R = rand(ComplexF64, 7, 7)
	@test_throws ArgumentError RealCorrelationFunction{Fermion}(R, R, R, R)
end


@testset "bosonic Δt" begin
	β = 5
	for f in (Leggett(), DiracDelta(ω=0.5))
		for μ in (-0.3, 0)
			x = bosonic_Δt(f, β=β, t=2, N=5, μ=μ)

			z = transpose(x)
			for i in 1:size(z, 1), b1 in (:+, :-)
				for j in 1:size(z, 2), b2 in (:+, :-)
					@test branch(x; b1=b1, b2=b2)[i, j] == branch(z; b1=b2, b2=b1)[j, i]
				end
			end
		end
	end

	f1, f2 = Leggett(), DiracDelta(ω=0.5)

	for μ in (-0.3, 0)
		x = bosonic_Δt(f1, β=β, t=2, N=5, μ=μ)
		y = bosonic_Δt(f2, β=β, t=2, N=5, μ=μ)

		z = x - y
		for i in 1:size(z, 1), b1 in (:+, :-)
			for j in 1:size(z, 2), b2 in (:+, :-)
				@test branch(z; b1=b1, b2=b2)[i, j] ≈ branch(x; b1=b1, b2=b2)[i, j] - branch(y; b1=b1, b2=b2)[i, j]
			end
		end
	end
end

# μ 约定注记（2026-11-20 审计）：Δt 与 Δm 同款——μ 只进占据因子
# （fermidirac(β, ε−μ) 的 g₁/g₂），谱不 shift、载流子裸 ε；本路线不消费
# spectrumshift，与 DiracDelta/DiscreteSpectrum 的方向修复（见 imagtime.jl
# 守卫头注）无关。μ ≠ 0 的值级锚缺失（历史现状）：有限 δt 的胞积分携带
# sinc 型 ε 结构，谱平移不等于纯相位规范，代数恒等式守卫不可行——物理锚
# 须走 ED 路线（参照 normalbath/fewmodesbath 的 ED 对拍范式，另立时补）。

# ---------------------------------------------------------------------------
# 无穷温窗（infinite_Δt；src/infinitetime/，2026-12-05 自 QuAPI 移植）。
# 前四个 testset 照 QuAPI/test/api/realtime.jl 的同名 testset 原样，只改容器写法（QuAPI. 限定名 → IFD.；
# 四块构造 → 转换构造器 RealCorrelationFunction(x)，统计参数由浴推断）。实轴核（分立模 / 有限温连续谱）
# 在缺省窗口内到不了 rtol·δt² ⟹ 调用必告警，包一层 @test_warn "can not decay"。其后是移植的钉
# （plan/infinitetime-port-plan.md §5.3 N2 / N3 / N9 / N10）。
# 帽绑定（rtol = 0 ⟹ 判据恒不可达）的调用用 @test_logs：既压掉输出又钉住告警。
# 逐位前缀比较的 n 取 2 的幂：有限参照的 δt = t/N 与格点 δt 逐位相同（一般 N 可差 1 ulp）。
# ---------------------------------------------------------------------------

@testset "infinite fermionic Δt" begin
	tol = 1.0e-2
	β = 5
	t = 10.
	δt = 0.1
	Nt = round(Int, t/δt)
	for f in (semicircular(), DiracDelta(ω=0.5))
		for μ in (-0.3, 0, 0.3)
			bath = fermionicbath(f, β=β, μ=μ)
			corr1 = Δt(bath, N=Nt, t=t)
			x = @test_warn "can not decay" infinite_Δt(bath, δt=δt, t=100.)
			corr2 = RealCorrelationFunction(x)
			for b1 in (:+, :-), b2 in (:+, :-)
				m1 = branch(corr1, b1, b2)[1:Nt, 1:Nt]
				m2 = branch(corr2, b1, b2)[1:Nt, 1:Nt]
				@test norm(m1-m2)/norm(m1) < tol
			end
		end
	end
end

@testset "infinite fermionic Δt ↔ Δt alignment" begin
	β = 2
	δt = 0.25
	for f in (semicircular(),)
		bath = fermionicbath(f, β=β, μ=0)
		x = @test_warn "can not decay" infinite_Δt(bath, δt=δt, rtol=1.0e-12, t=50)
		N = IFD.current_size(x) - 1
		dt = fermionic_Δt(f, β=β, N=N, t=N*δt, μ=0)
		# primary Toeplitz vectors ≡ G₊₊
		@test x.ηⱼₖ ≈ branch(dt, :+, :+).ηⱼₖ atol=1.0e-12
		@test x.ηₖⱼ ≈ branch(dt, :+, :+).ηₖⱼ atol=1.0e-12
		# all four branch blocks ≡ the Δt blocks directly (no relative signs)
		@test branch(x, :+, :+).ηⱼₖ ≈ branch(dt, :+, :+).ηⱼₖ atol=1.0e-12
		@test branch(x, :+, :+).ηₖⱼ ≈ branch(dt, :+, :+).ηₖⱼ atol=1.0e-12
		@test branch(x, :+, :-).ηⱼₖ ≈ branch(dt, :+, :-).ηⱼₖ atol=1.0e-12
		@test branch(x, :+, :-).ηₖⱼ ≈ branch(dt, :+, :-).ηₖⱼ atol=1.0e-12
		@test branch(x, :-, :+).ηⱼₖ ≈ branch(dt, :-, :+).ηⱼₖ atol=1.0e-12
		@test branch(x, :-, :+).ηₖⱼ ≈ branch(dt, :-, :+).ηₖⱼ atol=1.0e-12
		@test branch(x, :-, :-).ηⱼₖ ≈ branch(dt, :-, :-).ηⱼₖ atol=1.0e-12
		@test branch(x, :-, :-).ηₖⱼ ≈ branch(dt, :-, :-).ηₖⱼ atol=1.0e-12
	end
end

@testset "infinite bosonic Δt ↔ Δt alignment" begin
	β = 2
	δt = 0.25
	for f in (Leggett(),)
		bath = bosonicbath(f, β=β, μ=0)
		x = @test_warn "can not decay" infinite_Δt(bath, δt=δt, rtol=1.0e-12, t=50)
		N = IFD.current_size(x) - 1
		dt = bosonic_Δt(f, β=β, N=N, t=N*δt, μ=0)
		@test x.ηⱼₖ ≈ branch(dt, :+, :+).ηⱼₖ atol=1.0e-12
		@test x.ηₖⱼ ≈ branch(dt, :+, :+).ηₖⱼ atol=1.0e-12
		# bosonic cross-branch equal-time entries are derived by conjugation
		# from the stored contacts (−conj(b[1]) / −conj(a[1])) and coincide
		# with the Δt block contacts to machine precision
		@test branch(x, :+, :+).ηⱼₖ ≈ branch(dt, :+, :+).ηⱼₖ atol=1.0e-12
		@test branch(x, :+, :+).ηₖⱼ ≈ branch(dt, :+, :+).ηₖⱼ atol=1.0e-12
		@test branch(x, :+, :-).ηⱼₖ ≈ branch(dt, :+, :-).ηⱼₖ atol=1.0e-12
		@test branch(x, :+, :-).ηₖⱼ ≈ branch(dt, :+, :-).ηₖⱼ atol=1.0e-12
		@test branch(x, :-, :+).ηⱼₖ ≈ branch(dt, :-, :+).ηⱼₖ atol=1.0e-12
		@test branch(x, :-, :+).ηₖⱼ ≈ branch(dt, :-, :+).ηₖⱼ atol=1.0e-12
		@test branch(x, :-, :-).ηⱼₖ ≈ branch(dt, :-, :-).ηⱼₖ atol=1.0e-12
		@test branch(x, :-, :-).ηₖⱼ ≈ branch(dt, :-, :-).ηₖⱼ atol=1.0e-12
	end
end

@testset "infinite bosonic Δt" begin
	tol = 2.0e-2
	β = 1
	t = 10.
	δt = 0.1
	Nt = round(Int, t/δt)
	for f in (Leggett(), DiracDelta(ω=0.5))
		for μ in (-0.3, 0)
			# println("μ = ", μ)
			bath = bosonicbath(f, β=β, μ=μ)
			corr1 = Δt(bath, N=Nt, t=t)
			x = @test_warn "can not decay" infinite_Δt(bath, δt=δt, t=100.)
			# the infinite-cache branch blocks coincide with the finite-grid
			# bosonic_Δt blocks directly (no relative signs; verified to
			# quadrature determinism in the alignment testsets below)
			corr2 = RealCorrelationFunction(x)
			for b1 in (:+, :-), b2 in (:+, :-)
				# println("b1=", b1, " b2=", b2)
				m1 = branch(corr1, b1, b2)[1:Nt, 1:Nt]
				m2 = branch(corr2, b1, b2)[1:Nt, 1:Nt]
				@test norm(m1-m2)/norm(m1) < tol
			end
		end
	end
end

@testset "无穷温窗：实轴帽绑定 ≡ 有限 Δt 前缀（逐位；N2）" begin
	# 帽 = (n−1)·δt ⟹ 恰好 n 个 lag；四支块与同窗有限核逐位 ==（费米四向量独立求积、玻色次对共轭给出）
	n, δt = 8, 0.1
	J2(ω) = 0.2 * sqrt(max(1 - ω^2, 0.0)) / π
	for (tag, bath) in (("费米 分立零温 μ=0", discretefermionicvacuum([1.0], [0.5]; μ=0.0)),
						("费米 分立零温 μ=0.3", discretefermionicvacuum([1.0], [0.5]; μ=0.3)),
						("费米 β=1 连续谱", fermionicbath(spectrum(J2; lb=-1.0, ub=1.0); β=1.0, μ=0.0)),
						("费米 连续零温 μ=-0.3", FermionicVacuum(semicircular(); μ=-0.3)),
						("玻色 Leggett β=2 μ=0", bosonicbath(Leggett(); β=2.0, μ=0.0)),
						("玻色 Leggett 零温 μ=-0.3", BosonicVacuum(Leggett(); μ=-0.3)))
		x = @test_logs (:warn, r"can not decay.*t=") infinite_Δt(bath; δt=δt, rtol=0.0, t=(n - 1) * δt)
		inf = RealCorrelationFunction(x)
		fin = Δt(bath; N=n, t=n * δt)
		@test IFD.current_size(x) == n
		@test IFD.current_time(x) == n * δt
		@test all(_inft_pfx(branch(inf, b1, b2), branch(fin, b1, b2), n) for b1 in (:+, :-), b2 in (:+, :-))
		@test inf isa RealCorrelationFunction{particletype(typeof(bath))}
	end
	# 玻色：次对由主对共轭给出；x.ηⱼₖ / x.ηₖⱼ 是 G₊₊ 两半的别名
	xb = @test_logs (:warn, r"can not decay") infinite_Δt(bosonicbath(Leggett(); β=2.0, μ=0.0); δt=0.1, rtol=0.0, t=0.7)
	@test xb.G₋₋.ηⱼₖ == conj.(xb.G₊₊.ηₖⱼ) && xb.G₋₋.ηₖⱼ == conj.(xb.G₊₊.ηⱼₖ)
	@test xb.ηⱼₖ === xb.G₊₊.ηⱼₖ && xb.ηₖⱼ === xb.G₊₊.ηₖⱼ
	# 费米：实轴四向量各自独立求积（实谱上与共轭推导逐位相同）
	xf = @test_logs (:warn, r"can not decay") infinite_Δt(fermionicbath(spectrum(J2; lb=-1.0, ub=1.0); β=1.0, μ=0.0); δt=0.25, rtol=0.0, t=1.25)
	@test xf.G₋₋.ηⱼₖ == conj.(xf.G₊₊.ηₖⱼ) && xf.G₋₋.ηₖⱼ == conj.(xf.G₊₊.ηⱼₖ)
end

@testset "无穷温窗：复值谱实轴——cache 存四个独立向量（N3）" begin
	# 复值谱（Bogoliubov 折叠谱 uv）上「两向量 + 共轭推导」与有限核 fermionic_Δt 差 O(1e-2)；
	# 四向量与有限核前缀逐位相同。实谱上两种做法逐位相同（共轭推导差 0.0）
	n, δt = 6, 0.25
	fc = IFD.get_all_fs(semicircular(), 0.2 + 0.45im)[2]
	"QuAPI 字面两向量 + 共轭推导"
	_inft_literal(x) = Dict((:+, :+) => CorrelationMatrix(copy(x.ηⱼₖ), copy(x.ηₖⱼ)),
							(:+, :-) => CorrelationMatrix(.-conj.(x.ηₖⱼ), .-x.ηₖⱼ),
							(:-, :+) => CorrelationMatrix(.-x.ηⱼₖ, .-conj.(x.ηⱼₖ)),
							(:-, :-) => CorrelationMatrix(conj.(x.ηₖⱼ), conj.(x.ηⱼₖ)))
	for (tag, spec, β, μ, gap) in (("复谱", fc, 2.0, 0.3, 1.0e-3), ("实谱", semicircular(), 2.0, 0.3, 0.0))
		bath = Bath(Fermion, spec; β=β, μ=μ)
		x = @test_logs (:warn, r"can not decay") infinite_Δt(bath; δt=δt, rtol=0.0, t=(n - 1) * δt)
		inf = RealCorrelationFunction(x)
		fin = fermionic_Δt(spec; β=β, N=n, t=n * δt, μ=μ)
		@test all(_inft_pfx(branch(inf, b1, b2), branch(fin, b1, b2), n) for b1 in (:+, :-), b2 in (:+, :-))
		lit = _inft_literal(x)
		dev = maximum(max(maximum(abs, lit[(b1, b2)].ηⱼₖ .- branch(fin, b1, b2).ηⱼₖ[1:n]),
						  maximum(abs, lit[(b1, b2)].ηₖⱼ .- branch(fin, b1, b2).ηₖⱼ[1:n]))
					  for b1 in (:+, :-), b2 in (:+, :-))
		if gap > 0
			@test dev > gap                                     # 实测 2.7e-2：共轭推导在复谱上错
		else
			@test dev == 0.0
		end
	end
end

@testset "无穷温窗：branch 副本与转换构造器（N9）" begin
	bath = discretefermionicvacuum([1.0], [0.5]; μ=0.0)
	x = @test_logs (:warn, r"can not decay") infinite_Δt(bath; δt=0.1, rtol=0.0, t=2.0)
	@test IFD.current_size(x) == 21 && IFD.current_time(x) == 21 * 0.1     # 帽 = t/δt + 1 个 lag
	inf = RealCorrelationFunction(x)
	for b1 in (:+, :-), b2 in (:+, :-)
		b = branch(x, b1, b2)
		@test b == branch(inf, b1, b2)                            # cache 的四支 ≡ 标准容器的四支（逐位）
		@test b == branch(x; b1=b1, b2=b2)                        # 关键字形
		@test b !== branch(x, b1, b2)                             # 每次调用新对象
		for v in (b.ηⱼₖ, b.ηₖⱼ)                                   # 副本：不与 cache 的向量共享存储
			@test all(v !== u for u in (x.G₊₊.ηⱼₖ, x.G₊₊.ηₖⱼ, x.G₋₋.ηⱼₖ, x.G₋₋.ηₖⱼ))
		end
	end
	@test_throws ArgumentError branch(x, :τ, :+)
	@test_throws ArgumentError branch(x, :+, :τ)
	@test x.ηⱼₖ === x.G₊₊.ηⱼₖ && x.ηₖⱼ === x.G₊₊.ηₖⱼ              # QuAPI 同名字段 = (+,+) 块两半的别名
	# 转换构造器的统计随浴
	xi = @test_nowarn infinite_Δτ(bath; δτ=0.2)
	yi = @test_logs (:warn, r"can not decay") infinite_Δτ(BosonicVacuum(Leggett()); δτ=0.1, rtol=0.0, β=0.5)
	yb = @test_logs (:warn, r"can not decay") infinite_Δt(bosonicbath(Leggett(); β=2.0); δt=0.25, rtol=0.0, t=1.25)
	@test particletype(typeof(ImagCorrelationFunction(xi))) == Fermion
	@test particletype(typeof(inf)) == Fermion
	@test particletype(typeof(ImagCorrelationFunction(yi))) == Boson
	@test particletype(typeof(RealCorrelationFunction(yb))) == Boson
	@test ImagCorrelationFunction(xi).data == Δτ(bath; N=IFD.current_size(xi), δτ=0.2).data
end

@testset "无穷温窗：InfiniteTEMPO 实轴消费面（N10）" begin
	# InfiniteTEMPO/src/correlations.jl 对后端的实轴用法（QuAPI → 本包）：四块位置参数构造
	# RealCorrelationFunction{P}(branch(x, :+, :+), …) 通过统一约定校验且四块原样透传（InfiniteTEMPO 注释
	# 「cache 的 branch 已带 Keldysh 跨支负号，不能再取负」的前提）；关键字 rtol / t 透传
	n, δt = 7, 0.2
	for (tag, bath) in (("Leggett β=2", bosonicbath(Leggett(); β=2.0, μ=0.0)),
						("Ohmic 型 β=0.5", bosonicbath(spectrum(ω -> 0.2 * ω * exp(-(ω / 2)^2); lb=0.0, ub=4.0); β=0.5)),
						("Leggett 真空 μ=-0.3", BosonicVacuum(Leggett(); μ=-0.3)),
						("离散真空", discretebosonicvacuum([1.0], [0.5])))
		x = @test_logs (:warn, r"can not decay") infinite_Δt(bath; δt=δt, rtol=0.0, t=(n - 1) * δt)
		bl = Dict((b1, b2) => branch(x, b1, b2) for b1 in (:+, :-), b2 in (:+, :-))
		rc = RealCorrelationFunction{Boson}(bl[(:+, :+)], bl[(:+, :-)], bl[(:-, :+)], bl[(:-, :-)])
		@test all(branch(rc, b1, b2) == bl[(b1, b2)] for b1 in (:+, :-), b2 in (:+, :-))
		conv = RealCorrelationFunction(x)
		@test all(branch(conv, b1, b2) == bl[(b1, b2)] for b1 in (:+, :-), b2 in (:+, :-))
		@test rc == conv
	end
	# 关键字透传：只给 rtol 的常用形，与给 rtol + t 的一致
	bb = bosonicbath(spectrum(ω -> 0.2 * ω * exp(-(ω / 2)^2); lb=0.0, ub=4.0); β=1.0)
	x = @test_logs (:warn, r"can not decay") infinite_Δt(bb; δt=0.1, rtol=1.0e-8)
	@test IFD.current_size(x) == 2001
	x = @test_logs (:warn, r"can not decay") infinite_Δt(bb; δt=0.1, rtol=1.0e-8, t=200)
	@test IFD.current_size(x) == 2001
	x = @test_logs (:warn, r"can not decay") infinite_Δt(bb; δt=0.1, rtol=0.0, t=1.0)
	@test IFD.current_size(x) == 11
end

@testset "无穷温窗实轴：后半窗持续 + 回裁（振荡近零点不误判）" begin
	# 谱离零有隙 ⟹ 包络可衰减；频带 [1,3] ⟹ 包络有振荡近零点（单 lag 规则会误判）
	J(ω) = 0.2 * sqrt(max(1 - (ω - 2)^2, 0.0)) / π
	bath = bosonicbath(spectrum(J; lb=1.0, ub=3.0); β=1.0, μ=0.0)
	rtol = 1.0e-2
	amp(c, k) = max(abs(c.G₊₊.ηⱼₖ[k+1]), abs(c.G₊₊.ηₖⱼ[k+1]), abs(c.G₋₋.ηⱼₖ[k+1]), abs(c.G₋₋.ηₖⱼ[k+1]))
	tK = Float64[]
	for (δt, nodes, K1) in zip((0.2, 0.1, 0.05), (31, 62, 123), (18, 35, 70))
		x = @test_nowarn infinite_Δt(bath; δt=δt, rtol=rtol, t=20.0)       # 判据命中，无帽告警
		n = IFD.current_size(x); m = n - 1; thr = rtol * δt^2              # m = 最后一个保留的 lag
		@test n == nodes
		full = @test_logs (:warn, r"can not decay") infinite_Δt(bath; δt=δt, rtol=0.0, t=(2m) * δt)   # 同一序列长到 lag 2m
		@test _inft_pfx(branch(x, :+, :+), branch(full, :+, :+), n)         # 回裁不动保留部分（逐位）
		@test amp(x, m) > thr && all(amp(full, k) <= thr for k in (m+1):2m) # 末保留 lag 仍超标；其后直到 2m 全 ≤ 阈值
		@test findfirst(k -> amp(full, k) <= thr, 1:2m) == K1               # 单 lag 规则会停在更早的近零点
		push!(tK, m * δt)
	end
	# 实测 31 / 62 / 123 节点 ⟹ t_K = 6.0 / 6.1 / 6.1；单 lag 首达 lag = 18 / 35 / 70，其后还有 10 / 20 / 39 个 lag 超标
	@test maximum(abs, tK .- tK[end]) <= 0.2
	# 续长：同一 rtol 幂等（重算被裁的半窗后停回原处）；更小 rtol 继续增长
	x = @test_nowarn infinite_Δt(bath; δt=0.1, rtol=rtol, t=20.0)
	n = IFD.current_size(x)
	@test @test_nowarn(IFD.compute!(x; rtol=rtol, t=20.0)) == n
	@test IFD.compute!(x; rtol=1.0e-3, t=100.0) > n
end
