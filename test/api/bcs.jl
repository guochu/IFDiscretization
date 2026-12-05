println("------------------------------------")
println("|           BCS Δτ Δt Δm           |")
println("------------------------------------")


@testset "Imaginary time" begin
	atol = 1.0e-8
	β = 5
	μ = 0
	for f in (Leggett(), DiracDelta(ω=0.5))
		corr1 = fermionic_Δτ(f, β=β, N=10, μ=μ)
		corr2 = bcs_Δτ(f, β=β, N=10, μ=μ, Δ=complex(0))
		@test corr2[true, true] === corr2[:↑, :↓] === corr2.ud === corr2.cc
		@test corr2[true, false] === corr2[:↑, :↑] === corr2.uu === corr2.cn
		@test corr2[false, true] === corr2[:↓, :↓] === corr2.dd === corr2.nc
		@test corr2[false, false] === corr2[:↓, :↑] === corr2.du === corr2.nn
		@test corr1 ≈ corr2[true, false] atol=atol
		@test corr1 ≈ -transpose(corr2[false, true]) atol=atol
		@test iszero(corr2[true, true])
		@test iszero(corr2[false, false])
	end
end



@testset "Real time" begin
	atol = 1.0e-8
	β = 5
	μ = 0
	for f in (semicircular(), DiracDelta(ω=0.5))
		x = fermionic_Δt(f, β=β, t=2, N=10, μ=μ)
		y = bcs_Δt(f, β=β, t=2, N=10, μ=μ)

		@test x ≈ y[true, false] atol=atol
		@test x ≈ -transpose(y[false, true]) atol=atol
		@test iszero(y[true, true])
		@test iszero(y[false, false])
	end
end


@testset "Mixed time" begin
	atol = 1.0e-8
	β = 2
	μ = 0
	for f in (semicircular(), DiracDelta(ω=0.5))
		x = fermionic_Δm(f, β=β, t=2, Nt=4, Nτ=5, μ=μ)
		y = bcs_Δm(f, β=β, t=2, Nt=4, Nτ=5, μ=μ)

		@test x ≈ y[true, false] atol=atol
		@test x ≈ -transpose(y[false, true]) atol=atol
		@test iszero(y[true, true])
		@test iszero(y[false, false])
	end
end

@testset "BCS bath convenience" begin
	atol = 1.0e-8
	β = 5
	μ = 0
	Δ = 0.5
	for f in (semicircular(), DiracDelta(ω=0.5))
		bath = bcsbath(f, β=β, μ=μ, Δ=Δ)

		x = Δτ(bath, N=10)
		y = bcs_Δτ(f, β=β, N=10, μ=μ, Δ=Δ)
		@test x.uu ≈ y.uu atol=atol
		@test x.ud ≈ y.ud atol=atol
		@test x.du ≈ y.du atol=atol
		@test x.dd ≈ y.dd atol=atol

		x = Δt(bath, N=10, t=2)
		y = bcs_Δt(f, β=β, N=10, t=2, μ=μ, Δ=Δ)
		@test x.uu ≈ y.uu atol=atol
		@test x.ud ≈ y.ud atol=atol
		@test x.du ≈ y.du atol=atol
		@test x.dd ≈ y.dd atol=atol

		x = Δm(bath, Nt=4, Nτ=5, t=2)
		y = bcs_Δm(f, β=β, Nt=4, Nτ=5, t=2, μ=μ, Δ=Δ)
		@test x.uu ≈ y.uu atol=atol
		@test x.ud ≈ y.ud atol=atol
		@test x.du ≈ y.du atol=atol
		@test x.dd ≈ y.dd atol=atol
	end
end
println("------------------------------------")
println("|   BCS Δm ↔ Δτ/Δt alignment       |"
)
println("------------------------------------")

# Cross-contour consistency for the superconducting bath: per flavor block, the
# imaginary branch of bcs_Δm must reproduce bcs_Δτ and the real branch
# combinations must reproduce bcs_Δt (fermionic Keldysh relative signs).  The
# complex-Δ case guards the un-conjugated backward-sector storage: with a
# conjugated backward route the anomalous (ud/du) components of the (+,−),
# (−,+) and (−,−) combinations would pick up conj(weight) and fail here.
@testset "bcs Δm ↔ Δτ/Δt alignment" begin
	atol = 1.0e-12
	β, μ = 2, 0
	for Δ in (0.5, 0.2 + 0.45im)
		for f in (semicircular(), DiracDelta(ω=0.5))
			dm = bcs_Δm(f, β=β, Nτ=5, t=2, Nt=4, μ=μ, Δ=Δ)
			dτ = bcs_Δτ(f, β=β, N=5, μ=μ, Δ=Δ)
			dt = bcs_Δt(f, β=β, N=4, t=2, μ=μ, Δ=Δ)
			for nm in (:uu, :ud, :du, :dd)
				mblk, τblk, tblk = getproperty(dm, nm), getproperty(dτ, nm), getproperty(dt, nm)
				# τ branch ≡ imaginary-time kernel
				ξ = branch(mblk, b1=:τ, b2=:τ)
				@test ξ.ηⱼₖ ≈ τblk.data.ηⱼₖ atol=atol
				@test ξ.ηₖⱼ ≈ τblk.data.ηₖⱼ atol=atol
				# real branches ≡ real-time kernel blocks (fermionic Keldysh signs)
				@test branch(mblk, b1=:+, b2=:+).ηⱼₖ ≈ branch(tblk, :+, :+).ηⱼₖ atol=atol
				@test branch(mblk, b1=:+, b2=:+).ηₖⱼ ≈ branch(tblk, :+, :+).ηₖⱼ atol=atol
				@test branch(mblk, b1=:+, b2=:-).ηⱼₖ ≈ branch(tblk, :+, :-).ηⱼₖ atol=atol
				@test branch(mblk, b1=:+, b2=:-).ηₖⱼ ≈ branch(tblk, :+, :-).ηₖⱼ atol=atol
				@test branch(mblk, b1=:-, b2=:+).ηⱼₖ ≈ branch(tblk, :-, :+).ηⱼₖ atol=atol
				@test branch(mblk, b1=:-, b2=:+).ηₖⱼ ≈ branch(tblk, :-, :+).ηₖⱼ atol=atol
				@test branch(mblk, b1=:-, b2=:-).ηⱼₖ ≈ branch(tblk, :-, :-).ηⱼₖ atol=atol
				@test branch(mblk, b1=:-, b2=:-).ηₖⱼ ≈ branch(tblk, :-, :-).ηₖⱼ atol=atol
			end
		end
	end
end

# ---------------------------------------------------------------------------
# 无穷温窗（infinite_Δτ / infinite_Δt 的 BCS 方法；src/infinitetime/bcs.jl，2026-12-05）。
# QuAPI 的 BCS infinitetime 是两个空文件——这里是按有限核 bcs_Δτ / bcs_Δt 的组合规则补齐的：
# 四个 Bogoliubov 折叠谱各自逐 lag 增长（fermionic_Δτ / Δt 的同一批求积 + 色散 ε → sqrt(ε² + |Δ|²)），
# 转换走 _bcs_corr 原样 ⟹ 帽绑定的 cache ≡ 同窗有限核前缀（逐位）。虚轴入口只收零温浴（bcsvacuum）。
# （plan/infinitetime-port-plan.md §5.3 N4 / N5；逐位前缀比较的 n 取 2 的幂）
# ---------------------------------------------------------------------------

@testset "无穷温窗 BCS：虚轴帽绑定 ≡ 有限 bcs_Δτ 前缀（逐位；N4）" begin
	m, δτ = 8, 0.2
	J2(ω) = 0.2 * sqrt(max(1 - ω^2, 0.0)) / π
	for (tag, bath) in (("BCS 真空 分立模 Δ=0.6", bcsvacuum(DiracDelta(ω=1.0, α=0.5); Δ=0.6, μ=0.0)),
						("BCS 真空 分立模 复 Δ", bcsvacuum(DiracDelta(ω=1.0, α=0.5); Δ=0.3 + 0.4im, μ=0.0)),
						("BCS 真空 分立模 Δ=0.6 μ=0.3", bcsvacuum(DiracDelta(ω=1.0, α=0.5); Δ=0.6, μ=0.3)),
						("BCS 真空 连续谱 μ=0.2", bcsvacuum(spectrum(J2; lb=-1.0, ub=1.0); Δ=0.6, μ=0.2)))
		x = @test_logs (:warn, r"can not decay") infinite_Δτ(bath; δτ=δτ, atol=0.0, β=(m - 1) * δτ)
		c = BCSCorrelationFunction(x)
		fin = Δτ(bath; N=m, δτ=δτ)
		@test IFD.current_size(x) == m
		@test IFD.current_temperature(x) == m * δτ
		for s in (:uu, :ud, :du, :dd)
			cb, fb = getproperty(c, s), getproperty(fin, s)
			@test _inft_pfx(cb.data, fb.data, m)
			@test eltype(cb.data) == eltype(fb.data)
		end
	end
	# 缺省 atol：零温虚时核指数衰减 ⟹ 判据命中、无帽告警；全窗 ≡ 同长有限核
	bath = bcsvacuum(DiracDelta(ω=1.0, α=0.5); Δ=0.6, μ=0.0)
	x = @test_nowarn infinite_Δτ(bath; δτ=δτ)
	@test 1 < IFD.current_size(x) < 100
	c = BCSCorrelationFunction(x)
	fin = Δτ(bath; N=IFD.current_size(x), δτ=δτ)
	@test all(getproperty(c, s).data == getproperty(fin, s).data for s in (:uu, :ud, :du, :dd))
end

@testset "无穷温窗 BCS：实轴帽绑定 ≡ 有限 bcs_Δt 前缀（逐位；N4）" begin
	# 实轴有限 β 与零温都合法（同费米实轴）
	n, δt = 8, 0.1
	asym = spectrum(ω -> 0.3 * sqrt(max(1 - (ω - 0.2)^2, 0.0)) / π; lb=-0.8, ub=1.2)
	for (tag, bath) in (("β=1 连续谱 Δ=0.6", bcsbath(fermionicbath(asym; β=1.0, μ=0.0), Δ=0.6)),
						("β=1 复 Δ", bcsbath(fermionicbath(asym; β=1.0, μ=0.0), Δ=0.3 + 0.4im)),
						("β=1 μ=0.3 非对称谱", bcsbath(fermionicbath(asym; β=1.0, μ=0.3), Δ=0.6)),
						("BCS 真空 μ=0.2", bcsvacuum(asym; Δ=0.6, μ=0.2)))
		x = @test_logs (:warn, r"can not decay") infinite_Δt(bath; δt=δt, atol=0.0, t=(n - 1) * δt)
		c = BCSCorrelationFunction(x)
		fin = Δt(bath; N=n, t=n * δt)
		@test IFD.current_size(x) == n
		@test IFD.current_time(x) == n * δt
		for s in (:uu, :ud, :du, :dd), b1 in (:+, :-), b2 in (:+, :-)
			@test _inft_pfx(branch(getproperty(c, s), b1, b2), branch(getproperty(fin, s), b1, b2), n)
		end
	end
end

@testset "无穷温窗 BCS：味块恒等式与元素类型（N5）" begin
	# 容器级恒等式 dd^{b1b2} ≡ −(uu^{b2b1})ᵀ 逐位（容器转置交换分支）。PH 对称时 dd 与 uu 数值相同，
	# μ≠0 / 谱不对称时不同——下游核的 ↓↓ 键取的是 corr.uu，不是 corr.dd
	n, δt = 8, 0.1
	sym = spectrum(ω -> 0.3 * sqrt(max(1 - ω^2, 0.0)) / π; lb=-1.0, ub=1.0)
	asym = spectrum(ω -> 0.3 * sqrt(max(1 - (ω - 0.2)^2, 0.0)) / π; lb=-0.8, ub=1.2)
	for (tag, bath, scale) in (("PH 对称 μ=0", bcsbath(fermionicbath(sym; β=1.0, μ=0.0), Δ=0.6), 1.0e-12),
							   ("μ=0.3 非对称", bcsbath(fermionicbath(asym; β=1.0, μ=0.3), Δ=0.6), 1.0e-5))
		c = BCSCorrelationFunction(@test_logs (:warn, r"can not decay") infinite_Δt(bath; δt=δt, atol=0.0, t=(n - 1) * δt))
		@test all(branch(c.dd, b1, b2) == -transpose(branch(c.uu, b2, b1)) for b1 in (:+, :-), b2 in (:+, :-))
		dev = maximum(maximum(abs, Matrix(branch(c.dd, b1, b2)) .- Matrix(branch(c.uu, b1, b2)))
					  for b1 in (:+, :-), b2 in (:+, :-))
		if scale < 1.0e-6
			@test dev < scale                                     # 实测 2e-19
		else
			@test dev > scale                                     # 实测 2e-4
		end
	end
	# 虚时元素类型随 Δ 的复数性（与有限核 Δτ 一致）：实 Δ → Float64、复 Δ → ComplexF64
	for (Δ, T) in ((0.6, Float64), (0.3 + 0.4im, ComplexF64))
		bath = bcsvacuum(DiracDelta(ω=1.0, α=0.5); Δ=Δ, μ=0.0)
		c = BCSCorrelationFunction(@test_nowarn infinite_Δτ(bath; δτ=0.2))
		fin = Δτ(bath; N=5, δτ=0.2)
		@test all(eltype(getproperty(c, s).data) == T for s in (:uu, :ud, :du, :dd))
		@test all(eltype(getproperty(fin, s).data) == T for s in (:uu, :ud, :du, :dd))
	end
end
