println("------------------------------------")
println("|        Mixed-time Δτ             |")
println("------------------------------------")

# ← QuAPI/test/api/mixedtime.jl 移植：去掉 deprecated 对照块



@testset "fermionic Δm" begin
	β = 2
	for f in (semicircular(), DiracDelta(ω=0.5))
		for μ in (-0.3, 0, 0.3)
			x = fermionic_Δm(f, β=β, t=2, Nt=4, Nτ=5, μ=μ)

			z = transpose(x)
			for b1 in (:+, :-, :τ)
				k1 = ifelse(b1 == :τ, isize(z), rsize(z))
				for b2 in (:+, :-, :τ)
					k2 = ifelse(b2 == :τ, isize(z), rsize(z))
					for i in 1:k1, j in 1:k2
						@test branch(x; b1=b1, b2=b2)[i, j] == branch(z; b1=b2, b2=b1)[j, i]
					end
				end
			end
		end
	end

	f1, f2 = semicircular(t=1), semicircular(t=2)
	μ = 0.23
	x = fermionic_Δm(f1, β=β, t=2, Nt=4, Nτ=5, μ=μ)
	y = fermionic_Δm(f2, β=β, t=2, Nt=4, Nτ=5, μ=μ)

	z = x - y

	for b1 in (:+, :-, :τ)
		k1 = ifelse(b1 == :τ, isize(z), rsize(z))
		for b2 in (:+, :-, :τ)
			k2 = ifelse(b2 == :τ, isize(z), rsize(z))
			for i in 1:k1, j in 1:k2
				@test branch(z; b1=b1, b2=b2)[i, j] ≈ branch(x; b1=b1, b2=b2)[i, j] - branch(y; b1=b1, b2=b2)[i, j]
			end
		end
	end
end


@testset "bosonic Δm" begin
	β = 2
	for f in (Leggett(), DiracDelta(ω=0.5))
		for μ in (-0.3, 0)
			x = bosonic_Δm(f, β=β, t=1, Nt=2, Nτ=5, μ=μ)

			z = transpose(x)
			for b1 in (:+, :-, :τ)
				k1 = ifelse(b1 == :τ, isize(z), rsize(z))
				for b2 in (:+, :-, :τ)
					k2 = ifelse(b2 == :τ, isize(z), rsize(z))
					for i in 1:k1, j in 1:k2
						@test branch(x; b1=b1, b2=b2)[i, j] == branch(z; b1=b2, b2=b1)[j, i]
					end
				end
			end
		end
	end

	f1, f2 = Leggett(), Leggett(d=2)
	μ = -0.2
	x = bosonic_Δm(f1, β=β, t=1, Nt=2, Nτ=5, μ=μ)
	y = bosonic_Δm(f2, β=β, t=1, Nt=2, Nτ=5, μ=μ)
	z = x + y
	for b1 in (:+, :-, :τ)
		k1 = ifelse(b1 == :τ, isize(z), rsize(z))
		for b2 in (:+, :-, :τ)
			k2 = ifelse(b2 == :τ, isize(z), rsize(z))
			for i in 1:k1, j in 1:k2
				@test branch(z; b1=b1, b2=b2)[i, j] ≈ branch(x; b1=b1, b2=b2)[i, j] + branch(y; b1=b1, b2=b2)[i, j] 
			end
		end
	end
end

@testset "Δm bath convenience" begin
	β = 2
	fb = fermionicbath(semicircular(), β=β, μ=0)
	@test Δm(fb, Nt=4, Nτ=5, t=2) ≈ fermionic_Δm(semicircular(), β=β, Nt=4, Nτ=5, t=2, μ=0) atol=1.0e-8

	bb = bosonicbath(Leggett(), β=β, μ=0)
	@test Δm(bb, Nt=2, Nτ=5, t=1) ≈ bosonic_Δm(Leggett(), β=β, Nt=2, Nτ=5, t=1, μ=0) atol=1.0e-8
end
println("------------------------------------")
println("|   Δm ↔ Δτ/Δt branch alignment    |")
println("------------------------------------")

# Cross-contour consistency of the frozen kernels: the imaginary branch of the
# mixed (Kadanoff-Baym) contour correlation must reproduce the pure
# imaginary-time kernel, and the four real-time branch combinations must
# reproduce the pure real-time kernel blocks (up to the documented Keldysh
# relative signs, which differ between statistics).  All equalities hold to
# quadrature determinism — the same cell weights are evaluated on both sides.
# μ = 0 only: at μ ≠ 0 the τ sector uses different (but individually
# consistent) μ conventions in fermionic_Δτ (spectrumshift) and the Δm τ
# branch (direct μ in the kernel), so the two are not expected to coincide.
@testset "fermionic Δm ↔ Δτ/Δt alignment" begin
	β = 2
	for f in (semicircular(), DiracDelta(ω=0.5))
		begin
			μ = 0
			dm = fermionic_Δm(f, β=β, t=2, Nt=4, Nτ=5, μ=μ)
			dτ = fermionic_Δτ(f, β=β, N=5, μ=μ)
			dt = fermionic_Δt(f, β=β, t=2, N=4, μ=μ)
			# τ branch ≡ imaginary-time kernel
			ξ = branch(dm, b1=:τ, b2=:τ)
			@test ξ.ηⱼₖ ≈ dτ.data.ηⱼₖ atol=1.0e-12
			@test ξ.ηₖⱼ ≈ dτ.data.ηₖⱼ atol=1.0e-12
			# real branches ≡ real-time kernel blocks — unified convention on
			# both sides, all four branches match directly (the historical
			# relative minus of the fermionic cross branches is now inside
			# the Δt blocks themselves)
			@test branch(dm, b1=:+, b2=:+).ηⱼₖ ≈ branch(dt, :+, :+).ηⱼₖ atol=1.0e-12
			@test branch(dm, b1=:+, b2=:+).ηₖⱼ ≈ branch(dt, :+, :+).ηₖⱼ atol=1.0e-12
			@test branch(dm, b1=:+, b2=:-).ηⱼₖ ≈ branch(dt, :+, :-).ηⱼₖ atol=1.0e-12
			@test branch(dm, b1=:+, b2=:-).ηₖⱼ ≈ branch(dt, :+, :-).ηₖⱼ atol=1.0e-12
			@test branch(dm, b1=:-, b2=:+).ηⱼₖ ≈ branch(dt, :-, :+).ηⱼₖ atol=1.0e-12
			@test branch(dm, b1=:-, b2=:+).ηₖⱼ ≈ branch(dt, :-, :+).ηₖⱼ atol=1.0e-12
			@test branch(dm, b1=:-, b2=:-).ηⱼₖ ≈ branch(dt, :-, :-).ηⱼₖ atol=1.0e-12
			@test branch(dm, b1=:-, b2=:-).ηₖⱼ ≈ branch(dt, :-, :-).ηₖⱼ atol=1.0e-12
		end
	end
end

@testset "bosonic Δm ↔ Δτ/Δt alignment" begin
	β = 2
	for f in (Leggett(), DiracDelta(ω=0.5))
		begin
			μ = 0
			dm = bosonic_Δm(f, β=β, t=2, Nt=4, Nτ=5, μ=μ)
			dτ = bosonic_Δτ(f, β=β, N=5, μ=μ)
			dt = bosonic_Δt(f, β=β, t=2, N=4, μ=μ)
			ξ = branch(dm, b1=:τ, b2=:τ)
			@test ξ.ηⱼₖ ≈ dτ.data.ηⱼₖ atol=1.0e-12
			@test ξ.ηₖⱼ ≈ dτ.data.ηₖⱼ atol=1.0e-12
			# unified convention on both sides: all four branches match
			@test branch(dm, b1=:+, b2=:+).ηⱼₖ ≈ branch(dt, :+, :+).ηⱼₖ atol=1.0e-12
			@test branch(dm, b1=:+, b2=:+).ηₖⱼ ≈ branch(dt, :+, :+).ηₖⱼ atol=1.0e-12
			@test branch(dm, b1=:+, b2=:-).ηⱼₖ ≈ branch(dt, :+, :-).ηⱼₖ atol=1.0e-12
			@test branch(dm, b1=:+, b2=:-).ηₖⱼ ≈ branch(dt, :+, :-).ηₖⱼ atol=1.0e-12
			@test branch(dm, b1=:-, b2=:+).ηⱼₖ ≈ branch(dt, :-, :+).ηⱼₖ atol=1.0e-12
			@test branch(dm, b1=:-, b2=:+).ηₖⱼ ≈ branch(dt, :-, :+).ηₖⱼ atol=1.0e-12
			@test branch(dm, b1=:-, b2=:-).ηⱼₖ ≈ branch(dt, :-, :-).ηⱼₖ atol=1.0e-12
			@test branch(dm, b1=:-, b2=:-).ηₖⱼ ≈ branch(dt, :-, :-).ηₖⱼ atol=1.0e-12
		end
	end
end

# μ 约定注记（2026-11-20 审计）：Δm 与 Δt 同款——μ 只进占据因子
# （fermidirac(β, ε−μ) 的 g₁/g₂），谱不 shift、载流子裸 ε/τ 因子；τ 腿的
# hⱼₖ 族以 μ 显式进 g 因子（同 fⱼₖ_i 族、非 spectrumshift 路线）。
# 本路线不消费 spectrumshift，与 DiracDelta/DiscreteSpectrum 的方向修复无关；
# μ ≠ 0 的值级锚目前缺失（历史现状），如需固化另立 ED 参照守卫。


@testset "τ↔rt 块符号钉（N2，2026-12-04 statistics-parameter plan §4.3）：费米 +i·ζ / 玻色 −i·ζ，对独立求积" begin
	# 混合轴的统计相关相对号在装配期写进容器存储（branch 块即 IF 指数系数）。
	# 独立参照 = 装配用的 lₖⱼ 求积原函数（fermionic_Δm 存 +im·ζₖⱼ、bosonic_Δm 存
	# −im·ζₖⱼ——两函数装配式逐字相同、唯此号相反，不可合并去重）。
	β = 2.0
	Nt, Nτ = 4, 5
	δt, δτ = 2.0 / Nt, β / Nτ
	# 费米谱面（含复值谱）；玻色 BE 分布要求 ε > μ ⟹ 只用正支撑谱、μ ≤ 0
	#（同 bosonic Δm 既有测试面）
	for μ in (-0.3, 0.3), (tag, f) in (("real", semicircular()),
	                                   ("dirac", DiracDelta(ω=0.5)),
	                                   ("complex", IFD.get_all_fs(semicircular(), 0.2 + 0.45im)[2]))
		xf = fermionic_Δm(f, β=β, t=2.0, Nt=Nt, Nτ=Nτ, μ=μ)
		for k in 1:Nt+1, j in 1:Nτ
			@test branch(xf; b1=:+, b2=:τ)[k, j] ≈
			      im * quadgkwrapper(IFD._fermionic_lₖⱼ_disperse(f, identity, β, μ, k - 1, j - 1, δt, δτ)) atol=1.0e-12
			@test branch(xf; b1=:τ, b2=:+)[j, k] ≈
			      im * quadgkwrapper(IFD._fermionic_lⱼₖ_disperse(f, identity, β, μ, j - 1, k - 1, δt, δτ)) atol=1.0e-12
		end
		@test branch(xf; b1=:-, b2=:τ) == .-branch(xf; b1=:+, b2=:τ)
		@test branch(xf; b1=:τ, b2=:-) == .-branch(xf; b1=:τ, b2=:+)
	end
	for μ in (-0.3, 0.0), f in (bounded(ω -> exp(-ω), 0.5, 3.0), DiracDelta(ω=0.5))
		xb = bosonic_Δm(f, β=β, t=2.0, Nt=Nt, Nτ=Nτ, μ=μ)
		for k in 1:Nt+1, j in 1:Nτ
			# branch(+,τ)[k, j] = G₊τ[k, j] = −im·ζₖⱼ[k, j]（ζₖⱼ[k,j] = quadgkwrapper(lₖⱼ(k-1, j-1))）
			@test branch(xb; b1=:+, b2=:τ)[k, j] ≈
			      -im * quadgkwrapper(IFD._bosonic_lₖⱼ_disperse(f, identity, β, μ, k - 1, j - 1, δt, δτ)) atol=1.0e-12
			@test branch(xb; b1=:τ, b2=:+)[j, k] ≈
			      -im * quadgkwrapper(IFD._bosonic_lⱼₖ_disperse(f, identity, β, μ, j - 1, k - 1, δt, δτ)) atol=1.0e-12
		end
		@test branch(xb; b1=:-, b2=:τ) == .-branch(xb; b1=:+, b2=:τ)
		@test branch(xb; b1=:τ, b2=:-) == .-branch(xb; b1=:τ, b2=:+)
	end
end
