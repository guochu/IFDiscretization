# utility.jl —— 杂项工具：fermion_Δiw_to_Δτ（自 QuAPI/src/imagtime/imagtime.jl 拆出）
#             + gauss_legendre（自 QuAPI/exactif/volterra.jl 拷入，exact API 共用）

"""
    fermion_Δiw_to_Δτ(Δiw::AbstractVector{<:Number}; β::Real, N::Int)
    -> ImagCorrelationFunction{Fermion}

Convert a hybridization function given in the Matsubara-frequency domain to
the discrete imaginary-time hybridization matrix Δ[τᵢ, τⱼ].

**Fermionic only** (both in name and in the returned container): `Δiw` holds
the values Δ(iωₙ) at the first `length(Δiw)` fermionic Matsubara frequencies
`ifrequencies(β, n)` = (2n−1)π/β (an even number of values).  Feeding values
sampled on bosonic frequencies is not detected — the sum below is silently
wrong for them.

The discrete Fourier transform

    Δ(τ) = Σₙ -(2/β) Δ(iωₙ) (1 - cos(ωₙ δτ)) e^{-iωₙ k δτ} / ωₙ²

is evaluated on a grid of `N` steps δτ = β/N (detailed derivation in the
author's notes, `docs/quapi.pdf`, not distributed with the repository),
returning an `ImagCorrelationFunction{Fermion}` wrapping a real
`CorrelationMatrix`.  The imaginary part is checked to vanish to numerical
precision, and an `error` is raised otherwise.

Arguments:
- `Δiw`:  hybridization values at the fermionic Matsubara frequencies (even length);
- `β`:  the inverse temperature;
- `N`:  number of imaginary-time steps, δτ = β/N.
"""
function fermion_Δiw_to_Δτ(Δiw::AbstractVector{<:Number}; β::Real, N::Int)
    iseven(length(Δiw)) || throw(ArgumentError("even number of frequencies expected"))
    δτ = β/N
    nmax = div(length(Δiw), 2) - 1

    ηⱼₖ = zeros(ComplexF64, N)
    ηₖⱼ = zeros(ComplexF64, N)

    for (i, ωₙ) in enumerate(ifrequencies(β, nmax))
        a = -(2/(β*ωₙ^2)) * Δiw[i] * (1 - cos(ωₙ * δτ))
        ηⱼₖ[1] += a / 2
        ηₖⱼ[1] += a / 2
        for k in 1:N-1
            ηⱼₖ[k+1] += a * exp(-im*ωₙ*k*δτ)
            ηₖⱼ[k+1] += a * exp(im*ωₙ*k*δτ)
        end
    end
    for i in 1:N
        (abs(imag(ηⱼₖ[i])) < 1.0e-8) || error("imag part of ηⱼₖ[$i]=$(imag(ηⱼₖ[i])) is nonzero")
        (abs(imag(ηₖⱼ[i])) < 1.0e-8) || error("imag part of ηₖⱼ[$i]=$(imag(ηₖⱼ[i])) is nonzero")
    end

    ImagCorrelationFunction{Fermion}(CorrelationMatrix{Float64}(real(ηⱼₖ), real(ηₖⱼ)))
end

"Gauss–Legendre 节点/权重（Golub–Welsch：对称三对角 Jacobi 矩阵本征求解）。
← QuAPI/exactif/volterra.jl 原样拷入；exact API 三统计共用（GL-M 求积）。"
function gauss_legendre(n::Int)
    n == 1 && return [0.0], [2.0]
    β = [0.5 / sqrt(1 - 1 / (2 * k)^2) for k in 1:n-1]
    F = eigen(SymTridiagonal(zeros(n), β))
    return F.values, 2 .* (F.vectors[1, :] .^ 2)
end
