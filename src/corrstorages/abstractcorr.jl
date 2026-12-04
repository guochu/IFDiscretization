"""
    abstract type AbstractCorrelationFunction{P<:AbstractParticle}

Abstract supertype of all correlation-function containers used to build the
Feynman-Vernon influence functional of QuAPI.  The first type parameter `P`
(`Fermion`/`Boson`, re-exported from ImpurityModelBase) fixes the statistics
the container was discretized for:  `P` cannot be inferred from the stored
data (the same Toeplitz vectors are legal for both statistics), so every
construction must state it — `ImagCorrelationFunction{Fermion}(...)` etc.
Query it with `particletype`.

Concrete subtypes store the discretized hybridization function Δ (the bath
correlation function) on the relevant contour.  Following the package-wide
convention, the minus sign of the influence-functional exponent is absorbed
into Δ, i.e. the discretized influence functional reads

    I[ψ̄, ψ] = exp[Σᵢⱼ ψ̄ᵢ Δᵢⱼ ψⱼ].

Target contract (2026-12-04): `branch(x; b1, b2)` returns the block exactly
as it enters the IF exponent — downstream consumers need no statistics-
dependent sign handling.  Cross-branch fermionic blocks carry the Keldysh
relative minus signs; the fermionic mixed-contour τ↔rt blocks are `+i·ζ`
where the bosonic ones are `-i·ζ`.

All subtypes must implement `size` and `branch`:

- `size(x)`:  the number of contour nodes along each branch;
- `branch(x; b1, b2)`:  the branch sub-block as an `AbstractMatrix`.
"""
abstract type AbstractCorrelationFunction{P<:AbstractParticle} end

import ImpurityModelBase: particletype

"容器的粒子类型（统计）：首参数 `P`；BCS 容器恒 `Fermion`（见 bcscorr.jl）。"
particletype(::Type{<:AbstractCorrelationFunction{P}}) where {P<:AbstractParticle} = P


Base.size(x::AbstractCorrelationFunction, i::Int...) = error("size not defined for correlation type $(typeof(x))")

"""
    branch(x::AbstractCorrelationFunction; b1::Symbol, b2::Symbol)

Return the branch sub-block Δ[b1,b2] of the hybridization function as an
`AbstractMatrix`; its `(i, j)` element is the matrix element Δᵢⱼ.

Valid branch labels are `:τ` for imaginary time, `:+`/`:-` for real time and
all three for mixed time; unknown labels raise an `ArgumentError`.
"""
branch(x::AbstractCorrelationFunction; b1::Symbol=:τ, b2::Symbol=:τ) = error("branch not defined for correlation type $(typeof(x))")


Base.:-(A::AbstractCorrelationFunction, B::AbstractCorrelationFunction) = A + (-B)