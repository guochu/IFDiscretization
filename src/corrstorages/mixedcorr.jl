"""
    abstract type AbstractMixedCorrelationFunction{P<:AbstractParticle} <: AbstractCorrelationFunction{P} end

Abstract supertype of correlation functions defined on the L-shaped
(Kadanoff-Baym) contour, which combines an imaginary-time branch `:τ` of
`Nτ` nodes and a real-time Keldysh part with branches `:+`/`:-` of `Nt+1`
nodes each.  See `MixedCorrelationFunction` for the concrete implementation.
"""
abstract type AbstractMixedCorrelationFunction{P<:AbstractParticle} <: AbstractCorrelationFunction{P} end

"""
    struct MixedCorrelationFunction{P<:AbstractParticle, A} <: AbstractMixedCorrelationFunction{P}

Correlations on the L-shaped (Kadanoff-Baym) contour, with the same minimal
block storage as `RealCorrelationFunction`:

- `G₊₋::A`, `G₋₊::A` (parametric matrix type `A`, both fields identical
  type) — the two CROSS real-time Keldysh blocks (lesser/greater-type
  correlators, the physically fundamental pair).  The diagonal blocks are
  recovered by `_G₊₊(G₊₋, G₋₊)` / `_G₋₋(G₊₋, G₋₊)` (pure sign
  combinations, exact for arbitrarily complex-valued spectra):

      (+,−) = G₊₋                      (−,+) = G₋₊
      (+,+) = CM(−G₋₊.ηⱼₖ, −G₊₋.ηₖⱼ)   (−,−) = CM(−G₊₋.ηⱼₖ, −G₋₊.ηₖⱼ)

- `G₊τ::Matrix{ComplexF64}` — the (+,τ) cross block, `(Nt+1)×Nτ`;
- `Gτ₊::Matrix{ComplexF64}` — the (τ,+) cross block, `Nτ×(Nt+1)`;
  the two cross blocks are stored as independent inputs (the ζ blocks of the
  construction; they are independent in general — the fermionic
  antisymmetry ζⱼₖ = −ζₖⱼᵀ holds only at μ = 0).  The (−,τ)/(τ,−)
  variants are their negations.
- `Gττ::CorrelationMatrix` — the (τ,τ) block, `Nτ×Nτ` Toeplitz.

**Statistics-dependent relative sign on the τ↔rt blocks** (2026-12-04,
statistics-parameter plan §3.4; written into the storage at assembly time):
`fermionic_Δm` stores `G₊τ = +i·ζₖⱼ`、`Gτ₊ = +i·ζⱼₖ` while `bosonic_Δm`
stores the same quadratures with the opposite sign `−i·ζ` — the block values
returned by `branch` are the IF exponent coefficients as-is, downstream
needs no statistics-dependent sign handling.  The two assembly functions are
literally identical except for this sign; do not merge them.

`branch(x; b1, b2)` with `b1, b2 ∈ (:+, :-, :τ)` returns the corresponding
sub-block; the nine combinations share the IF-exponent semantics of
`AbstractCorrelationFunction`.  Construct as
`MixedCorrelationFunction{P}(G₊₋, G₋₊, G₊τ, Gτ₊, Gττ)` (`P` = `Fermion` /
`Boson`; the two real-time cross blocks must share one matrix type `A`).
"""
struct MixedCorrelationFunction{P<:AbstractParticle, A<:AbstractMatrix{ComplexF64}} <: AbstractMixedCorrelationFunction{P}
    G₊₋::A
    G₋₊::A
    G₊τ::Matrix{ComplexF64}
    Gτ₊::Matrix{ComplexF64}
    Gττ::CorrelationMatrix{ComplexF64}

    MixedCorrelationFunction{P}(G₊₋::A, G₋₊::A,
                                G₊τ::Matrix{ComplexF64}, Gτ₊::Matrix{ComplexF64},
                                Gττ::CorrelationMatrix{ComplexF64}) where {P<:AbstractParticle, A<:AbstractMatrix{ComplexF64}} =
        new{P, A}(G₊₋, G₋₊, G₊τ, Gτ₊, Gττ)
end

MixedCorrelationFunction(args...) = throw(ArgumentError(
    "the particle type is part of the container (P cannot be inferred from the data): " *
    "call MixedCorrelationFunction{Fermion}(...) or MixedCorrelationFunction{Boson}(...)"))


function Base.show(io::IO, ::MIME"text/plain", A::AbstractMixedCorrelationFunction)
    print(io, "Mixed Correlation Function [$(isize(A))+$(rsize(A))]")
end

Base.transpose(x::MixedCorrelationFunction{P}) where {P} =
    MixedCorrelationFunction{P}(transpose(x.G₋₊), transpose(x.G₊₋),
                                Matrix(transpose(x.Gτ₊)), Matrix(transpose(x.G₊τ)),
                                transpose(x.Gττ))
Base.iszero(x::MixedCorrelationFunction) = iszero(x.G₊₋) && iszero(x.G₋₊) &&
    iszero(x.G₊τ) && iszero(x.Gτ₊) && iszero(x.Gττ)
Base.:-(x::MixedCorrelationFunction{P}) where {P} =
    MixedCorrelationFunction{P}(-x.G₊₋, -x.G₋₊, -x.G₊τ, -x.Gτ₊, -x.Gττ)
Base.:+(A::MixedCorrelationFunction{P}, B::MixedCorrelationFunction{P}) where {P} =
    MixedCorrelationFunction{P}(A.G₊₋ + B.G₊₋, A.G₋₊ + B.G₋₊,
                                A.G₊τ + B.G₊τ, A.Gτ₊ + B.Gτ₊, A.Gττ + B.Gττ)

"""
    IFD.isize(x::MixedCorrelationFunction) -> Int

混合 L 轮廓的虚时段节点数 ``Nτ``（ττ 块的行数）。未导出（同 QuAPI 约定），
使用时显式限定名取用。
"""
isize(x::MixedCorrelationFunction) = size(x.Gττ, 1)

"""
    IFD.rsize(x::MixedCorrelationFunction) -> Int

混合 L 轮廓的实时段节点数 ``Nt + 1``（₊₋ 块的行数，每节点 + 先 − 后）。
未导出（同 QuAPI 约定），使用时显式限定名取用。
"""
rsize(x::MixedCorrelationFunction) = size(x.G₊₋, 1)

function branch(x::MixedCorrelationFunction{P, A}; b1::Symbol, b2::Symbol) where {P<:AbstractParticle, A<:CorrelationMatrix{ComplexF64}}
    @boundscheck begin
        (b1 in (:+, :-, :τ)) || throw(ArgumentError("branch must be one of :+, :- or :τ"))
        (b2 in (:+, :-, :τ)) || throw(ArgumentError("branch must be one of :+, :- or :τ"))
    end
    if b1 == :+
        if b2 == :+
            return _G₊₊(x.G₊₋, x.G₋₊)
        elseif b2 == :-
            return x.G₊₋
        else
            return x.G₊τ
        end
    elseif b1 == :-
        if b2 == :+
            return x.G₋₊
        elseif b2 == :-
            return _G₋₋(x.G₊₋, x.G₋₊)
        else
            return .-(x.G₊τ)
        end
    else
        if b2 == :+
            return x.Gτ₊
        elseif b2 == :-
            return .-(x.Gτ₊)
        else
            return x.Gττ
        end
    end
end

# general (non-Toeplitz) real-time storage: real-time cross blocks derived by
# the sector rule (triangles from the partner blocks, diagonal from the
# same-branch partner — same convention as RealCorrelationFunction)
function branch(x::MixedCorrelationFunction; b1::Symbol, b2::Symbol)
    @boundscheck begin
        (b1 in (:+, :-, :τ)) || throw(ArgumentError("branch must be one of :+, :- or :τ"))
        (b2 in (:+, :-, :τ)) || throw(ArgumentError("branch must be one of :+, :- or :τ"))
    end
    if b1 == :τ
        if b2 == :+
            return x.Gτ₊
        elseif b2 == :-
            return .-(x.Gτ₊)
        else
            return x.Gττ
        end
    elseif b2 == :τ
        return b1 == :+ ? x.G₊τ : .-(x.G₊τ)
    end
    if b1 == :+
        return b2 == :+ ? _G₊₊(x.G₊₋, x.G₋₊) : x.G₊₋
    else
        return b2 == :+ ? x.G₋₊ : _G₋₋(x.G₊₋, x.G₋₊)
    end
end

function Base.:(==)(x::MixedCorrelationFunction, y::MixedCorrelationFunction)
    return (x.G₊₋ == y.G₊₋) && (x.G₋₊ == y.G₋₊) && (x.G₊τ == y.G₊τ) &&
           (x.Gτ₊ == y.Gτ₊) && (x.Gττ == y.Gττ)
end
function Base.isapprox(x::MixedCorrelationFunction, y::MixedCorrelationFunction; kwargs...)
    return isapprox(x.G₊₋, y.G₊₋; kwargs...) && isapprox(x.G₋₊, y.G₋₊; kwargs...) &&
           isapprox(x.G₊τ, y.G₊τ; kwargs...) && isapprox(x.Gτ₊, y.Gτ₊; kwargs...) &&
           isapprox(x.Gττ, y.Gττ; kwargs...)
end