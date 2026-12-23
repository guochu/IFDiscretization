# Dense strict thermal IF containers in the consumer anti-Wick dictionary.

struct ExactImagCorrelationFunction{P<:AbstractParticle} <: AbstractCorrelationFunction{P}
    data::Matrix{ComplexF64}
    function ExactImagCorrelationFunction{P}(data::AbstractMatrix) where {P<:AbstractParticle}
        size(data, 1) == size(data, 2) ||
            throw(DimensionMismatch("imaginary block must be square"))
        new{P}(Matrix{ComplexF64}(data))
    end
end

Base.size(x::ExactImagCorrelationFunction, args::Int...) = size(x.data, args...)
branches(::ExactImagCorrelationFunction) = (:τ,)

function branch(x::ExactImagCorrelationFunction, b1::Symbol, b2::Symbol)
    b1 === b2 === :τ || throw(ArgumentError("imaginary branch must be :τ"))
    x.data
end

branch(x::ExactImagCorrelationFunction; b1::Symbol = :τ, b2::Symbol = :τ) = branch(x, b1, b2)

struct ExactMixedCorrelationFunction{P<:AbstractParticle} <: AbstractMixedCorrelationFunction{P}
    blocks::Dict{Tuple{Symbol, Symbol}, Matrix{ComplexF64}}
    Nτ::Int
    Nt::Int
    function ExactMixedCorrelationFunction{P}(blocks, Nτ::Int, Nt::Int) where {P<:AbstractParticle}
        Nτ >= 1 && Nt >= 1 || throw(ArgumentError("positive branch lengths required"))
        out = Dict{Tuple{Symbol, Symbol}, Matrix{ComplexF64}}()
        for a in (:τ, :+, :-), b in (:τ, :+, :-)
            v = blocks[(a, b)]
            size(v) == (a === :τ ? Nτ : Nt, b === :τ ? Nτ : Nt) ||
                throw(DimensionMismatch("block $((a, b))"))
            out[(a, b)] = Matrix{ComplexF64}(v)
        end
        new{P}(out, Nτ, Nt)
    end
end

branches(::ExactMixedCorrelationFunction) = (:+, :-, :τ)
isize(x::ExactMixedCorrelationFunction) = x.Nτ
rsize(x::ExactMixedCorrelationFunction) = x.Nt
Base.size(x::ExactMixedCorrelationFunction) = (x.Nτ + 2x.Nt, x.Nτ + 2x.Nt)
Base.size(x::ExactMixedCorrelationFunction, d::Int) = d in (1, 2) ? x.Nτ + 2x.Nt : 1

function branch(x::ExactMixedCorrelationFunction, a::Symbol, b::Symbol)
    a in branches(x) && b in branches(x) || throw(ArgumentError("branch must be :τ, :+, or :-"))
    x.blocks[(a, b)]
end

branch(x::ExactMixedCorrelationFunction; b1::Symbol, b2::Symbol) = branch(x, b1, b2)

Base.:(==)(a::ExactImagCorrelationFunction{P}, b::ExactImagCorrelationFunction{P}) where {P} =
    a.data == b.data
Base.isapprox(a::ExactImagCorrelationFunction{P}, b::ExactImagCorrelationFunction{P}; kw...) where {P} =
    isapprox(a.data, b.data; kw...)
Base.iszero(a::ExactImagCorrelationFunction) = iszero(a.data)

Base.:(==)(a::ExactMixedCorrelationFunction{P}, b::ExactMixedCorrelationFunction{P}) where {P} =
    a.Nτ == b.Nτ && a.Nt == b.Nt && a.blocks == b.blocks
Base.isapprox(a::ExactMixedCorrelationFunction{P}, b::ExactMixedCorrelationFunction{P}; kw...) where {P} =
    a.Nτ == b.Nτ && a.Nt == b.Nt &&
    all(isapprox(a.blocks[k], b.blocks[k]; kw...) for k in keys(a.blocks))
Base.iszero(a::ExactMixedCorrelationFunction) = all(iszero, values(a.blocks))
