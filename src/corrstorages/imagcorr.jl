"""
    struct ImagCorrelationFunction{P<:AbstractParticle, M<:CorrelationMatrix} <: AbstractCorrelationFunction{P}

Imaginary-time hybridization function Δ(τ) on the Matsubara contour
τ ∈ [0, β), discretized into N steps of δτ = β/N, for a bath of particle
type `P` (`Fermion`/`Boson`, first type parameter — must be given at
construction, it cannot be inferred from the data).

Only the single branch `:τ` exists.  The object wraps a matrix (typically a
`CorrelationMatrix` storing the Toeplitz data) of size (N, N), whose
`(i, j)` element is the hybridization Δ[i, j] between contour nodes
`τᵢ = (i-1)δτ` and `τⱼ = (j-1)δτ`.

The exponent of the discretized Feynman-Vernon influence functional built
from Δ (the minus sign is absorbed into Δ, see `AbstractCorrelationFunction`;
there is no statistics-dependent sign on the τ axis — the two statistics
differ in the fields the exponent couples, not in the block values).

For a fermionic bath, with Grassmann fields `a` (annihilation) and `ā`
(conjugate), the exponent is

    Σᵢⱼ āᵢ Δᵢⱼ aⱼ .

For a bosonic bath, the system couples to the bath operators `B†` and `B`
through an operator `s` and its Hermitian conjugate,

    H_int = s ⊗ B† + s† ⊗ B ,

which is the PT (process-tensor) case of TEMPO and also covers
non-Hermitian `s` (e.g. a ladder operator).  The exponent is then

    Σᵢⱼ s†ᵢ Δᵢⱼ sⱼ ,

where `sᵢ = s(τᵢ)`.  For Hermitian `s` (`s† = s`) the two couplings
coincide and the exponent degenerates to the single-operator (ADT) form

    Σᵢⱼ sᵢ Δᵢⱼ sⱼ ;

for diagonal `s` this is exactly the exponent of the standard
imaginary-time QuAPI/TEMPO ADT framework.
"""
struct ImagCorrelationFunction{P<:AbstractParticle, T} <: AbstractCorrelationFunction{P}
    data::CorrelationMatrix{T}

    ImagCorrelationFunction{P}(data::CorrelationMatrix{T}) where {P<:AbstractParticle, T} = new{P, T}(data)
end

ImagCorrelationFunction{P}(data::AbstractMatrix) where {P<:AbstractParticle} = throw(ArgumentError(
    "ImagCorrelationFunction requires CorrelationMatrix (Toeplitz-vector) storage; " *
    "got $(typeof(data)). Wrap the two lags as CorrelationMatrix(ηⱼₖ, ηₖⱼ) — general " *
    "matrices are not accepted (the τ kernel is Toeplitz by construction)."))

ImagCorrelationFunction(data) = throw(ArgumentError(
    "the particle type is part of the container (P cannot be inferred from the data): " *
    "call ImagCorrelationFunction{Fermion}(...) or ImagCorrelationFunction{Boson}(...)"))

Base.size(x::ImagCorrelationFunction, i::Int...) = size(x.data, i...)

function Base.show(io::IO, ::MIME"text/plain", A::ImagCorrelationFunction)
    print(io, "Imaginary Correlation Function [$(size(A.data, 1))]")
end
Base.:(-)(x::ImagCorrelationFunction{P}) where {P} = ImagCorrelationFunction{P}(-x.data)
Base.:+(A::ImagCorrelationFunction{P}, B::ImagCorrelationFunction{P}) where {P} = ImagCorrelationFunction{P}(A.data + B.data)
Base.:(==)(x::ImagCorrelationFunction, y::ImagCorrelationFunction) = x.data == y.data
Base.transpose(x::ImagCorrelationFunction{P}) where {P} = ImagCorrelationFunction{P}(transpose(x.data))
Base.iszero(x::ImagCorrelationFunction) = iszero(x.data)

Base.isapprox(x::ImagCorrelationFunction, y::ImagCorrelationFunction; kwargs...) = isapprox(x.data, y.data; kwargs...)
function branch(x::ImagCorrelationFunction, b1::Symbol, b2::Symbol)
    ((b1 == :τ) && (b2 == :τ)) || throw(ArgumentError("branch must be :τ"))
    return x.data
end 
branch(x::ImagCorrelationFunction; b1::Symbol=:τ, b2::Symbol=:τ) = branch(x, b1, b2)