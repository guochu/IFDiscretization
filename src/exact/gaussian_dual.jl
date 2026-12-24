# Convert chronological coherent kernels into the physical anti-Wick dictionary.
# Shared by real, imaginary and mixed contours; callers provide log normalization.
# The Gaussian Fourier transform contributes det(H) and H inverse; adding I
# removes the interface resolution already absorbed in the coherent kernel.
function _normal_gaussian_dual(H, logbath::Real, bathphase::Number, logZB::Real)
    f = lu(H)
    la, phase = logabsdet(f)
    delta = Matrix{ComplexF64}(I, size(H)...) - (f \ Matrix{ComplexF64}(I, size(H)...))
    lognorm = logbath + la - logZB
    nd = bathphase * phase * exp(lognorm)
    all(isfinite, delta) && isfinite(nd) && !iszero(nd) ||
        throw(ArgumentError("strict IF overflow/underflow or failed solve (log normalization=$lognorm)"))
    return delta, nd
end

function _bcs_gaussian_dual(H, logbath, bathphase, logZshift)
    L = size(H, 1) ÷ 2
    A = H[1:L, 1:L]; B = H[1:L, L+1:end]
    C = H[L+1:end, 1:L]; D = H[L+1:end, L+1:end]
    fac = lu(A)
    iA = fac \ Matrix{ComplexF64}(I, L, L)
    # Partial particle-hole Fourier transform, then full anti-Wick transform.
    # These are PHYSICAL particle channels; no hole dictionary escapes here.
    uu = Matrix{ComplexF64}(I, L, L) - iA
    dd = Matrix{ComplexF64}(I, L, L) - transpose(D - C * (fac \ B))
    ud = -(fac \ B)
    du = -(C * iA)
    la, phase = logabsdet(fac)
    nd = bathphase * phase * exp(logbath + la - logZshift)
    all(x -> all(isfinite, x), (uu, ud, du, dd)) && isfinite(nd) && !iszero(nd) ||
        throw(ArgumentError("BCS IF overflow/underflow or failed solve"))
    return (uu, ud, du, dd), nd
end
