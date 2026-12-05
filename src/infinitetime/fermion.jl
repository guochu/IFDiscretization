# fermion —— 费米无穷温窗：逐 lag 内核 = 有限核 fermionic_Δτ / fermionic_Δt 循环体的同一批求积
# （src/fermions/quapi/{imagtime,realtime}.jl），按 lag 取值；bcs.jl 带色散复用。

"虚时第 N 个 lag（N = 0 等时）的两半值 (ηⱼₖ, ηₖⱼ)——fermionic_Δτ 的同一批求积逐项"
function _fermionic_imag_lag(f, disperse, β, δτ, N::Int)
    N == 0 && return quadgkwrapper(_fermionic_fⱼⱼ_i_disperse(f, disperse, β, 0, δτ)),
                      quadgkwrapper(_fermionic_fₖₖ_i_disperse(f, disperse, β, 0, δτ))
    return quadgkwrapper(_fermionic_fⱼₖ_i_disperse(f, disperse, β, 0, N, δτ)),
           quadgkwrapper(_fermionic_fₖⱼ_i_disperse(f, disperse, β, 0, N, δτ))
end

"实轴第 N 个 lag 的四个向量值 (a, b, c, d)——fermionic_Δt 的同一批求积逐项"
function _fermionic_real_lag(f, disperse, β, μ, δt, N::Int)
    g₁(ε) = fermidirac(β, μ - disperse(ε)); g₂(ε) = fermidirac(β, disperse(ε) - μ)
    fⱼₖ(Δk) = _fⱼₖ_r_disperse(f, disperse, Δk, δt)
    fⱼⱼ = _fⱼⱼ_r_disperse(f, disperse, δt)
    fₖₖ = _fₖₖ_r_disperse(f, disperse, δt)
    N == 0 && return quadgkwrapper(-fⱼⱼ * g₁), quadgkwrapper(fₖₖ * g₂),
                      quadgkwrapper(fⱼⱼ * g₂), quadgkwrapper(-fₖₖ * g₁)
    return quadgkwrapper(-fⱼₖ(N) * g₁), quadgkwrapper(fⱼₖ(-N) * g₂),
           quadgkwrapper(fⱼₖ(N) * g₂), quadgkwrapper(-fⱼₖ(-N) * g₁)
end

"费米虚时：μ 经 spectrumshift 进谱，β = Inf（Vacuum）由核函数分支处理"
function compute_next!(x::InfiniteImagCorrelationCache{<:FermionicVacuum})
    f = spectrumshift(x.bath.f, x.bath.μ)
    ηⱼₖ, ηₖⱼ = _fermionic_imag_lag(f, identity, x.bath.β, x.δτ, current_size(x))
    push!(x.data.ηⱼₖ, ηⱼₖ)
    push!(x.data.ηₖⱼ, ηₖⱼ)
    return x
end

"费米实轴：热权重 g₁ = fermidirac(β, μ−ε)、g₂ = fermidirac(β, ε−μ)；四向量独立四管齐下（复谱安全）"
function compute_next!(x::InfiniteRealCorrelationCache{<:AbstractFermionicNormalBath})
    a, b, c, d = _fermionic_real_lag(x.bath.f, identity, x.bath.β, x.bath.μ, x.δt, current_size(x))
    push!(x.G₊₊.ηⱼₖ, a); push!(x.G₊₊.ηₖⱼ, b)
    push!(x.G₋₋.ηⱼₖ, c); push!(x.G₋₋.ηₖⱼ, d)
    return x
end

"infinite_Δτ(bath::FermionicVacuum; δτ, atol=1.0e-6, β=200) -> InfiniteImagCorrelationCache

费米零温浴的方法（总说明见 `infinite_Δτ`）。"
function infinite_Δτ(bath::FermionicVacuum; δτ::Real, kwargs...)
    corr = InfiniteImagCorrelationCache(bath, δτ)
    compute!(corr; kwargs...)
    return corr
end

"infinite_Δt(bath::AbstractFermionicNormalBath; δt, atol=1.0e-6, t=200) -> InfiniteRealCorrelationCache

费米浴的方法（总说明见 `infinite_Δt`）；有限 β 与零温都合法。"
function infinite_Δt(bath::AbstractFermionicNormalBath; δt::Real, kwargs...)
    corr = InfiniteRealCorrelationCache(bath, δt)
    compute!(corr; kwargs...)
    return corr
end
