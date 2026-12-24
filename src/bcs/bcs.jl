# bcs —— BCS 统一入口：Δτ/Δt/Δm（bath-first 两层分派，见包 README/plan）
include("quapi/quapi.jl")
include("exact/exact.jl")       # 物理粒子字典的实时、纯虚时及 L 形严格核

# ---------------- 统一入口：第一层分派 = bath 类型（统计），
#                  第二层分派 = scheme（核技术） ----------------

"""
    Δτ(bath::AbstractBCSBath; N, δτ=bath.β/N, scheme=QuAPI())

BCS（超导）浴虚时 hybridization function。`scheme::DiscretizationScheme`
选核技术：`QuAPI()`（默认，Bogoliubov 系数 + fermionic_Δτ 冻结核）；
`ExactEqualDistantKernel` 返回四个严格虚时块的 `BCSCorrelationFunction`。
归一化标量由 `exact_bcs_Δτ` 获取；严格路线要求共同有限正 β。
β、μ、Δ 从 bath 对象读取。
"""
Δτ(bath::AbstractBCSBath; N::Int, δτ::Real=bath.β/N,
   scheme::DiscretizationScheme=QuAPI()) = _bcs_Δτ_dispatch(scheme, bath, N, δτ)

_bcs_Δτ_dispatch(::QuAPI, bath::AbstractBCSBath, N::Int, δτ::Real) =
    bcs_Δτ(bath.spectrum, β=bath.β, N=N, μ=bath.μ, Δ=bath.Δ, δτ=δτ)
_bcs_Δτ_dispatch(s::ExactEqualDistantKernel, bath::AbstractBCSBath, N::Int, δτ::Real) =
    exact_bcs_Δτ(bath.spectrum; β=bath.β, N, δτ, Δ=bath.Δ, μ=bath.μ, gfsolver=s.solver)[1]

"""
    Δt(bath::AbstractBCSBath; N, t, scheme=QuAPI())

BCS 浴实时（闭 Keldysh 轮廓）hybridization function，δt = t/N。
`QuAPI()`（默认，Bogoliubov 系数 + fermionic_Δt 冻结核）返回
`BCSCorrelationFunction`；`ExactEqualDistantKernel` 走严格核
`exact_bcs_Δt`（粒子字典 FormB 链，消费契约 = 冻结核字面放置语义），
返回 `BCSCorrelationFunction{ExactRealCorrelationFunction}`
（normdelta 经直接调用 `exact_bcs_Δt` 获取）。
"""
Δt(bath::AbstractBCSBath; N::Int, t::Real,
   scheme::DiscretizationScheme=QuAPI()) = _bcs_Δt_dispatch(scheme, bath, N, t)

_bcs_Δt_dispatch(::QuAPI, bath::AbstractBCSBath, N::Int, t::Real) =
    bcs_Δt(bath.spectrum, β=bath.β, μ=bath.μ, Δ=bath.Δ, N=N, t=t)
_bcs_Δt_dispatch(s::ExactEqualDistantKernel, bath::AbstractBCSBath, N::Int, t::Real) =
    exact_bcs_Δt(bath.spectrum, β=bath.β, μ=bath.μ, Δ=bath.Δ, N=N, t=t;
                 gfsolver=s.solver)[1]

"""
    Δm(bath::AbstractBCSBath; Nτ, t, Nt, δτ=bath.β/Nτ, scheme=QuAPI())

BCS 浴混合（Kadanoff-Baym L 形）轮廓 hybridization function。
scheme 语义同 `Δτ`。严格路线为四味通道各自完整九支块，
直接调用 `exact_bcs_Δm` 同时返回自由浴归一化标量。
"""
Δm(bath::AbstractBCSBath; Nτ::Int, t::Real, Nt::Int, δτ::Real=bath.β/Nτ,
   scheme::DiscretizationScheme=QuAPI()) = _bcs_Δm_dispatch(scheme, bath, Nτ, t, Nt, δτ)

_bcs_Δm_dispatch(::QuAPI, bath::AbstractBCSBath, Nτ::Int, t::Real, Nt::Int, δτ::Real) =
    bcs_Δm(bath.spectrum, β=bath.β, μ=bath.μ, Δ=bath.Δ, Nτ=Nτ, t=t, Nt=Nt, δτ=δτ)
_bcs_Δm_dispatch(s::ExactEqualDistantKernel, bath::AbstractBCSBath, Nτ::Int, t::Real, Nt::Int, δτ::Real) =
    exact_bcs_Δm(bath.spectrum; β=bath.β, Nτ, t, Nt, δτ, Δ=bath.Δ, μ=bath.μ, gfsolver=s.solver)[1]
