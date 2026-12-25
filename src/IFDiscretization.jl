module IFDiscretization

# Our convention is to absorb the negative sign in the exponent of the IF into the hybridization matrix!!!
#
# IFDiscretization —— 离散影响泛函（IF）装配层：以 DiscretizationScheme 虚类封装
# 「离散 IF 怎么算」。统计（玻色/费米/BCS）由 bath 对象类型承担（Δτ/Δt/Δm 的
# 第一个输入必须是 bath），核技术由 scheme 关键字承担：
#   Δτ(bath; N=…, scheme=QuAPI())                    # 一阶 Trotter 冻结核
# 严格核支持普通费米与 BCS 的有限虚轴、实轴及混合轴。
# 玻色严格核尚未实现；热轮廓要求有限正 β。
#
# 无穷温窗（无限链）冻结核：β → ∞ 虚轴 / t → ∞ 实轴的平移不变 Toeplitz 核，见
# src/infinitetime/——只支持 QuAPI 冻结核，入口 infinite_Δτ / infinite_Δt 不带 scheme。
#
# 本包由 QuAPI 忠实移植而来（kernel 装配逐字未动）；接口调整见
# plan/migration-plan.md。dense / deprecated / exactfermionic(ExactGrassmannIF)
# 不在移植范围（留在 QuAPI 或按裁决删除）。

export CorrelationMatrix
export AbstractCorrelationFunction, branch, branches, Boson, Fermion, particletype
# imaginary time
export ImagCorrelationFunction, Δτ, fermionic_Δτ, bosonic_Δτ, fermion_Δiw_to_Δτ
# real time
export AbstractRealCorrelationFunction, RealCorrelationFunction, Δt, fermionic_Δt, bosonic_Δt
# mixed time (L-shaped Kadanoff-Byam contour)
export AbstractMixedCorrelationFunction, MixedCorrelationFunction, Δm, fermionic_Δm, bosonic_Δm

# bcs
export BCSCorrelationFunction, bcs_Δτ, bcs_Δt, bcs_Δm

# 无穷温窗（无限链）冻结核：β → ∞ 虚轴 / t → ∞ 实轴，Toeplitz 向量逐 lag 增长；只支持 QuAPI，无 scheme
export infinite_Δτ, infinite_Δt

# contour indices
export AbstractContourIndex, GrassmannContourIndex, BosonicContourIndex

# 严格核（exact API）= **纯耦合项严格核**族（统一契约见 real.jl
# exact_fermionic_Δt docstring：核内只含浴+耦合、无杂质信息；消费收缩 =
# 同调度直接 Trotter 链的迹，任意 ε_d 机器精确）。带踢算符忠实核构造 =
# 测试 helper（test/exact/_kicks_helper.jl、_bcs_kicks_helper.jl），不在包内。
# cycle 与 global 消浴核心由所有轮廓共用，见 src/exact/gaussian_*.jl。
# 各浴的实时入口与 thermal.jl 组织门序列、边界、归一化和容器。
# BCS 热轮廓在内部粒子—空穴消浴后转回物理粒子四块，见 bcs/exact/thermal.jl。
# 玻色严格核仍未实现。
export ExactKernel, ExactEqualDistantKernel
export exact_fermionic_Δτ, exact_fermionic_Δt, exact_fermionic_Δm
export exact_bcs_Δτ, exact_bcs_Δt, exact_bcs_Δm

# 离散方案与格林函数求解器
export DiscretizationScheme, FrozenKernel, QuAPI
export ToulouseSolver, EDToulouseSolver, AnaToulouseSolver

# 严格核装配级载体（ExactKernel 族输出；独立分支块，branch 切片无损）
export ExactRealCorrelationFunction, ExactImagCorrelationFunction, ExactMixedCorrelationFunction

# numerical tolerance
export get_quapi_tol, set_quapi_tol!

# Gauss–Legendre 节点（自 exactif/volterra.jl 收编）
export gauss_legendre

using Base: @boundscheck
using ImpurityModelBase
using LinearAlgebra
import SparseArrays

# branch/branches 由 ImpurityModelBase 定义并 export（Green 函数侧）；
# IFDiscretization 对同一函数在相关函数（IF）侧重载，避免双包同名函数歧义。
# particletype 同款：IMB 在 bath 上定义，本包对相关函数容器补方法；
# Boson/Fermion 经 using 进入本模块命名空间，再 export（再导出）。
import ImpurityModelBase: branch, branches, particletype

include("defaults.jl")
include("utility.jl")
include("schemes.jl")
include("corrstorages/corrstorages.jl")
include("contourindex.jl")
include("exactcorrstorages/exactcorrstorages.jl")

# Contour-independent ordinary Gaussian bath elimination (normal and BCS PH).
include("exact/gaussian_cycle.jl")
include("exact/gaussian_spectral.jl")   # 均匀虚时轮廓的谱接缝（:cycle 的低温稳定分支）
include("exact/gaussian_mixed_stable.jl") # L 形轮廓的谱-实分解（:cycle 的低温稳定分支）
include("exact/gaussian_sparse.jl")
include("exact/gaussian_dual.jl")
include("exact/gaussian_baths.jl")

# 三统计 × {quapi 冻结核, exact 严格核} + 统一入口（bath-first 分派，见各 *.jl）
include("bosons/bosons.jl")
include("fermions/fermions.jl")
include("bcs/bcs.jl")          # 依赖 fermions（bcs_Δ* 复用 fermionic_Δ* + disperse）

# 无穷温窗（无限链）冻结核（依赖 corrstorages/bcscorr.jl 的 _dispersion / get_all_fs 与 bcs/quapi 的 _bcs_corr）
include("infinitetime/infinitetime.jl")

end
