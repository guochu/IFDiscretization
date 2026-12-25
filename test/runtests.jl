# =============================================================================
# IFDiscretization 测试套件
#
# 单元测试 = QuAPI 原有测试的移植（不再支持的部分除外）：
#   - api/      correlation-function API 测试（语义/约定 + 小规模物理正确性：
#               自旋-玻色 ED 对拍 spinboson_*、Grassmann-Pfaffian 装配语义
#               bcs_grassmann；无穷温窗 infinite_Δτ/Δt 测试集 2026-12-05 随
#               src/infinitetime/ 移植进来，在 imagtime / realtime / bcs 末尾）
#   - quapi/    冻结核驱动的快速时间演化阶数断言：自由玻色/费米/BCS Toulouse
#               模型上，朴素 face-value 装配 ⇒ 一阶、K/IF 拆分（Weyl-K）⇒ 二阶
#               （9 核全覆盖；目录结构镜像 performance/，求解器为快照拷贝）
#   - exact/    严格核金标准（实轴）：fermionic_realtime.jl（严格核契约
#               装配 == 直接 Trotter 逐位 + uniform 核世界线消费证书）+
#               bcs_realtime.jl（粒子字典：冻结核字面放置语义的 ED
#               端到端证书 + 闭式/结构化 ↔ 独立 Fock 稠密参照 + Δ=0 退化 +
#               ν 锚 + raw 参照自检 + Pfaffian 回归）+ lowtemp_realtime.jl
#               （2026-12-12 热边配平：β = Inf 真空浴 / 大 β 对 Fock ED）
#               bcs_thermal.jl 覆盖有限正 β 的 BCS 虚／混合轴严格核与普通浴退化；
#               玻色严格路线仍由 scheme 分派 testset 钉住「未实现」行为
#   - osee.jl   GaussianStates 扩展的 corr→系数态 OSEE 测试（purify/解析锚；
#               稠密张量锚段留在 QuAPI/test/osee.jl）。GaussianStates 经
#               test/Project.toml + test/Manifest.toml（dev ../../GaussianStates）
#               进 Pkg.test 沙盒，全量套件含 osee；`julia --project=.
#               test/runtests.jl`（@v1.10 dev 亦可用）同跑。下方探测保留兜底：
#               test/Manifest 的 path 失效时降级跳过而非整窗报错
#   - 末尾两个 testset 为 IFDiscretization 特有：scheme 分派（rev 4 bath-first）、
#               基础设施
# 不移植（2026-11-01 裁决）：
#   - test/dense/*（Dense 不支持）；
#   - test/quapi/exactfermionic.jl、test/quapi/bcsimag.jl、test/quapi/bcsmixed.jl
#    （三者的收缩 harness 基于 QuAPI.Dense 稠密 IF 机器——GrassmannIF/Zvalue/
#     GrassmannADT/BosonicADT 等，随 Dense 留在 QuAPI/test/quapi 继续跑；
#     对应内核数值在本仓由 quapi 阶数断言（快照）钉住）；
#   - archive 的 imagtime_dense.csv（Dense 变体基准，第 19 个 CSV 同上）；
#   - 存档回归（原 quapi/archive_regression.jl）：2026-12-03 移除——它以子进程
#     运行 performance/ gitignore 本地树原件并与存档 CSV 逐字节对表，本机缺
#     该树 ⟹ 18 个 testset 永久报错；原件与金标准正本在 QuAPI（QuAPI/
#     performance + QuAPI/test/quapi/archive_*），本仓 test/quapi/archive_*
#     存档 CSV 原样保留，恢复 performance/ 树后可重挂该测试
# 与 QuAPI 的逐位对拍在 debug/parity_vs_quapi.jl（独立环境，非 Pkg.test 一部分）。
# =============================================================================
# 测试的 using/import 集中于本文件：leaf 测试文件（api/ quapi/ exact/）不再
# 自带 using，统一经本文件在 include 树中提供（begin 块不引入新作用域）。
# 例外：osee.jl 的 `using ._IGSExt` 为扩展模块绑定；quapi 快照 common.jl 的
# using 随 performance/ 母本镜像逐字保留（含 Printf）。
using Test
using LinearAlgebra
using Random
using SparseArrays
using ImpurityModelBase
using IFDiscretization
import IFDiscretization as IFD

# isize/rsize 未导出（同 QuAPI 约定），测试显式取用
using IFDiscretization: isize, rsize

# GaussianStates 扩展测试的可用性探测（见文件头注）
const HAVE_GAUSSIANSTATES = try
    @eval using GaussianStates
    @eval using GaussianStates: FermionicGaussianState, BosonicGaussianState,
                               entropy, covariance, nmodes, ispure
    true
catch
    false
end

@testset "IFDiscretization" begin

### correlation-function API tests (Δτ/Δt/Δm, branch conventions, alignment)

include("api/runtests.jl")

### GaussianStates extension: IF coefficient-state OSEE（无 GaussianStates 时跳过）

HAVE_GAUSSIANSTATES && include("osee.jl")

### frozen-kernel QuAPI：自由模型上的快速时间演化，收敛阶断言
#（目录结构镜像 performance/，求解器为 performance 树的快照拷贝（不跨树
#  include，基准树独立演化）；自旋-玻色 ED 对拍与 Grassmann-Pfaffian 装配
#  语义测试已移 test/api；bcsimag/bcsmixed 的 dense harness 随 QuAPI.Dense
#  留守，bcs_Δτ/Δm 的数值由阶数断言覆盖（存档回归已移除，见头注）

include("quapi/assert_order.jl")
include("quapi/firstorder/runtests.jl")
include("quapi/secondorder/runtests.jl")

### 严格核金标准：实轴费米（exact_fermionic_Δt 装配 == 同阶直接 Trotter，逐位
###   + uniform 核世界线消费证书 == Fock ED 门序列链）
###   + BCS 实时（exact_bcs_Δt 粒子字典：冻结核字面放置语义的 ED 端到端
###     证书 + 闭式 cell/热边 == Fock 提取 + 结构化 Schur == 独立 Fock 稠密参照 +
###     Δ=0 退化 + ν 锚 + raw 参照自检 + Pfaffian 回归）
### 共用证书机器：_worldline.jl（GTEMPO 严格核消费语义的世界线求值器）+
###   _bcs_ed_chain.jl（多模 Fock ED 门序列链 + native 调度表）+
###   _bcs_physical_ref.jl（粒子字典 BCS 严格核的独立 Fock 稠密参照）

include("exact/_pfaffian.jl")   # 数值 Pfaffian（Parlett–Reid）——世界线/参照共用的测试侧 helper
include("exact/_worldline.jl")
include("exact/_bcs_ed_chain.jl")
include("exact/_bcs_physical_ref.jl")
include("exact/fermionic_realtime.jl")
include("exact/bcs_realtime.jl")
include("exact/realtime_backends.jl")
include("exact/gaussian_shared.jl")
include("exact/bcs_thermal.jl")
include("exact/thermal/runtests.jl")
### 低温 / 零温（2026-12-12 IFD 热边配平）：β = Inf（真空浴、含占据模 / 占据对）与大 β 下
###   费米 / BCS 实时严格核对 Fock ED；例程层 edge_scale 自检；配分比对高精度 BigFloat 原式
include("exact/lowtemp_realtime.jl")

# 存档回归已移除（2026-12-03）——见头注「不移植」节；存档 CSV 仍在 test/quapi/archive_*。

### scheme 分派与基础设施（IFDiscretization 特有）

@testset "统一入口：scheme 分派（rev 4 bath-first；2026-11-25 轴面收敛）" begin
    β = 2.0
    fF = semicircular()
    bF = fermionicbath(fF, β=β, μ=0.3)
    fB = bounded(ω -> exp(-(ω - 1.5)^2 / (2 * 0.4^2)) / sqrt(2π * 0.4^2), 0.5, 3.0)
    bB = bosonicbath(fB, β=β, μ=0.2)
    bC = BCSBath(fF, β=β, μ=0.0, Δ=0.4)
    # 默认 scheme = QuAPI()
    @test IFD.Δτ(bB, N=6) == IFD.Δτ(bB, N=6, scheme=IFD.QuAPI())
    @test IFD.Δt(bF, N=6, t=1.0) == IFD.Δt(bF, N=6, t=1.0, scheme=IFD.QuAPI())
    @test IFD.Δm(bC, Nτ=4, Nt=3, t=0.6).uu == IFD.Δm(bC, Nτ=4, Nt=3, t=0.6, scheme=IFD.QuAPI()).uu  # BCS 容器无 ==，比正常块
    # ExactEqualDistantKernel 默认构造器 = ExactEqualDistantKernel(EDToulouseSolver(64))
    @test IFD.ExactEqualDistantKernel() == IFD.ExactEqualDistantKernel(IFD.EDToulouseSolver(64))
    # 存活严格分派：费米实时（与 direct exact_fermionic_Δt 逐位一致——同一函数同一 gfsolver）
    e = IFD.ExactEqualDistantKernel(IFD.EDToulouseSolver(32))
    xt = IFD.Δt(bF, N=4, t=0.8, scheme=e)
    yt = IFD.exact_fermionic_Δt(fF, β=β, N=4, t=0.8, μ=0.3, gfsolver=IFD.EDToulouseSolver(32))
    @test xt == yt[1]                            # 严格容器 == = 逐块相等
    # 存活严格分派：BCS 实时（粒子字典；金标准见 test/exact/bcs_realtime.jl）
    bC = BCSBath(fF, β=β, μ=0.0, Δ=0.4)
    xtc = IFD.Δt(bC, N=4, t=0.8, scheme=e)
    ytc = IFD.exact_bcs_Δt(fF, β=β, N=4, t=0.8, Δ=0.4, gfsolver=IFD.EDToulouseSolver(32))
    @test xtc.uu == ytc[1].uu && xtc.dd == ytc[1].dd && xtc.ud == ytc[1].ud && xtc.du == ytc[1].du
    # 普通费米与 BCS 热轮廓已恢复；玻色严格路线仍未实现。
    @test IFD.Δτ(bF, N=5, scheme=e) isa IFD.ExactImagCorrelationFunction{Fermion}
    @test IFD.Δm(bF, Nτ=3, Nt=3, t=0.6, scheme=e) isa IFD.ExactMixedCorrelationFunction{Fermion}
    @test IFD.Δτ(bC, N=5, scheme=e).uu isa IFD.ExactImagCorrelationFunction{Fermion}
    @test IFD.Δm(bC, Nτ=3, t=0.6, Nt=3, scheme=e).uu isa IFD.ExactMixedCorrelationFunction{Fermion}
    @test_throws ErrorException IFD.Δτ(bB, N=5, scheme=e)   # exact_bosonic_Δτ
    @test_throws ErrorException IFD.Δt(bB, N=4, t=0.8, scheme=e)         # exact_bosonic_Δt
    @test_throws ErrorException IFD.Δm(bB, Nτ=3, Nt=3, t=0.6, scheme=e)  # exact_bosonic_Δm
end

@testset "基础设施" begin
    β = 2.0
    fF = semicircular()
    bF = fermionicbath(fF, β=β, μ=0.3)
    # tol 配置（defaults.jl）
    old = IFD.get_quapi_tol()
    @test IFD.set_quapi_tol!(1e-8) == 1e-8
    @test IFD.get_quapi_tol() == 1e-8
    IFD.set_quapi_tol!(old)
    # fermion_Δiw_to_Δτ（utility.jl）：Matsubara → τ 装配可跑且实值
    Δiw = [1.0 / (im * ω) for ω in IFD.ifrequencies(β, 8)]
    d = IFD.fermion_Δiw_to_Δτ(Δiw, β=β, N=6)
    @test size(d) == (6, 6)
    # gauss_legendre（utility.jl）：Golub–Welsch 已知性质
    xs, ws = IFD.gauss_legendre(5)
    βv = [0.5 / sqrt(1 - 1 / (2 * k)^2) for k in 1:4]
    F = eigen(SymTridiagonal(zeros(5), βv))
    @test xs ≈ F.values atol=1e-14
    @test ws ≈ 2 .* (F.vectors[1, :] .^ 2) atol=1e-14
    # contourindex：腿指标访问（Grassmann a-ā 取 Δ，ā-a 取 −Δ；Toeplitz 非对称）
    corr = IFD.Δτ(bF, N=4)
    i = IFD.GrassmannContourIndex(2; branch=:τ, conj=false)
    j = IFD.GrassmannContourIndex(3; branch=:τ, conj=true)
    @test corr[i, j] == branch(corr)[2, 3]
    @test corr[j, i] == -branch(corr)[3, 2]
    # AnaToulouseSolver 桩
    @test_throws ErrorException IFD._nbath(IFD.AnaToulouseSolver())
    # ExactEqualDistantKernel 类型层级
    @test IFD.QuAPI() isa IFD.FrozenKernel <: IFD.DiscretizationScheme
    @test IFD.ExactEqualDistantKernel() isa IFD.DiscretizationScheme
    @test !(IFD.ExactEqualDistantKernel() isa IFD.FrozenKernel)
end

end
