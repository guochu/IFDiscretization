# Guide

本页给出从谱函数到离散杂化矩阵的典型工作流。所有输入类型由
ImpurityModelBase 提供；约定（负号吸收、槽位语义）见
[Home](@ref "IFDiscretization") 与 [Contours and Containers](@ref "Contours and Containers")。

## 谱函数与 bath

谱函数是支撑上的强度密度 ``A(\varepsilon)\ge 0``
（`AbstractBoundedFunction`）。常用预定义谱：

```julia
using IFDiscretization, ImpurityModelBase

f = semicircular(t = 1.0)                       # Bethe 半圆谱，支撑 [-t, t]
g = bounded(ω -> exp(-(ω - 1.5)^2 / 0.32), 0.5, 3.0)   # 任意支撑上的高斯
δ = DiracDelta(ω = 0.5; α = 0.3)                # 单 δ 峰（α = 谱强度 = V²）
spec = DiscreteSpectrum([1.0, 2.0], [0.25, 0.09])      # 离散模（εₙ, λₙ²）
```

配上温度 / 化学势 / 配对隙打包成 bath（统一入口的第一输入）：

```julia
bF = fermionicbath(f; β = 2.0, μ = 0.3)   # 费米
bB = bosonicbath(g; β = 2.0, μ = 0.2)     # 玻色
bC = BCSBath(f; β = 2.0, μ = 0.0, Δ = 0.4)   # BCS 超导（Δ 可复数；严格核只支持 μ=0）
```

## 统一入口：三种轮廓

```julia
corr = Δτ(bF; N = 32)                       # 虚时反周期环，δτ = β/N
corr = Δt(bF; N = 16, t = 0.8)              # 实时闭 Keldysh 轮廓，δt = t/N
corr = Δm(bF; Nτ = 8, Nt = 8, t = 0.8)      # 混合 Kadanoff–Baym L 形回路
```

返回点值容器；分支块按统一约定读取：

```julia
Gττ = branch(corr; b1 = :τ, b2 = :τ)        # 虚时环 N×N
G₊₋ = branch(corr; b1 = :+, b2 = :-)        # Keldysh 交叉块 N×N
G₊τ = branch(corr; b1 = :+, b2 = :τ)        # 混合交叉块 Nt×Nτ
```

严格核（`Δt(bF; N, t, scheme = ExactEqualDistantKernel())` → `ExactRealCorrelationFunction{Fermion}`）
的各分支块同样是 N×N，但腿基 = 胞号 c = 1..N（逐胞调度的积分，非 Toeplitz），与冻结核的浴点（lag 序列、胞左端）
不是一回事。

Matsubara 频域数据可直变换到虚时网格：

```julia
Δiw = [1.0 / (im * ω) for ω in ifrequencies(2.0, 64)]
corr = fermion_Δiw_to_Δτ(Δiw; β = 2.0, N = 32)    # -> ImagCorrelationFunction{Fermion}
```

## 无穷温窗

β → ∞（真空）或 t → ∞ 时 Toeplitz 生成向量可逐节点按需生成。`infinite_Δτ` /
`infinite_Δt` **不属于 `Δτ/Δt/Δm`、没有 `scheme`**（只支持 QuAPI 冻结核——逐 lag 值
就是 `fermionic/bosonic/bcs_Δτ/Δt` 的同一批求积），**虚轴只收零温浴**：

```julia
vac = BosonicVacuum(j)                               # 零温玻色浴（j = Leggett(α = 0.1, ωc = 1.0)）
x = infinite_Δτ(vac; δτ = 0.01)                      # 逐节点生长，直到最新元素 ≤ rtol·δτ²（缺省 rtol = 1e-4）
IFDiscretization.compute!(x; rtol = 1e-6)            # 继续生长（cache 可续长）
n = IFDiscretization.current_size(x)                 # 当前节点数

rcache = infinite_Δt(bF; δt = 0.05)                  # 实轴：有限 β 与零温浴都合法
Gpp = branch(rcache, :+, :+)                         # Keldysh 块按需组合（CorrelationMatrix 副本）
```

cache 转成标准容器用转换构造器（返回副本；统计取自浴）：

```julia
corr = ImagCorrelationFunction(x)                    # ≡ ImagCorrelationFunction{Boson}(CorrelationMatrix{Float64}(x.ηⱼₖ, x.ηₖⱼ))
corr = RealCorrelationFunction(rcache)               # 交叉对存储；四支经 branch(corr; b1, b2)
corr = BCSCorrelationFunction(infinite_Δτ(bcsvacuum(f; Δ = 0.5); δτ = 0.01))   # BCS：四味块 uu / ud / du / dd
```

`rtol` 是连续 hybridization function 的**幅度阈**：核元素正比于 δ²（一个格胞上的
二重积分），阈值 `rtol·δ²` 不随步长漂，截断时刻与步长无关。虚轴最新元素 ≤ 阈值即停；
实轴要求最近半个窗内的 lag 全部 ≤ 阈值，并回裁到半窗（单 lag 规则会停在振荡包络的
近零点上）。`β`（虚轴）/ `t`（实轴）只是**窗口帽**——达到帽仍未衰减则告警并截在帽上
（`rtol = 0` 即纯帽绑定）。判据不可达的核（连续谱零温虚时核的代数尾部等）靠帽控制
窗口；帽绑定的 cache 与同窗有限核前缀逐位相同。

## 方案切换：冻结核 ⇄ 严格核（实轴费米）

`scheme` 关键字选择核技术；bath 统计决定走哪个实现（两层分派）。
**2026-11-25 轴面收敛**：严格核分派面 = 实轴 `Δt`（费米 + BCS；BCS 2026-11-26
换代为粒子字典 FormB 链）；其余轮廓/统计的 Exact 路由抛「未实现」（恢复入口见
包 README todolist）：

```julia
using IFDiscretization

corr = Δτ(bF; N = 32, scheme = QuAPI())     # 冻结核（默认；现行统一入口唯一严格可用的对照面）
e = ExactEqualDistantKernel()               # = ExactEqualDistantKernel(EDToulouseSolver(64))

# 费米实时：统一入口只返回严格容器；normdelta 经直接调用获取
kc = Δt(bF; N = 16, t = 0.8, scheme = e)    # ExactRealCorrelationFunction{Fermion}（四块严格容器）
G₊₊ = branch(kc; b1 = :+, b2 = :+)          # 严格容器四块无损切片
k, normdelta = exact_fermionic_Δt(f; β = 2.0, N = 16, t = 0.8)   # 直连（元组返回）
```

节点数（求积精度）由求解器携带：`ExactEqualDistantKernel(EDToulouseSolver(16))`
用 GL-16 谱离散；`EDToulouseSolver(64)` 为缺省。解析求解器
`AnaToulouseSolver()` 是扩展位（未实装，构造后抛 `ErrorException`）。

## 直接调用严格核（绕过统一入口）

需要 normdelta / kicks 门相位 / 逐 cell 调度时直接调用
`exact_fermionic_Δt`：

```julia
Δrt, normdelta = exact_fermionic_Δt(f; β = 2.0, N = 16, t = 0.8)
```

纯浴对象（无杂质信息）：杂质 kick 相位经 `kicks` 接口析出，逐 cell 非均匀
调度与幺正门相位走**内部入口**（未导出，限定名消费）：

```julia
kern, ndlt = IFD.exact_fermionic_Δt_cells(f; β = 2.0, cells = fill(0.05, 16),
                                          kicks = [exp(-im * g * ε_d) for g in gates])
```

装配侧的 Z 证书（`Z = normdelta · 轮廓收缩`）与门序列语义见
[ExactKernel Contract](@ref "ExactKernel Contract")。

## BCS 超导 bath

冻结核走 Bogoliubov 相干因子 `(u², uv, vu, v²)·f` 加权 + 色散
``\varepsilon \mapsto E(\varepsilon)=\sqrt{\varepsilon^2+|\Delta|^2}`` 复用
费米核（BCS 实时严格核 `exact_bcs_Δt` = 粒子字典 FormB 链，2026-11-26 换代——
`Δt(bath; scheme=ExactEqualDistantKernel(s))` 或直连；虚/混轴
`exact_bcs_Δτ/Δm` 仍退役，恢复入口见包 README todolist）：

```julia
corr = bcs_Δτ(f; β = 2.0, N = 32, Δ = 0.4, μ = 0.0)      # 冻结核（也可 Δτ(bC; ...)）

corr.uu    # 正常块 ā↑ Δ↑↑ a↑  (= cn)
corr.ud    # 反常块 ā↑ Δ↑↓ ā↓  (= cc)
corr.du    # 反常块 a↓ Δ↓↑ a↑  (= nn)
corr.dd    # 正常 ↓↓（洞侧 Nambu(2,2) partner，非 ā↓a↓ 配对块——见 conventions）
```

块语义与 raw Nambu 收缩槽位见 [Contours and Containers](@ref "Contours and Containers")。

BCS 实时严格核与费米严格核同一用法（统一入口只返回容器，normdelta 经直连获取）：

```julia
k, normdelta = exact_bcs_Δt(f; β = 2.0, N = 16, t = 0.8, Δ = 0.4)   # 直连（元组返回）
kc = Δt(bC; N = 16, t = 0.8, scheme = e)                             # BCSCorrelationFunction{ExactRealCorrelationFunction{Fermion}}
```

!!! note "严格核 `exact_bcs_Δt` 的消费契约 = 冻结核字面放置语义"
    严格 BCS 核返回同一容器类型 `BCSCorrelationFunction`，四块的**消费语义与冻结核
    完全一致**（= GTEMPO AnomalousPairing 四键消费）：两味皆物理粒子（ρ₀ 真空），
    `uu`→(ā↑,a↑)、`dd`→(ā↓,a↓)、`ud`→(ā↑,ā↓) 反常对产生、`du`→(a↓,a↑) 反常对湮灭。
    下游与冻结核走同一 PartialIF 装配路径。契约、ED 端到端证书与消费参考实现见
    [ExactKernel Contract](@ref "ExactKernel Contract")。（2026-11-25 的 Nambu
    翻倍前身只可按空穴字典消费，已退役 @ git 82a2368。）

## GaussianStates 扩展

弱依赖 `GaussianStates` 激活：`FermionicGaussianState(corr)` /
`BosonicGaussianState(corr)` 直接由杂化函数构造 IF 系数态（operator-space
纠缠熵入口）。扩展加载失败会被测试门静默降级；OSEE 割约定与稠密交叉验证
见 `test/osee.jl` 头注与 QuAPI 文档的 IF OSEE 页。

## 注意事项

1. **BCS 只支持 μ = 0**：严格核对 μ ≠ 0 抛 `ArgumentError`（现行契约）。
2. **玻色零频奇异性**：μ = 0 且谱支撑触及 ε = 0 时玻色求积抛 `DomainError`。
3. **对角元读法**：[`CorrelationMatrix`](@ref) 对角 = 两排序之和
   `ηⱼₖ[1] + ηₖⱼ[1]`；冻结核把接触约定在 `ηⱼₖ[1]`（`ηₖⱼ[1] = 0`）。
4. **δτ/δt 旋钮**：统一入口与直接调用的 `δτ`（虚时/混合）缺省 `β/Nτ`，
   显式传入时透传到网格/细胞演化。
5. **严格容器的 sector**：严格核的分支块相互独立，点值容器的 sector 推导
   不适用——严格容器 `branch` 无损直取，请勿把严格核的块塞回点值容器。
