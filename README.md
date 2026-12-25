# IFDiscretization.jl

离散影响泛函（IF）装配层：以 `DiscretizationScheme` 虚类封装「离散 IF 怎么
算」。统计（玻色 / 费米 / BCS）由 bath 对象类型承担（`Δτ / Δt / Δm` 的第一个
输入必须是 bath），核技术由 scheme 关键字承担。由 QuAPI 忠实移植而来。

约定：配对矩阵的指数负号吸收进 hybridization 本身（"Our convention is to
absorb the negative sign in the exponent of the IF"）。

## 统一入口

```julia
using IFDiscretization, ImpurityModelBase

bF = fermionicbath(semicircular(), β = 2.0, μ = 0.3)

Δτ(bF; N = 32)                                  # 虚时（反周期环），δτ = β/N
Δt(bF; N = 16, t = 0.8)                         # 实时闭 Keldysh 轮廓，δt = t/N
Δm(bF; Nτ = 8, Nt = 8, t = 0.8)                 # 混合 Kadanoff–Baym L 轮廓
```

`Δτ/Δt/Δm` 双层分派：第一层 = bath 统计类型（`AbstractFermionicNormalBath` /
玻色 / `BCSCorrelationFunction` 的 bath），第二层 = `scheme::DiscretizationScheme`。

### 无穷温窗（无限链）

`infinite_Δτ` / `infinite_Δt` 是统一入口之外的另一族入口：β → ∞ 虚轴 / t → ∞
实轴的平移不变冻结核（`src/infinitetime/`），Toeplitz 向量逐 lag 增长到衰减判据
命中——阈值 `rtol·δ²`（连续 hybridization function 的幅度阈，截断时刻与步长无关；
虚轴最新元素 ≤ 阈值即停，实轴最近半个窗全部达标后回裁到半窗），或撞上窗口帽
`β` / `t`（撞帽则告警并截在帽上）。

```julia
using IFDiscretization, ImpurityModelBase

vac = BosonicVacuum(Leggett())                    # 零温浴
x = infinite_Δτ(vac; δτ = 0.1)                    # 逐 lag 增长到衰减（rtol = 1e-4，阈值 = 1e-4·δτ²；窗口帽 β = 200）
IFDiscretization.compute!(x; rtol = 1e-6)        # cache 可续长（compute! 不导出）
corr = ImagCorrelationFunction(x)                 # → 标准容器（副本）；统计取自浴

bath = fermionicbath(semicircular(); β = 1.0, μ = 0.0)
y = infinite_Δt(bath; δt = 0.05, t = 50.0)        # 实轴：闭 Keldysh 轮廓
Gpm = branch(y, :+, :-)                           # 四支 Keldysh 块之一（CorrelationMatrix 副本）
corr = RealCorrelationFunction(y)                 # → 标准容器（交叉对存储）
```

- **不属于 `Δτ/Δt/Δm`，没有 `scheme`**：只支持 QuAPI 冻结核——逐 lag 值就是
  `fermionic/bosonic/bcs_Δτ/Δt` 的同一批求积，帽绑定的 cache 转成标准容器后与
  同窗有限核**逐位相同**。
- **虚轴只收零温浴**（`FermionicVacuum` / `BosonicVacuum` / `BCSVacuum`）：有限 β
  浴的虚时 lag 公式越过 τ = β 后不衰减，没有「无穷虚时核」可言（有限 β 浴是
  `MethodError`）。实轴有限 β 与零温都合法。
- **三个浴族都有**：费米、玻色、BCS。BCS 的两个 cache 是 QuAPI 没有的——四个
  Bogoliubov 折叠谱各自增长，转换走 `bcs_Δτ/Δt` 同一段组合代码。实轴 cache 存
  四个独立向量（复值谱安全，同 `fermionic_Δt`）。玻色浴的两条入口就是
  InfiniteTEMPO 消费的接口面（`branch(x, b1, b2)` 四支、`x.ηⱼₖ` / `x.ηₖⱼ`，与
  QuAPI 同名同义、数值逐位相同）。
- 只导出两个入口；cache 类型与 `current_size` / `current_temperature` /
  `current_time` / `compute!` / `compute_next!` 不导出，经 `IFDiscretization.`
  限定名取用。

## 离散方案（src/schemes.jl）

```
DiscretizationScheme
├── FrozenKernel
│   └── QuAPI()                            # 一阶 Trotter 冻结核（默认；现行统一入口唯一方案）
└── ExactKernel                            # 严格核抽象族（类型层保留）
    └── ExactEqualDistantKernel(solver)    # 等距离散严格核
        └── solver::ToulouseSolver
            ├── EDToulouseSolver(nbath; backend=:global)
            └── AnaToulouseSolver()        # 解析路线（扩展位，未实装）
```

严格核支持普通费米浴与 BCS 浴的实轴、纯虚时和 L 形轮廓，玻色严格核尚未实现。
直接调用 `exact_fermionic_Δτ/Δt/Δm` 或 `exact_bcs_Δτ/Δt/Δm` 返回
`(corr, normdelta)`；bath-first `Δτ/Δt/Δm` 返回 corr。

消浴算法统一配置在 solver 中：

```julia
solver = EDToulouseSolver(64; backend=:cycle)
scheme = ExactEqualDistantKernel(solver)
corr = Δτ(bath; N=32, scheme)
corr, normdelta = exact_fermionic_Δτ(bath.spectrum;
    β=bath.β, μ=bath.μ, N=32, gfsolver=solver)
```

| 浴与轮廓 | 支持的 backend | 缺省 |
| --- | --- | --- |
| 普通费米实轴、BCS 实轴 | `:cycle`、`:global` | `:global` |
| 普通费米纯虚时、L 形 | `:cycle`、`:global` | `:global` |
| BCS 纯虚时、L 形 | `:cycle`、`:global` | `:global` |

`EDToulouseSolver(64)` 等同于 `EDToulouseSolver(64; backend=:global)`：
所有轮廓的缺省消浴算法统一为 `:global`（全部浴变量联立成稀疏系统一次分解，
全温域稳定），不因温度或求解结果切换算法。
不支持的浴／轮廓／backend 组合报 `ArgumentError`，不会忽略配置。
`:cycle` 是热轮廓上的低温稳定快速路线：纯虚时轮廓的均匀门走**谱接缝**
（浴块本征基下的标量闭式），L 形（混合轴）走**谱-实分解**（虚时段在浴块
本征基下解析、实时段 O(1) 递推、占据/空分块 Schur 接缝）——任何 β 都不
溢出、不相消。global 使用强主元稀疏局部图求解，全温域稳定。
实轴 cycle / global 使用占据数归一化热边（与已退役的旧反对称消元路线逐值一致，
旧实现见 git 历史），支持 `β=0`、有限温度及 `β=Inf`，
不构造可能溢出的浴 Gibbs 指数。实轴 cycle 只求解浴维数的闭合矩阵；
global 保留所有浴切片，分批求解大稀疏系统。两者输出与旧消浴路线相同的
物理粒子关联容器和 normdelta，可由同一个 GTEMPO 路径积分接口消费。
两者共享 coherent 中间表示；其浴闭合矩阵或最终对偶矩阵奇异时可能失败。
热轮廓要求共同有限正 β，完整收缩给出 Z_tot/Z_B；实轴保留原有归一化与零温支持。

严格核的公共 Gaussian 消浴代码位于 `src/exact/`：

| 文件 | 职责 |
|---|---|
| `gaussian_cycle.jl` | 普通浴／BCS 共用的 cycle 递推与闭合求解 |
| `gaussian_sparse.jl` | 共用的浴图装配、主元分解和批量稀疏求解 |
| `gaussian_dual.jl` | coherent 核转为普通浴及 BCS 物理粒子通道 |
| `gaussian_baths.jl` | 谱验证、单粒子 Hamiltonian 与传播门 |

普通浴和 BCS 的实时适配分别放在 `fermions/exact/real.jl` 与 `bcs/exact/realtime.jl`，
组织实轴门序列和归一化浴初态边界；各自的 `thermal.jl` 组织纯虚时／L 形门序列、
配分函数修正及容器适配。各轮廓共用上述消浴核心。实时共用参数检查位于
`exactif_util.jl`，时间顺序到分支块的容器适配位于 `exactcorrstorages/strictreal.jl`。
热轮廓的迹边界合并首尾浴切片；实轴归一化初态边界
保留独立的首尾浴切片，以支持零温。BCS 热轮廓也可通过 solver 选择 cycle；缺省一律为 global。

backend 仅通过 solver 配置。`exact_*`、bath-first 和 GTEMPO 核构造入口
不接受独立的 `backend=` 关键字，旧调用应迁移至上述 solver 写法。

## 输出容器

| 轮廓 | 冻结核（`QuAPI()`） | 严格核（普通费米／BCS） |
|---|---|---|
| `Δτ` | `ImagCorrelationFunction{Fermion/Boson}` | `ExactImagCorrelationFunction{Fermion}`；BCS 为四通道包装 |
| `Δt` | `RealCorrelationFunction{Fermion/Boson, A}` | 费米 `ExactRealCorrelationFunction{Fermion}`、BCS `BCSCorrelationFunction{ExactRealCorrelationFunction{Fermion}}`（直连同返回 normdelta） |
| `Δm` | `MixedCorrelationFunction{Fermion/Boson, A}` | `ExactMixedCorrelationFunction{Fermion}`；BCS 为四通道包装 |

容器首参数 = 粒子类型 `P`（`Fermion`/`Boson`，自 ImpurityModelBase 再导出，
`particletype` 查询；2026-12-04 statistics-parameter plan）。**符号契约**：
`branch` 返回的块就是它进入 IF 指数时的系数——费米容器的统计相关相对号
（混合轴 τ↔rt 块 +i·ζ / 玻色 −i·ζ）与严格实时核的跨支 Keldysh 号都在 IFD
装配期写进存储，下游零符号直读。

- 点值容器（src/corrstorages/）：Toeplitz/分支块的解析关联函数存储，
  `branch(x; b1, b2)` 按统一约定读分支块。
- 严格容器（src/exactcorrstorages/）：装配级**配对矩阵**的稠密分支块字段——
  `ExactRealCorrelationFunction` 四块（G₊₊/G₊₋/G₋₊/G₋₋）；
  `G[b1,b2][i,j]` = 系数 ā^{b1}_i·a^{b2}_j，节点序 = 冻结核 contour_ordering
  约定。`branch` 切片直取真块（无损——严格 Δ 的块相互独立，点值容器的
  sector 推导不适用，数值定谳见金标准头注）。

## 严格核契约（费米实轴；BCS 实轴契约见下节）

严格性机制 = **归一化接缝的高斯消浴**（相干高斯图 + 占据数热边 +
`:global`/`:cycle` 引擎；2026-12-25 后端收口，旧的块三对角 Schur 链装配退役，
旧实现 @ git 8bb3905 及更早）。杂质 kick 相位（幺正门
`x = e^{−iα·ε_d}`）不进核——**纯耦合项契约**（核内无任何杂质信息），
消费侧（K 链门）自行携带。**裸核契约（2026-11-28）**：消浴图表
吸收的 −1 接口分辨率单位（(+,+)/(-,-) 同支等时对角接触位，幂零像
`exp(−x̄x)`）在对偶层就地补回（`_normal_gaussian_dual` 的 `+I`）⟹ 核 = 物理
裸 IF 双线性型（可加）；旧消费侧接口反测度 `counter_c = +1`（compact 核的
对消因子）退役——消费者**不得**再乘（证据 GTEMPO
debug/kernel_measure_subtraction/）。

| 入口 | 轮廓 | Z 证书（normdelta 定义） | 金标准（test/exact/） |
|---|---|---|---|
| `exact_fermionic_Δt` | 闭 Keldysh 开线 | **Z ≡ 1 机器（任意 ε_d/调度）**；`n̄_vac = Z·(1 − A⁻¹[ā⁻_N, a⁺_N])` | fermionic_realtime.jl ＋ lowtemp_realtime.jl（零温 / 大 β）＋ realtime_backends.jl（稠密接缝 oracle） |

- 补零 pair 网格调度（每 gap 一 Trotter 因子）下：order 2 = Strang 门链
  （n̄ 斜率 2.0）、order 1（n̄ 斜率 1.05）——两阶真实分离。
- 带踢「算符忠实」核（逐 cell 调度 + `kicks` 门相位，Z ≡ 1 锚）= 测试 helper
  `test/exact/_kicks_helper.jl`，不在包导出契约内。
- **温度范围（2026-12-12 热边配平）**：β 取任意非负数，**含 `Inf`（零温；
  `fermionicvacuum` / `discretefermionicvacuum` 的 `bath.β` 就是 `Inf`）**，有占据模
  （ε_k < 0）也合法。热边按占据数形式装配（boundary = n / n̄，条目 O(1)），
  normdelta 由对偶层给出、全程无溢出项。2026-12-12 之前热边是未归一的 Gibbs 权重 e^{−βε}：
  β = Inf 且有占据模时 LAPACK 抛 `matrix contains Infs or NaNs`；有限 β 下 normdelta 的
  相对误差随 β 近似指数增长（半满连续谱 GL-64 实测 β = 20 时 1e-13–1e-11、β = 30 时
  1e-9–1e-7），β ≈ 35 溢出成 NaN。金标准 lowtemp_realtime.jl。
- 虚轴（`exact_fermionic_Δτ`）与混合轴（`exact_fermionic_Δm`）严格核已退役
  （2026-11-25 轴面收敛）——契约与金标准见文末 todolist。

## BCS 严格核（实时；粒子字典）

`exact_bcs_Δt`（粒子字典，2026-11-26 换代；前身 = 2026-11-25 的 Nambu
翻倍链，经用户裁决退役 @ git 82a2368）——**消费契约 = 冻结核字面放置语义**
（= GTEMPO AnomalousPairing 四键消费）：两味 d↑/d↓ 皆物理粒子、ρ₀ 真空，
`uu`→(ā↑,a↑)、`dd`→(ā↓,a↓)、`ud`→(ā↑,ā↓)（对产生）、`du`→(a↓,a↑)（对湮灭）；
跨支 Keldysh 号构造期收编（容器块 = Keldysh 内嵌形）。下游与冻结核同一
PartialIF 装配路径，零特例、零符号直读。

构造（全 Gaussian，归一化接缝——对 Fock 精确）：① 门 = 两带杂质接口 + 浴的
均匀单粒子传播子（内部粒子–空穴变量下 d↑ 与 d↓†，门是 2(K+1) 阶，见
`_bcs_spectral_data`），前向 N + 后向 N；② 热边 = 配对浴 Gibbs 态的占据数矩阵
（BdG 本征基的 n 与 n̄，`boundary=(n̄, n)` 进接缝）；③ `_gaussian_coherent`
在内部粒子–空穴变量下消浴，`_bcs_gaussian_dual` 做部分粒子–空穴傅里叶变换 +
全反 Wick 变换转回**物理粒子四通道**（`+I` 补接口分辨率），`_realtime_container`
逐通道出容器。normdelta 由 `_bcs_gaussian_dual` 给出（浴归一化接缝行列式 ×
高斯傅里叶 det(H)；内部 PH 常数相位与物理浴配分函数在接缝处已合并）。

**温度范围（2026-12-12 热边配平）**：β 取任意非负数，**含 `Inf`（零温；`bcsvacuum` /
`discretebcsvacuum` 的 `bath.β` 就是 `Inf`）**，Δ = 0 与 Δ ≠ 0 都合法。热边 = BdG
本征基的占据数矩阵（条目 O(1)），低温下不溢出、不相消。2026-12-12 之前热边除以
真空权重 a = ⟨00|e^{−βH_k}|00⟩：Δ = 0 的占据对上角块 = e^{|βε|}（β|ε| ≳ 709 即 Inf）、
Z_B = ∏(1+r)² 更早溢出，β = Inf 时 NaN。

**证书**（`test/exact/bcs_realtime.jl`）：冻结核字面放置语义下世界线消费的
Z≡1、n̄↑、n̄↓、⟨d↓d↑⟩、⟨d†↑d†↓⟩ == 多模 Fock ED 门序列链，机器精度
（一般谱 × 实/复 Δ × orders 1/2 × N；T8）；结构化装配 == **独立** Fock 稠密参照
（T0d）。Δ=0 退化：`uu` == `dd` == 费米核（谱 ε）逐位、`ud = du ≡ 0`、
normdelta = 费米 normdelta²；V→0 极限核平凡、normdelta→1。
**低温 / 零温证书**（lowtemp_realtime.jl，:global 与 :cycle 双后端）：β = Inf 与
β = 1e6 下同一套世界线消费 == Fock ED。
`exact_bcs_Δτ/Δm` 已恢复为有限正 β 的严格热轮廓核，支持 sparse / cycle；
用法和边界见上文「严格核」说明。BCS 的 QuAPI 冻结核路线（`bcs_Δτ/Δt/Δm` +
`Δτ/Δt/Δm(bath; scheme=QuAPI())`）**不受影响**。

## GaussianStates 扩展（ext/）

弱依赖 `GaussianStates` 激活：`FermionicGaussianState(corr)` /
`BosonicGaussianState(corr)` 由 hybridization function 直接构造 IF 系数态
（OSEE 熵割约定见扩展头注）。ifmatrix 稠密装配层已从包核心删除，其机器
（稠密装配等，全轮廓 raw 直构）由本扩展自携；`test/osee.jl` 经
`Base.get_extension(IFDiscretization, :IFDiscretizationGaussianStatesExt)`
消费。测试门（runtests.jl 的探测）只作兜底：正常情况下 osee 已随全量套件
运行（见「测试」节），仅 test/Manifest 的 dev path 失效时才降级跳过。

## 测试

```
test/api/        关联函数 API（语义/约定 + spinboson ED 对拍 + Grassmann-Pfaffian 装配语义；
                 末尾的 imagtime / realtime / bcs 含无穷温窗 infinite_Δτ/Δt：QuAPI 六个 testset 移植 +
                 帽绑定 cache ≡ 有限核前缀逐位、虚轴只收零温浴、InfiniteTEMPO 消费面等钉）
test/osee.jl     GaussianStates 扩展（corr → 系数态 OSEE）；经 test/Project.toml +
                 test/Manifest.toml 进 Pkg.test 沙盒，全量套件必含此节
                 （test/Manifest 只登记母依赖图之外的 dev 包，与母图重名会
                 触发沙盒合并报错；GaussianStates 的 LinearAlgebra 以
                 weakdeps 表声明——stdlib 无需 manifest 条目）
test/quapi/      冻结核自由模型阶数断言 + 存档逐字节回归（18+1 CSV × orders 1/2）
test/exact/      实轴严格核金标准：fermionic_realtime.jl（费米严格核契约 +
                 uniform 核世界线消费证书）与 bcs_realtime.jl（BCS 粒子字典核：
                 冻结核字面放置语义的 ED 端到端证书 + 闭式/结构化 ↔ 独立 Fock
                 稠密参照 + Δ=0 退化 + ν 锚 + Pfaffian 回归）；
                 lowtemp_realtime.jl = 热边配平（2026-12-12）：β = Inf（真空浴、含占据模）
                 与大 β 的费米 / BCS 严格核对 Fock ED 证书 + 例程层 edge_scale 自检 +
                 配分比对高精度 BigFloat 原式 + 结构化 ↔ 稠密 + 守卫与统一入口分派；
                 _worldline.jl = GTEMPO 严格核消费语义的世界线求值器，
                 _bcs_ed_chain.jl / _fermion_ed_chain.jl = Fock ED 门序列链参照，
                 _bcs_physical_ref.jl = BCS 严格核的独立 Fock 稠密参照。
                 退役路由的分派行为（抛「未实现」）由 runtests.jl 的 scheme
                 分派 testset 钉住
```

全量：`julia --project=. test/runtests.jl` 或 `Pkg.test()`（当前 20191 绿，单线程约 21 分钟——无穷温窗
的移植测试占其中约 7 分钟，QuAPI 原参数的 `infinite fermionic Δt`（窗口 t = 100 ⟹ 1001 lag）
一个就 3 分钟；低温 / 零温金标准 lowtemp_realtime.jl 占 1739 项；勿加 `-t`、并设
`OPENBLAS_NUM_THREADS=1`（否则 BLAS 自己开线程，2026-12-12 实测反而拖到 30 分钟）、勿与其它
julia 进程并行）。`Pkg.test()` 的测试环境来自 test/Project.toml + test/Manifest.toml
（GaussianStates dev path；机制与维护规则见 test/Manifest.toml 头注）。

文档（Documenter，镜像 QuAPI 体系）：`julia --project=docs docs/make.jl`
构建到 docs/build/（KaTeX 本地自托管，file:// 可读）；
`julia --project=docs docs/liveserver.jl` 实时预览。

## 包结构

```
src/
├── IFDiscretization.jl        # 导出 + include 树
├── schemes.jl                 # DiscretizationScheme 类型层级
├── corrstorages/              # 点值容器（纯存储，无装配逻辑）
├── exactcorrstorages/         # 严格核配对块容器
├── contourindex.jl            # Grassmann/BosonicContourIndex + branch 访问器
├── bosons/  fermions/  bcs/   # 三统计 quapi/ 冻结核 + 费米 exact/ 严格核（实轴）+ 统一入口
├── infinitetime/              # 无穷温窗（无限链）冻结核：四个 cache + 逐 lag 增长 + infinite_Δτ/Δt 入口
├── defaults.jl  utility.jl
ext/
└── IFDiscretizationGaussianStatesExt.jl
docs/
├── make.jl  Project.toml  liveserver.jl   # Documenter 构建（KaTeX 自托管）
└── src/                                    # 文档源（Home/Guide/API/约定/严格核契约）
```

## TODO / 已知状态

**严格核退役面（2026-11-25 轴面收敛：严格计算只支持实轴）**——下列函数已删除，
统一入口（`Δτ/Δt/Δm`）对相应 `ExactEqualDistantKernel` 路由抛「未实现」；
scheme 类型层（`ExactKernel`/`ExactEqualDistantKernel`）保留为恢复挂载点。
恢复入口 = git 历史（本节条目随退役提交锁定 commit）。

- [ ] **虚时严格核 `exact_fermionic_Δτ`**（谱闭式 Schur O(K³+N·K+N²)；kick 线性
      析出 `Δ_IF(x) = x·Δ_IF(1)` 契约；金标准 = test/exact/fermionic_imagtime.jl
      @ git 历史）。恢复前置 = 严格核虚轴消费机器立项（GTEMPO ⑩ 着装管线 /
      HS 管线见 GTEMPO git）。
- [x] **混合轮廓严格核 `exact_fermionic_Δm`**：已随 2026-12-24 的热轮廓严格核
      （PR #1）恢复（有限正 β，门序列 = τ 升序 + 前向 + 后向；金标准
      test/exact/thermal/normal.jl）。本条目的旧「L 轮廓装配契约」描述对应
      2026-12-24 之前的实现，见 git 历史。
- [ ] **玻色严格核族 `exact_bosonic_Δτ/Δt/Δm`**（每模时间域闭式的**点值**实现，
      `CorrelationMatrix` Toeplitz 存储；未升级装配级契约——缺 `(容器, normdelta)`
      元组返回、kicks 门相位接口、装配级配对块存储（玻色 pairing 结构需单独
      设计，非费米四块的直接推广）、块结构求解、金标准；玻色无 Nambu 结构、
      严格性机制（每模位移型闭式 vs 费米 Schur）不同，不能照搬费米机器）。
      恢复前置 = 玻色装配级契约设计 + 消费面立项。
- [x] **BCS 严格核族 `exact_bcs_Δτ/Δt/Δm`**：实时轴 Δt = 粒子字典
      `exact_bcs_Δt`（2026-11-26 换代；2026-12-25 后端收口后消浴 = 归一化接缝
      高斯引擎，旧的块三对角 Schur 链装配退役、实现见 git 历史；消费契约 =
      冻结核字面放置语义 = GTEMPO
      AnomalousPairing 四键消费；前身 = 2026-11-25 Nambu 翻倍链（↓ 味 = 空穴
      模式 X，只可按 X 契约消费），经用户裁决退役 @ git 82a2368；计划 =
      plan/bcs-realtime-exact-kernel-plan.md rev 4）。证书：冻结核字面放置语义下
      Z≡1 / n̄↑ / n̄↓ / 反常关联 == Fock ED 机器精度（一般谱 + 复 Δ +
      orders 1/2）；结构化装配对独立 Fock 稠密参照机器精度。
      raw 闭式 = 测试参照 helper `_bcs_raw_reference.jl`、16 维 ED 工厂
      `_bcs_ed_utils.jl`。**下游**：GTEMPO 侧 BCS 严格核 blockification +
      `exactif_bcs_pipeline`（2026-11-26 同批接线；2026-12-04 起核块零符号
      直读——统计/Keldysh 相对号在 IFD 装配期收编）。Δτ/Δm 已恢复；
      当前热轮廓支持 cycle / global（缺省 global），四通道及 GTEMPO 消费由
      独立 Fock ED 回归覆盖。

**其余已知状态**

- [ ] 非均匀/逐 cell 调度的 ExactKernel 族扩展位（`cells`/`kicks` 入口已备，
      缺独立 scheme 类型与调度表 API）。
- [ ] 连续谱大规模基准（performance/ 树的 GL-M 基准未覆盖严格核实轴路线）。
- [ ] 外部消费适配：GTEMPO 侧 `quapi_delta` 类适配器读旧 `hmat.Δ/basis`
      接口，需改读严格容器字段。
- [x] **`exact_fermionic_Δt` 装配升级**（2026-11-27 立项；2026-12-25 随后端收口
      了结——现行装配 = 归一化接缝的高斯消浴，:cycle 本身就是 O(N·K³) 级的
      结构化路线，本条目描述的「稠密 → 块结构迁移」不再需要；旧 formb 时代
      的分析与结论归档如下，函数/文件名以 git 历史为准）：src 导出入口曾走
      稠密消元
      （`fermions/exact/real.jl` 的 `effective = E + C·(B\Cᵀ)`，O((2KN)³) 时间 /
      O((KN)²) 内存——K=64、N=64 约 4.5 GB A 阵 + 分钟级 LU）；块结构求解
      **已存在且受测**：test/exact/_kicks_helper.jl `_exrt_schur_structured`
      （`exact_fermionic_Δt_cells` 的 BB·X = BI 仿射前推——双分支双对角 +
      热边/闭合边角块、det(BB) 闭式、O(N·K²·Limp + K³)；与稠密参照
      `_exrt_strict_kernel_dense` 机器等价受测），BCS 侧同类原语
      旧 BCS 链消浴原语已在 src（头注「原语维度无关」）。
      迁移 = 结构化装配（无 kicks 部分）提升进 src（fermions/exact/），
      `exact_fermionic_Δt` 等距 cells 径改调用（kicks 机器留测试侧不动）；
      验收 = 新径对现行 src 稠密径 kernel 逐块 + normdelta 机器精度、
      金标准阶梯全绿。附带订正（2026-11-27 已统一，结论与初记相反）：
      det(BB) 正确式 = **加号**「det(I + ΦΘΨ)」——契约节与 helper 代码
      （`detBB = det(I + Φ*Θ*Ψ)`，_kicks_helper.jl :186）一致，且被金标准
      「结构化 Schur vs 稠密参照（机器等价）」的 normdelta 1e-9 对拍锚定
      （fermionic_realtime.jl）；减号只在 helper 的 docstring/行内注释
      （笔误，与其自身代码矛盾），已改 :130/:179。
- [ ] **`exact_fermionic_Δt`/`exact_bcs_Δt` 的 normdelta 独立接口（kernel-only /
      normdelta-only 拆分）**（2026-11-27 分析定谳，立项前不动）：现状 =
      `(容器, normdelta)` 元组，normdelta 与 kernel 共享 Schur 中间量 G
      （Δ = −antisym(G⁻¹)、normdelta = ν·Pf(G)）——搭车边际成本可忽略
      （Pf O(L³) + ν O(N·K³) ≈ Schur 主导成本的 10⁻⁴），拆分本身**不省计算**；
      多浴/双 lead 加法亦不需要（GTEMPO `exactif_pipeline` 已按 ∏nd 消费、
      组合核 normdelta = 乘积免费；见 GTEMPO `Base.:+(::Exact, ::Exact)`
      因子化裁决门 src/correlationfunction.jl +
      plan/exactif_port_plan.md Phase B @ git，已删除 2026-11-27）。
      **【2026-11-28 裸核契约闭环，取代 11-27 实施门证伪记录】**旧 compact
      核的对角接触 −1 接口分辨率单位改为**构造期就地扣除**（裸核 = 物理裸
      IF 双线性型；同支等时对角 +1），消费端 counter_c=+1 反测度退役；
      `Base.:+(::Exact,::Exact)` 已实施（blocks 相加 + normdelta 相乘）。
      同带双浴加法 vs 并集谱单构造的残差 = 胞内 [V_A,V_B] 换位 O(δt²)
      同时/顺序耦合约定差（11-27 遗留残差 1.3e-7/1.4e-6 定谳；幂律探针 =
      GTEMPO/debug/kernel_measure_subtraction/）。历史证伪档案 =
      GTEMPO/debug/kernel_addition_plan/。同浴联合谱单构造（并集谱直连本
      入口）仍可用（同时耦合约定）。若为接口纯度立项：拆口在 IFD
      内部（两导出入口共享旧消浴原语；GTEMPO 侧只包 `weylcn` 同款便利
      函数，禁复刻 legpos/模表/ν 约定——两处真源）。normdelta-only 两路：
      ① 推荐 = 浴侧闭式 Π(1−n̄ₖ)·det(I + Φ·diag(θ)·Ψ)（即
      `_exrt_schur_structured` 的 detBB 部分——O(N·K³)、无 Pfaffian、
      无接口 Schur，仅消费浴模 + 调度；依赖 = 上一条迁移先行；两套 Z 闭式
      稠密 ν·Pf(G) vs 结构化 Π(1−n̄)·detBB 的机器等价须显式对拍钉死）；
      ② 备选 = 恒等式路 normdelta = ν/Pf(Δ̃)（Δ̃ = 容器块全反称补全 =
      −G⁻¹；容器块 2026-11-30 去零占位起即 N×N 胞号基、无占位行列，直接补全；Pf(G) = 1/Pf(Δ̃) 精确无符号歧义；前提 = normal 浴 G⁻¹ 同味块
      严格零、补全规则 = 缺向 −transpose）。裁决均 = 离散谱 + 小 N 对拍
      现行稠密径机器精度；大 N 硬化 = log-Pf（Parlett–Reid 累积 log|主元| +
      符号）。BCS 同构拆法：ν = |c₀|^{2N}·a_edge·|Pf(B)|/Z_B 已是浴侧
      闭式（chain schur 中间量）。
