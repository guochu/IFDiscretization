# ExactKernel Contract

`ExactKernel` 族（现行 `ExactEqualDistantKernel`）的严格核是**纯浴对象**：
签名与冻结核一致，不含任何杂质信息（无 ε_d、无劈分阶数）——消费侧自行
携带杂质门相位（K 链门；裸核契约 2026-11-28 起无接口反测度，见 GTEMPO
`sysdynamics_exact`）。容器块 = **Keldysh 内嵌形**（2026-12-04
statistics-parameter plan §3.4），消费侧零符号直读。

**分派面（2026-11-25 轴面收敛；BCS 实时严格核 2026-11-26 换代为粒子字典）**：
严格计算支持
**实轴**——费米 `exact_fermionic_Δt` 与 BCS `exact_bcs_Δt`（粒子字典）。
2026-12-25 后端收口：消浴统一走归一化接缝的高斯引擎（`:global` 缺省 / `:cycle`，
只在 `EDToulouseSolver` 里配置），旧块三对角 Schur 链装配（2026-12-24 之前的实现）
退役，旧实现见 git 历史。虚轴（`exact_fermionic_Δτ`）、混合轴（`exact_fermionic_Δm`）、
玻色族（`exact_bosonic_Δτ/Δt/Δm`）与 BCS 虚/混轴（`exact_bcs_Δτ/Δm`）
已退役——统一入口对相应 scheme 路由抛「未实现」；scheme 类型层保留为
恢复挂载点，机器描述与恢复前置见包 README todolist（金标准测试与实现见
git 历史）。

## 费米实轴：归一化接缝的高斯消元（现行唯一严格面）

入口：`exact_fermionic_Δt(f; β, N, t, μ, gfsolver) -> (ExactRealCorrelationFunction{Fermion}, normdelta)`
（均匀网格）。带踢「算符忠实」核（逐 cell 非均匀调度 + `kicks` 幺正门相位）的
构造是**测试 helper**（`test/exact/_kicks_helper.jl` 的
`exact_fermionic_Δt_cells`，Z ≡ 1 锚专用），不在包导出契约内。

- **构造（相干高斯图 + 归一化接缝）**：门 = 前向 N + 后向 N 的均匀单粒子
  传播子 ``u = e^{-i\delta t\cdot h_0}``（``h_0`` 一次本征分解、对角相位闭式
  重建），占据数归一化热边 ``\mathrm{boundary}=(\bar n, n)`` 进接缝；
  `_gaussian_coherent` 消浴（`:global` = 全部浴变量联立的稀疏强主元求解、
  `:cycle` = 轮廓一圈转移积 + 浴维接缝方程），`_normal_gaussian_dual` 做高斯
  傅里叶变换（``\det H``、``+\mathbb 1`` 补接口分辨率）转反 Wick 字典，
  `_realtime_container` 按支重排出货。独立稠密参照 =
  `test/exact/realtime_backends.jl::_rt_dense_oracle`（含 256 位审计）。
- **normdelta** 由对偶层给出（浴归一化接缝行列式 × ``\det H``）；
  装配契约 ``Z = \text{normdelta}\cdot\text{轮廓收缩}``（比值观测量严格相消）。
- **消费侧严格性**：消费收缩 = 同调度**直接 Trotter 离散链的迹，任意
  ε_d 机器精确**（消费参考 = GTEMPO `exactif_pipeline`）；带踢「算符忠实」
  核的底层 W/Schur 数学以测试 helper（`test/exact/_kicks_helper.jl`）
  持有 Z ≡ 1 锚。
- **真空占据读出**：``\bar n_{\mathrm{vac}} = Z\cdot(1-A^{-1}[\bar a^-_N,\ a^+_N])``。
- 腿基 = 胞 c = 1..N × ± × (a, ā)（容器块下标 c ↔ cell c）。
  容器**没有零占位点**（2026-11-30 去零占位；此前 = N+1 点、点 1 恒零，消费侧取
  子块 [2:N+1, 2:N+1]）——消费侧直接拷块。
- **温度范围（2026-12-12 热边配平）**：``\beta`` 取任意非负数，**含 ``\mathrm{Inf}``
  （零温；``fermionicvacuum`` / ``discretefermionicvacuum`` 的 ``bath.β`` 就是
  ``\mathrm{Inf}``）**，有占据模（``\varepsilon_k<0``）也合法。热边按占据数形式
  装配（boundary = ``n``/``\bar n``，条目 ``O(1)``）：两个后端都不构造浴 Gibbs
  指数，低温下核块与 normdelta 不溢出、不抵消。2026-12-12 之前热边是未归一的
  Gibbs 权重 ``e^{-\beta\varepsilon}``：``\beta=\mathrm{Inf}`` 且有占据模时 LAPACK 抛
  ``matrix contains Infs or NaNs``；有限 ``\beta`` 下 normdelta 的相对误差随 ``\beta``
  近似指数增长（半满连续谱 GL-64 实测 ``\beta=20`` 时 1e-13–1e-11、``\beta=30`` 时
  1e-9–1e-7），``\beta\approx35`` 溢出成 NaN。

## BCS 实轴：粒子字典（2026-11-26 换代）

入口：`exact_bcs_Δt(f; β, N, t, Δ, μ, gfsolver) -> (BCSCorrelationFunction{ExactRealCorrelationFunction{Fermion}}, normdelta)`
（μ 只支持 0；统一入口 `Δt(bath; scheme=ExactEqualDistantKernel(s))` 分派取核）。
更早的前身（2026-11-25 的 Nambu 翻倍链，↓ 味 = 空穴模式 ``X = d^{\downarrow\dagger}``，
只可按 X 契约消费）经用户裁决退役——下游需要冻结核式直接消费。

- **腿基**：与费米核同构——四个容器块（`uu`/`dd`/`ud`/`du`）各分支对都是
  N×N，块下标 c = 1..N ↔ cell c，无零占位点（2026-11-30 去零占位），消费侧直接拷块。
- **消费契约 = 冻结核字面放置语义**（= GTEMPO AnomalousPairing 四键消费）：
  两味 ``d^\uparrow``/``d^\downarrow`` 皆物理粒子（ρ₀ 真空、两带门相位
  ``e^{-i\varepsilon_d t}``），跨支 Keldysh 号构造期收编（容器块 = Keldysh
  内嵌形，2026-12-04 statistics-parameter plan §3.4）——下游与冻结核同一
  PartialIF 装配路径，零特例、零符号直读：

  | 容器字段 | 消费腿对 | 物理含义 |
  |---|---|---|
  | `uu` | ``(\bar a^\uparrow, a^\uparrow)`` | 正常（↑ 味） |
  | `dd` | ``(\bar a^\downarrow, a^\downarrow)`` | 正常（↓ 味） |
  | `ud` | ``(\bar a^\uparrow, \bar a^\downarrow)`` | 对产生 ``d^\uparrow{}^\dagger d^\downarrow{}^\dagger`` |
  | `du` | ``(a^\downarrow, a^\uparrow)`` | 对湮灭 ``d^\downarrow d^\uparrow`` |

- **构造**（全 Gaussian，归一化接缝；对 Fock 精确）：
  1. 门 = 两带杂质接口 + 浴的均匀单粒子传播子（内部粒子–空穴变量下
     ``d^\uparrow`` 与 ``d^{\downarrow\dagger}``，门是 ``2(K+1)`` 阶，见
     `_bcs_spectral_data`），前向 N + 后向 N。
  2. 热边 = 配对浴 Gibbs 态的占据数矩阵（BdG 本征基的 ``n`` 与 ``\bar n``，
     ``\mathrm{boundary}=(\bar n, n)`` 进接缝；无需辅助模式）。
  3. `_gaussian_coherent(gates, 2, backend; boundary)` 在内部粒子–空穴变量下
     消浴，`_bcs_gaussian_dual` 做部分粒子–空穴傅里叶变换 + 全反 Wick 变换
     转回**物理粒子四通道**，`_realtime_container` 逐通道出容器。
- **normdelta** 由 `_bcs_gaussian_dual` 给出（浴归一化接缝行列式 × 高斯傅里叶
  ``\det H``；内部 PH 常数相位与物理浴配分函数在接缝处已合并）；
  V→0 极限核平凡、normdelta → 1。
- **温度范围（2026-12-12 热边配平）**：``\beta`` 取任意非负数，**含 ``\mathrm{Inf}``
  （零温；``bcsvacuum`` / ``discretebcsvacuum`` 的 ``bath.β`` 就是 ``\mathrm{Inf}``）**，
  ``\Delta=0`` 与 ``\Delta\ne0`` 都合法。热边 = BdG 本征基的占据数矩阵
  （条目 ``O(1)``）：低温下不溢出、不相消。2026-12-12 之前热边是未配平写法
  （``\Delta=0`` 的占据对上角块 ``=e^{|\beta\varepsilon|}`` 在
  ``\beta|\varepsilon|\gtrsim709`` 即 Inf、``Z_B`` 更早溢出，``\beta=\mathrm{Inf}`` 时 NaN）。
- **Δ=0 退化（全部谱）**：BCS 浴 = 两个独立费米浴（``P_k``、``Q_k`` 同在 ``+\varepsilon_k``）：
  `uu` == `dd` == 费米核（谱 ε）逐位，``ud = du \equiv 0``，normdelta = 费米 normdelta²。
- **ED 端到端证书**：冻结核字面放置语义的世界线消费
  （`test/exact/_worldline.jl`，GTEMPO 严格核消费语义的紧凑翻译）的
  ``Z \equiv 1``、``\bar n_\uparrow``、``\bar n_\downarrow``、
  ``\langle d^\downarrow d^\uparrow\rangle``、``\langle d_\uparrow^\dagger d_\downarrow^\dagger\rangle``
  == 多模 Fock ED 门序列链（``4\cdot 4^K`` 维）机器精度：一般谱 × Δ ∈ {0, 实, 复}
  × orders 1/2 × N × ``\varepsilon_d``。

## 金标准（test/exact/）

严格性的机器级证据：装配输出对**直接 Trotter 定义级锚定**（逐位/机器精度）。

| 文件 | 断言层次 |
|---|---|
| `fermionic_realtime.jl` | Z ≡ 1 证书（任意 εd/调度）＋ 门序列 ED 锚 ＋ 大 N ＋ 阶数标度 ＋ **uniform 核世界线消费证书**（Z≡1 + n̄ == Fock ED 门序列链；非对称谱 × orders 1/2 × 真空/占据初态，`_worldline.jl` + `_fermion_ed_chain.jl`）＋ 参数角点双后端互检（:cycle vs :global ≤1e-12） |
| `lowtemp_realtime.jl` | **低温 / 零温（:global 与 :cycle 双后端）**：费米 / BCS 严格核在 β = Inf（真空浴、含占据模 / 占据对）与 β = 1e4、1e6 下世界线消费 == Fock ED（Z≡1 + 占据数 + 反常关联）＋ 费米核对稠密归一化接缝 oracle（`_rt_dense_oracle`，独立求解路径）＋ BCS Δ=0 锚 ＋ β 守卫与统一入口对真空浴的分派 |
| `bcs_realtime.jl` | **ED 端到端证书（冻结核字面放置语义）**：Z≡1 + n̄↑ + n̄↓ + 反常关联 == 多模 Fock ED（T8）＋ **结构化装配 == 独立 Fock 稠密参照**（T0d，`_bcs_physical_ref.jl`：Fock cell + Fock 热边 + 稠密 ``B\backslash C^{\mathsf T}``）＋ Δ=0 退化逐位（T1）＋ ν 锚（T2）＋ Δ-连续/复 Δ 结构 ＋ 守卫 ＋ raw 参照自检（== 16 维 Fock ED）＋ 分派 ＋ Pfaffian 主元交换回归（T7） |

退役轮廓/统计的金标准（fermionic_imagtime 123 项、fermionic_mixedtime 37 项、
bcs_imagtime 17 项、bcs_mixedtime 25 项）随实现入 git
历史——恢复时按 README todolist 的恢复前置立项。

## 开放项

- 非均匀/逐 cell 调度的独立 scheme 类型与调度表 API（入口已备）。
- GL-M 连续谱大规模基准（严格核实轴路线）。
- 退役族恢复（虚轴/混合轴/玻色/BCS 虚混轴，见 README todolist 恢复前置）。
