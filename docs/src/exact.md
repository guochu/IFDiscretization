# ExactKernel Contract

`ExactKernel` 族（现行 `ExactEqualDistantKernel`）的严格核是**纯浴对象**：
签名与冻结核一致，不含任何杂质信息（无 ε_d、无劈分阶数）——消费侧自行
携带杂质门相位（K 链门；裸核契约 2026-11-28 起无接口反测度，见 GTEMPO
`sysdynamics_exact`）。容器块 = **Keldysh 内嵌形**（2026-12-04
statistics-parameter plan §3.4），消费侧零符号直读。

**分派面（2026-11-25 轴面收敛；BCS 实时严格核 2026-11-26 换代为粒子字典
FormB 链）**：严格计算支持
**实轴**——费米 `exact_fermionic_Δt` 与 BCS `exact_bcs_Δt`（粒子字典
FormB 链）。虚轴（`exact_fermionic_Δτ`）、混合轴（`exact_fermionic_Δm`）、
玻色族（`exact_bosonic_Δτ/Δt/Δm`）与 BCS 虚/混轴（`exact_bcs_Δτ/Δm`）
已退役——统一入口对相应 scheme 路由抛「未实现」；scheme 类型层保留为
恢复挂载点，机器描述与恢复前置见包 README todolist（金标准测试与实现见
git 历史）。

## 费米实轴：FormB 消元（现行唯一严格面）

入口：`exact_fermionic_Δt(f; β, N, t, μ, gfsolver) -> (ExactRealCorrelationFunction{Fermion}, normdelta)`
（均匀网格便捷封装；逐 cell 非均匀调度 + `kicks` 幺正门相位走内部入口
`IFD.exact_fermionic_Δt_cells(f; β, cells, μ, gfsolver, kicks)`，`cells[k]`
可取 0/负）。

- **构造（形态 B / FormB）**：接口槽（c = 1..N × 支 × (bar, eta)）+ bath
  配对（trace_final + forward(N) + backward(N)，每对 (γ̄,γ) 测度 −1）的
  总 Gaussian 经耦合演化 ``W = e^{-i\cdot\mathrm{cell}\cdot h}`` 缝合、热边
  ``e^{-\beta\varepsilon}`` 进 bath 块；Schur 消 bath 块
  ``E + C\cdot(B\backslash C^{\mathsf T})``、反对称化 ``G``、读矩阵
  ``\Delta = -\mathrm{antisym}(G^{-1})``。
- **normdelta = ``\nu\cdot\mathrm{Pf}(G)``**（``\nu`` = 浴链配分比
  ``\det(\mathbb{1}+BRB^{\dagger})/\det(\mathbb{1}+R)``，Pfaffian 走
  Parlett–Reid O(n³)）；装配契约
  ``Z = \mathrm{normdelta}\cdot\text{轮廓收缩}``（比值观测量严格相消）。
- **消费侧严格性**：消费收缩 = 同调度**直接 Trotter 离散链的迹，任意
  ε_d 机器精确**（消费参考 = GTEMPO `exactif_pipeline`）；带踢「算符忠实」
  核的底层 W/Schur 数学以测试 helper（`test/exact/_kicks_helper.jl`）
  持有 Z ≡ 1 锚。
- **真空占据读出**：``\bar n_{\mathrm{vac}} = Z\cdot(1-A^{-1}[\bar a^-_N,\ a^+_N])``。
- **BB 消元走块结构求解**（复杂度 ``O(N\cdot K^2\cdot L_{\mathrm{imp}} + K^3)``）：
  实时 = 双分支双对角 + 两角块
  ``\det(\mathrm{BB}) = \det(\mathbb{1}_K + \Phi\,\Theta\,\Psi)``；稠密参照
  `_exrt_strict_kernel_dense`（测试侧）保留（机器等价性受测，勿用于大规模）。
- 腿基 = 胞 c = 1..N × ± × (a, ā)，与接口槽同号（容器块下标 c ↔ cell c）。
  容器**没有零占位点**（2026-11-30 去零占位；此前 = N+1 点、点 1 恒零，消费侧取
  子块 [2:N+1, 2:N+1]）——消费侧直接拷块；核值与旧块的内部逐位相同。
- **温度范围（2026-12-12 热边配平）**：``\beta`` 取任意非负数，**含 ``\mathrm{Inf}``
  （零温；``fermionicvacuum`` / ``discretefermionicvacuum`` 的 ``bath.β`` 就是
  ``\mathrm{Inf}``）**，有占据模（``\varepsilon_k<0``）也合法。热边按占据数形式装配：
  ``1+r\bar\kappa\kappa=(1+r)\,[(1-n)+n\,\bar\kappa\kappa]``，``n=f(\beta,\varepsilon_k)``
  ——角块 ``\tilde R=\mathrm{diag}(n)``，热边腿做对角合同 ``\tilde B=SBS``
  （``S=\mathrm{diag}(\sqrt{1-n})``，经 `_formb_chain_schur_batched` 的 `edge_scale`
  进 Woodbury；接口 RHS 只落在未缩放的腿上 ⟹ ``G`` 不变），配分比取配平形
  ``\nu=\det[\mathrm{diag}(\bar n)+\mathrm{diag}(\sqrt n)\,(B^\dagger B)\,\mathrm{diag}(\sqrt n)]``
  （`_fermion_partition_ratio`；厄米半正定、条目 ``O(1)``；``\beta=\mathrm{Inf}`` 时
  = 占据模上 ``B^\dagger B`` 子块的行列式）。2026-12-12 之前热边是未归一的 Gibbs 权重
  ``e^{-\beta\varepsilon}``：``\beta=\mathrm{Inf}`` 且有占据模时 LAPACK 抛
  ``matrix contains Infs or NaNs``；有限 ``\beta`` 下 normdelta 的相对误差随 ``\beta``
  近似指数增长（半满连续谱 GL-64 实测 ``\beta=20`` 时 1e-13–1e-11、``\beta=30`` 时
  1e-9–1e-7），``\beta\approx35`` 溢出成 NaN。

## BCS 实轴：粒子字典 FormB 链（2026-11-26 换代）

入口：`exact_bcs_Δt(f; β, N, t, Δ, μ, gfsolver) -> (BCSCorrelationFunction{ExactRealCorrelationFunction{Fermion}}, normdelta)`
（μ 只支持 0；统一入口 `Δt(bath; scheme=ExactEqualDistantKernel(s))` 分派取核）。
前身（2026-11-25 的 FormB Nambu 翻倍链，↓ 味 = 空穴模式 ``X = d^{\downarrow\dagger}``，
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

- **构造**（全 Gaussian 闭式，对 Fock 精确提取机器精度）：
  1. cell = 物理变量的相干态重叠
     ``\langle -\bar\gamma'|e^{-i\delta t H_{\mathrm{cell}}}|\gamma\rangle = c_0\exp Q``，
     ``Q = \bar\gamma' u\gamma + \tfrac12\bar\gamma' v\bar\gamma' + \tfrac12\gamma w\gamma``
     （``H_{\mathrm{cell}}`` = 星形耦合 + 配对浴
     ``\sum_k[\varepsilon_k(n_{P_k}+n_{Q_k}) + \Delta(P_k^\dagger Q_k^\dagger + \mathrm{h.c.})]``）。
     闭式取 Bogoliubov 矩阵 ``\mathfrak U = \exp(+i\delta t\,[[h,\Delta],[-\bar\Delta,-h^{\mathsf T}]])``
     的块：``u = \overline{\mathfrak U_{22}^{-1}}``、``v = (\mathfrak U_{22}^{-1}\mathfrak U_{21})^\dagger``、
     ``w = (\mathfrak U_{12}\mathfrak U_{22}^{-1})^\dagger``、``|c_0|^2 = \det(\mathbb 1 + vv^\dagger)^{-1/2}``
     （`_formb_gauss_cell`；数守恒极限 ``u = e^{-i\delta t h}``、``c_0 = 1``）。
  2. 热边 = 配对浴 Gibbs 态 double overlap
     ``\langle -\bar\kappa|e^{-\beta H_B}|\kappa\rangle`` 的二次部分（逐对 4×4
     闭式，谱投影子形式数值稳定；无需辅助模式）。
  3. 浴块沿轮廓 = 块三对角（轮廓位置块：outs 2K + ins 2K）+ 热边角块：逐块部分
     主元 LU + Woodbury 的 ``O(N\cdot K^3)`` Schur 求解（`_formb_chain_schur`）。
  4. ``G = \mathrm{antisym}(E + C\,B^{-1}C^{\mathsf T})``，核 = ``-\mathrm{antisym}(G^{-1})``
     逐块读出（conj ↔ eta、plain ↔ bar——与费米核同一规则）。
- **normdelta** ``= \nu\cdot\mathrm{Pf}(G)``，
  ``\nu = |c_0|^{2N}\cdot a_{\mathrm{edge}}\cdot|\mathrm{Pf}(B)|/Z_B``
  （离散链浴配分函数 / 精确浴配分函数：``a_{\mathrm{edge}} = \prod_k\langle 00|e^{-\beta H_k}|00\rangle``、
  ``Z_B = \prod_k \mathrm{Tr}\, e^{-\beta H_k}``）；V→0 极限核平凡、``\nu \to 1``。
- **温度范围（2026-12-12 热边配平）**：``\beta`` 取任意非负数，**含 ``\mathrm{Inf}``
  （零温；``bcsvacuum`` / ``discretebcsvacuum`` 的 ``bath.β`` 就是 ``\mathrm{Inf}``）**，
  ``\Delta=0`` 与 ``\Delta\ne0`` 都合法。热边由 `_bcs_pair_edge` 按配平写法给出：
  逐对权重换成相对偶宇称基态的值（奇态权重 ``e^{-\beta E}``，``E=\sqrt{\varepsilon^2+|\Delta|^2}``，
  ``\beta=\mathrm{Inf}`` 给 0），该对的四条热边腿做对角合同 ``S``；同一个 ``\nu`` 改写成
  ``\nu=|c_0|^{2N}\cdot|\mathrm{Pf}(\tilde B)|\cdot\prod_k f_k``（``\tilde B=SBS``，
  ``f_k = N_k^2/(a_k Z_k)``，``N_k=a_k+g^{(k)}_{22}+|g^{(k)}_{41}|``；全程对数相加）。
  ``\Delta=0`` 的对走因子化分支（两个独立费米模）。2026-12-12 之前热边除以真空权重
  ``a=\langle 00|e^{-\beta H_k}|00\rangle``：``\Delta=0`` 的占据对上角块 ``=e^{|\beta\varepsilon|}``
  （``\beta|\varepsilon|\gtrsim709`` 即 Inf）、``Z_B`` 更早溢出，``\beta=\mathrm{Inf}`` 时 NaN。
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
| `fermionic_realtime.jl` | Z ≡ 1 证书（任意 εd/调度）＋ 门序列 ED 锚 ＋ 大 N ＋ 阶数标度 ＋ FormB 认证参照（`_formb_fixture.jl`，GTEMPO 阶梯 ≤2.5e-15 同源）＋ 结构化↔稠密 ＋ **uniform 核世界线消费证书**（Z≡1 + n̄ == Fock ED 门序列链；非对称谱 × orders 1/2 × 真空/占据初态，`_worldline.jl` + `_fermion_ed_chain.jl`） |
| `lowtemp_realtime.jl` | **热边配平（2026-12-12）**：费米 / BCS 严格核在 β = Inf（真空浴、含占据模 / 占据对）与 β = 1e4、1e6 下世界线消费 == Fock ED（Z≡1 + 占据数 + 反常关联）＋ 例程层 `edge_scale` 自检（全 1 缩放 ≡ 未配平路径逐位；配平 == 整块 LU 含零缩放）＋ 配分比配平形对高精度 BigFloat 原式（位宽随 β·max|ε| 调）与零温解析极限 ＋ BCS 热边配对比值 ＋ β 守卫与统一入口对真空浴的分派 |
| `bcs_realtime.jl` | **ED 端到端证书（冻结核字面放置语义）**：Z≡1 + n̄↑ + n̄↓ + 反常关联 == 多模 Fock ED（T8）＋ 闭式 cell/热边 == Fock 精确提取（T0）＋ 块三对角 Schur == 稠密（T0c）＋ **结构化装配 == 独立 Fock 稠密参照**（T0d，`_bcs_physical_ref.jl`：Fock cell + Fock 热边 + 稠密 ``B\backslash C^{\mathsf T}``）＋ Δ=0 退化逐位（T1）＋ ν 锚（T2）＋ Δ-连续/复 Δ 结构 ＋ 守卫 ＋ raw 参照自检（== 16 维 Fock ED）＋ 分派 ＋ Pfaffian 主元交换回归（T7） |

退役轮廓/统计的金标准（fermionic_imagtime 123 项、fermionic_mixedtime 37 项、
bcs_imagtime 17 项、bcs_mixedtime 25 项）随实现入 git
历史——恢复时按 README todolist 的恢复前置立项。

## 开放项

- 非均匀/逐 cell 调度的独立 scheme 类型与调度表 API（入口已备）。
- GL-M 连续谱大规模基准（严格核实轴路线）。
- 退役族恢复（虚轴/混合轴/玻色/BCS 虚混轴，见 README todolist 恢复前置）。
