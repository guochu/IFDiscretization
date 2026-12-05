# infinitetime —— 无穷温窗（无限链）冻结核：β → ∞ 虚轴 / t → ∞ 实轴的平移不变 Toeplitz 核，
# 逐 lag 增长到衰减或窗口帽。只支持 QuAPI 冻结核（逐 lag 值 = fermionic/bosonic/bcs Δτ/Δt 的
# 同一批求积），入口 infinite_Δτ / infinite_Δt 不带 scheme。
# ← QuAPI/src/infinitetime/（BCS 在 QuAPI 为空文件，这里按有限核 bcs_Δτ/bcs_Δt 的组合规则补齐）。
include("corrstorage.jl")
include("boson.jl")
include("fermion.jl")
include("bcs.jl")        # 用 fermion.jl 的逐 lag 内核
