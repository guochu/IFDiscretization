# exact/thermal —— 有限正 β 的纯虚时与 L 形严格核。
# 依赖统一由 test/runtests.jl 导入；参考工具只在测试侧构造稠密浴图。
include("_references.jl")

@testset "严格热轮廓核：imag / mixed" begin
    include("normal.jl")
    include("backends.jl")
    include("solver.jl")
    include("spectral.jl")
    include("sparse.jl")
    include("bcs_graph.jl")
    include("bcs_backends.jl")
end
