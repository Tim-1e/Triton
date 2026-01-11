import torch  # 导入 PyTorch 库，用于生成张量和调用矩阵乘法函数
import triton  # 导入 Triton 库，用于编写和运行自定义 GPU 内核
import triton.language as tl  # 导入 Triton 语言模块，用于编写 Triton 内核

# 判断当前是否使用 CUDA
def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"

# 定义 CUDA 平台的自动调优配置，拿triton来干这事
def get_cuda_autotune_config():
    return [
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        # 如果想加更多配置，就在这triton.Config
    ]

# 获取 CUDA 的自动调优配置
def get_autotune_config():
    return get_cuda_autotune_config()

# 设置参考库，CUDA 平台使用 cuBLAS
ref_lib = 'cuBLAS'

# 配置基准测试，我是A10就拿FP16就完了
configs = [
    triton.testing.Benchmark(
        x_names=["M", "N", "K"],  
        x_vals=[128 * i for i in range(2, 33)],  
        line_arg="provider",  
        line_vals=[ref_lib.lower(), "triton"], 
        line_names=[ref_lib, "Triton"],  
        styles=[("green", "-"), ("blue", "-")], 
        ylabel="TFLOPS",  
        plot_name="matmul-performance-fp16", 
        args={}, 
    )
]

# 定义 Triton 的矩阵乘法内核
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    pid = tl.program_id(axis=0)  # 获取程序 ID
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)  # 沿 M 轴的线程块数量
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)  # 沿 N 轴的线程块数量
    num_pid_in_group = GROUP_SIZE_M * num_pid_n  # 每组线程块的数量
    group_id = pid // num_pid_in_group  # 计算当前块所属的组 ID
    first_pid_m = group_id * GROUP_SIZE_M  # 当前组中第一个线程块的 M 轴 ID
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)  # 当前组的实际大小
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)  # 当前线程块在 M 轴的 ID
    pid_n = (pid % num_pid_in_group) // group_size_m  # 当前线程块在 N 轴的 ID

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M  # A 矩阵的行偏移
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N  # B 矩阵的列偏移
    offs_k = tl.arange(0, BLOCK_SIZE_K)  # K 维度的偏移
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)  # A 矩阵块的指针
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)  # B 矩阵块的指针

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)  # 初始化累加器
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):  # 遍历 K 维度的块
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)  # 加载 A 块
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)  # 加载 B 块
        accumulator = tl.dot(a, b, accumulator)  # 计算并累加结果
        a_ptrs += BLOCK_SIZE_K * stride_ak  # 更新 A 块指针
        b_ptrs += BLOCK_SIZE_K * stride_bk  # 更新 B 块指针
    c = accumulator.to(tl.float16)  # 将结果转为 float16

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)  # C 矩阵的行偏移
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)  # C 矩阵的列偏移
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]  # C 矩阵块的指针
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)  # 计算 C 块的有效掩码
    tl.store(c_ptrs, c, mask=c_mask)  # 存储结果到 C 块

# 定义 matmul 函数，用于调用 Triton 内核
def matmul(a, b):
    M, K = a.shape  # 获取 A 矩阵的维度
    K, N = b.shape  # 获取 B 矩阵的维度
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)  # 创建空的 C 矩阵
    stride_am, stride_ak = a.stride()  # 获取 A 矩阵的步长
    stride_bk, stride_bn = b.stride()  # 获取 B 矩阵的步长
    stride_cm, stride_cn = c.stride()  # 获取 C 矩阵的步长

    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),)  # 定义网格大小
    matmul_kernel[grid](a, b, c, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=8)  # 调用内核
    return c

# 基准测试函数，使用装饰器添加自动性能报告功能
@triton.testing.perf_report(configs)
def benchmark(M, N, K, provider):
    a = torch.randn((M, K), device='cuda', dtype=torch.float16)  # 生成随机 A 矩阵
    b = torch.randn((K, N), device='cuda', dtype=torch.float16)  # 生成随机 B 矩阵
    ms, min_ms, max_ms = 0, 0, 0
    
    quantiles = [0.5, 0.2, 0.8]  # 性能衡量的分位数
    if provider == ref_lib.lower():
        # 使用参考库进行基准测试，这个是调torch+cuBLAS
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.matmul(a, b), quantiles=quantiles)
    if provider == 'triton':
        # 使用 Triton 进行基准测试,这个就是调的triton写的矩阵乘方法
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: matmul(a, b), quantiles=quantiles)

    def perf(ms):
        return 2 * M * N * K * 1e-12 / (ms * 1e-3)  # 计算性能（TFLOPS）
    return perf(ms), perf(max_ms), perf(min_ms)

# 运行基准测试并显示结果
benchmark.run(show_plots=True, print_data=True)