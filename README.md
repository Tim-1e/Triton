# Triton 从浅入深示例集

本仓库提供一组**从入门到进阶**的 Triton GPU 编程示例，帮助你系统学习 Triton kernel 编写与性能优化。

## 环境要求

- **硬件**：NVIDIA GPU（支持 CUDA）
- **操作系统**：Windows / Linux / macOS
- **Python**：>= 3.10
- **依赖管理**：本项目使用 [uv](https://github.com/astral-sh/uv)

## 安装依赖

```bash
# 1. 克隆仓库
git clone <your-repo-url>
cd Triton

# 2. 同步依赖（会自动创建 .venv 并安装 torch + triton）
uv sync

# 3. 验证安装
uv run python -c "import torch, triton; print('torch:', torch.__version__, 'triton:', triton.__version__, 'cuda:', torch.cuda.is_available())"
```

## 学习路径

示例按**难度递增**编号，建议按顺序学习：

| 编号 | 文件 | 学习目标 | 关键特性 |
|------|------|---------|---------|
| 01 | `examples/01_vector_add.py` | Triton 入门 | `program_id`、`grid`、`BLOCK_SIZE`、`mask` |
| 02 | `examples/02_strided_and_noncontiguous.py` | 处理非连续张量 | stride、指针算术、`tl.multiple_of` |
| 03 | `examples/03_fused_bias_relu.py` | 融合算子 | fuse elementwise、broadcast、减少内存读写 |
| 04 | `examples/04_softmax_rowwise.py` | Softmax 实现 | reduction（max/sum）、数值稳定、2D indexing |
| 05 | `examples/05_matmul_autotune.py` | 矩阵乘法 + 自动调优 | 2D tile、`tl.dot`、`triton.autotune`、`num_warps/num_stages` |
| 06 | `examples/06_layernorm_forward.py` | LayerNorm（综合示例） | mean/var reduction、数值稳定、综合 fuse |

## 运行示例

每个示例都是**独立可运行**的脚本：

```bash
# 运行单个示例
uv run python examples/01_vector_add.py
uv run python examples/02_strided_and_noncontiguous.py
# ... 以此类推

# 或者激活虚拟环境后直接运行
uv run --activate
python examples/01_vector_add.py
```

### 输出说明

每个示例会输出：

1. **设备信息**：当前 GPU 型号、torch/triton 版本
2. **Correctness 校验**：对比 Triton kernel 与 PyTorch 参考实现的误差
3. **性能对比**（三方）：
   - `eager`：PyTorch 原生实现（未编译）
   - `compiled`：`torch.compile` 编译后版本（可能不可用，会自动跳过）
   - `triton`：手写 Triton kernel

示例输出：

```
device: cuda:0 (NVIDIA GeForce RTX 4090)
torch: 2.5.1+cu121
triton: 3.5.1
correctness: OK
compiled: SKIP (torch.compile 失败：...)
eager(torch)         :   0.1194 ms
triton(handwritten)  :   0.1351 ms
```

## 常见问题与调试

### 1. 首次运行很慢

**原因**：Triton 会 JIT 编译 kernel，首次编译需要时间。

**解决**：正常现象，后续运行会快很多（编译结果会缓存）。

### 2. `torch.compile` 失败或跳过

**原因**：
- Windows 上 `torch.compile` + `triton-windows` 可能存在兼容性问题
- 某些算子/形状/dtype 组合不支持编译

**解决**：
- 这是**预期行为**，示例会自动跳过 compiled 对比
- 不影响 Triton kernel 的学习与运行

### 3. CUDA out of memory

**原因**：示例里的张量尺寸对你的 GPU 来说太大。

**解决**：
- 编辑示例文件，调小 `M/N/K` 或 `n` 等参数
- 例如：`M, N = 4096, 4096` 改成 `M, N = 1024, 1024`

### 4. 调试与性能分析

```bash
# 打印 autotune 过程（示例 05）
TRITON_PRINT_AUTOTUNING=1 uv run python examples/05_matmul_autotune.py

# 查看 PyTorch Inductor 编译日志
TORCH_LOGS="+dynamo" TORCHDYNAMO_VERBOSE=1 uv run python examples/01_vector_add.py

# 使用 NVIDIA Nsight Compute 分析 kernel
ncu --set full -o profile uv run python examples/05_matmul_autotune.py
```

## 核心概念速查

| 概念 | 说明 | 示例 |
|------|------|------|
| `tl.program_id(axis)` | 当前 program 的 ID（类似 CUDA 的 blockIdx） | 01, 02, 03, 04, 05, 06 |
| `tl.arange(0, BLOCK_SIZE)` | 生成一维索引向量 | 01, 02, 03, 04, 05, 06 |
| `tl.load(ptr, mask, other)` | 从显存加载数据，mask 控制边界 | 01, 02, 03, 04, 05, 06 |
| `tl.store(ptr, val, mask)` | 写回显存 | 01, 02, 03, 04, 05, 06 |
| `stride` | 张量的步长（处理非连续张量） | 02, 05 |
| `tl.dot(a, b)` | 硬件加速的矩阵乘（Tensor Core） | 05 |
| `tl.max/tl.sum` | reduction 操作 | 04, 06 |
| `triton.autotune` | 自动搜索最佳 block 参数 | 05 |
| `num_warps/num_stages` | SM 调度参数（影响性能） | 03, 05 |

## 进阶学习资源

- [Triton 官方文档](https://triton-lang.org/)
- [OpenAI Triton GitHub](https://github.com/openai/triton)
- [Triton Puzzles](https://github.com/srush/Triton-Puzzles) —— 交互式练习题
- [PyTorch Inductor 源码](https://github.com/pytorch/pytorch/tree/main/torch/_inductor) —— 看编译器如何生成 Triton kernel

## 常见 Triton 模式汇总

### 1D grid + mask（最基础）

```python
@triton.jit
def kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    # ... 处理 x ...
    tl.store(y_ptr + offsets, result, mask=mask)
```

### 2D grid（处理矩阵）

```python
@triton.jit
def kernel(x_ptr, ..., M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # ... 2D indexing ...
```

### Reduction（max/sum）

```python
x = tl.load(...)
max_val = tl.max(x, axis=0)  # 在 block 内做 reduction
sum_val = tl.sum(x, axis=0)
```

### Fused kernel（减少内存访问）

```python
# 不推荐：分两个 kernel（多次读写显存）
# y = x + bias  # kernel 1
# z = relu(y)   # kernel 2

# 推荐：一个 kernel 完成（只读一次 x，写一次 z）
x = tl.load(...)
bias = tl.load(...)
z = tl.maximum(x + bias, 0)  # fused
tl.store(..., z)
```

## 贡献与反馈

欢迎提交 Issue 或 PR！如果你发现 bug、有改进建议、或想增加新的示例，请随时联系。

## License

MIT

