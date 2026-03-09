# LLM-Compressor 学习笔记

## 1. 项目概览

`llm-compressor` 是 vLLM 项目的一部分，是一个用于优化 LLM 模型以便部署到 `vllm` 的库。它支持：

- 权重量化（W4/W8）和激活量化（A8/A16）
- 无缝集成 Hugging Face 模型
- `safetensors` 格式输出，与 `vllm` 兼容
- 通过 `accelerate` 支持大模型

### 支持的量化格式

| 格式 | 说明 |
|------|------|
| W8A8-FP8 (FP8_DYNAMIC) | 权重和激活 8-bit 浮点，per-channel + 动态 per-token |
| W8A8-FP8_BLOCK | 权重 128×128 块量化，激活 per-group |
| W8A8-INT8 | 权重和激活 8-bit 整数 |
| W4A16 / W8A16 | 权重 4/8-bit 整数，激活 16-bit FP |
| NVFP4 | 4-bit 浮点，NVIDIA Blackwell GPU 专用 |
| 2:4 半结构化稀疏 | 每 4 个权重中 2 个为零 |

### 支持的算法

| 算法 | 适用场景 |
|------|---------|
| Simple PTQ (RTN) | 快速，无需校准数据，精度较低 |
| GPTQ | W4A16/W8A16，需要校准数据，高精度 |
| AWQ | W4A16，需要校准数据，高精度 |
| SmoothQuant | W8A8-INT8，激活平滑，需要校准数据 |
| SparseGPT | 2:4 稀疏化，需要校准数据 |
| AutoRound | W4A16/W4A4，高精度 |

---

## 2. 项目架构

```
llm-compressor/src/llmcompressor/
├── entrypoints/          # 入口点（oneshot 等）
│   ├── oneshot.py        # 主要入口函数
│   └── model_free/       # 免模型 PTQ 路径
├── modifiers/            # 各种量化/压缩算法实现
│   ├── quantization/     # 量化核心（PTQ）
│   │   ├── calibration.py    # 校准 hook 和函数
│   │   ├── quantization/
│   │   │   ├── base.py       # QuantizationModifier
│   │   │   └── mixin.py      # QuantizationMixin
│   │   └── gptq/             # GPTQ 算法
│   ├── gptq/             # GPTQ 修改器
│   ├── awq/              # AWQ 修改器
│   ├── smoothquant/ → transform/smoothquant/  # SmoothQuant
│   └── transform/        # 变换类修改器
├── observers/            # 量化参数观察者
│   ├── base.py           # Observer 基类
│   ├── min_max.py        # MinMax 观察者
│   └── mse.py            # MSE 优化观察者
├── pipelines/            # 校准管线
│   ├── basic/            # 简单管线
│   ├── data_free/        # 无数据管线
│   ├── sequential/       # 顺序管线（内存优化）
│   └── independent/      # 独立管线
├── modeling/             # 模型特定定义
│   ├── deepseek_v3.py    # DeepSeek V3 MoE 校准定义
│   ├── qwen3_moe.py      # Qwen3 MoE 校准定义
│   ├── moe_context.py    # MoE 校准上下文
│   └── ...
├── core/                 # 核心会话管理
│   └── session.py        # CompressionSession
└── datasets/             # 数据集加载
```

---

## 3. 整体量化流程

### 3.1 高层架构图

```
用户调用 oneshot(model, recipe, dataset)
    │
    ▼
Oneshot.__init__()
    ├── parse_args() → model_args, dataset_args, recipe_args
    └── pre_process() → 加载模型和 tokenizer
    │
    ▼
Oneshot.__call__()
    ├── get_calibration_dataloader() → 准备校准数据
    └── apply_recipe_modifiers()
         ├── session.initialize()     # 初始化 modifier
         ├── CalibrationPipeline.from_modifiers()  # 选择管线
         └── pipeline(model, dataloader, dataset_args)
              └── 执行校准（触发 modifier hooks）
    │
    ▼
session.finalize()  # 完成量化
    │
    ▼
post_process()  # 保存模型
```

### 3.2 详细生命周期

```
1. session.initialize()
   └── 对每个 modifier 调用 on_initialize()
       └── QuantizationModifier:
           ├── apply_quantization_config(model)  # 附加量化 scheme 到模块
           ├── model.apply(disable_quantization) # 暂时禁用量化
           └── validate_group_size_divisibility()

2. Pipeline 执行（以 Sequential Pipeline 为例）
   ├── 将模型分割为子图（按 sequential_targets）
   └── 对每个子图：
       ├── CALIBRATION_EPOCH_START → modifier.on_start()
       │   ├── 初始化 observers
       │   ├── 注册 calibration hooks（input/output）
       │   └── enable_quantization()
       ├── 前向传播（触发 calibration hooks）
       │   ├── calibrate_input_hook → 更新 input scale/zp
       │   └── calibrate_output_hook → 更新 output scale/zp
       ├── SEQUENTIAL_EPOCH_END → modifier.compress_modules() (GPTQ)
       └── CALIBRATION_EPOCH_END → modifier.on_end()
           ├── remove_hooks()  # 移除 hooks
           └── freeze_module_quantization()  # 移除 observers

3. session.finalize()
   └── 对每个 modifier 调用 on_finalize()
```

---

## 4. 核心模块详解

### 4.1 QuantizationModifier（简单PTQ）

文件：[`quantization/quantization/base.py`](llm-compressor/src/llmcompressor/modifiers/quantization/quantization/base.py:1)

```python
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(
    targets="Linear",         # 目标层类型
    scheme="FP8_DYNAMIC",    # 量化方案
    ignore=["lm_head"],       # 忽略的层
)
```

**生命周期：**
1. `on_initialize`: 附加量化 scheme，初始化状态
2. `on_start`: 附加 calibration hooks，更新权重 scale/zp
3. `on_end`: 移除 hooks，冻结量化状态

**支持的预设 scheme：**
- `FP8_DYNAMIC`：FP8 权重 + 动态 FP8 激活
- `FP8_BLOCK`：FP8 块量化权重 + 动态激活
- `FP8`：FP8 权重（静态激活）
- `W4A16`：INT4 权重 + FP16 激活
- `W8A16`：INT8 权重 + FP16 激活
- `W8A8`：INT8 权重 + 静态 INT8 激活

### 4.2 GPTQModifier

文件：[`gptq/base.py`](llm-compressor/src/llmcompressor/modifiers/gptq/base.py:1)

GPTQ 算法通过最优化每层的量化，最小化输出误差：

**核心公式：**
$$W_Q = \arg\min_{W_Q} \|W_Q X - W X\|_F^2$$

通过 Hessian 矩阵 $H = 2XX^T$ 来引导量化过程：
- 每次量化一列权重，误差通过 $H^{-1}$ 传播到剩余权重

**代码流程：**
```python
recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    block_size=128,           # 每次量化的列数
    dampening_frac=0.01,      # Hessian 阻尼因子
    actorder="static",         # 激活排序
    ignore=["lm_head", "re:.*mlp.gate$"]
)
```

**关键步骤：**
1. 在前向传播时累积 Hessian 矩阵：`H += 2 * inp @ inp.T`
2. 计算 Cholesky 分解的逆 Hessian：`Hinv = cholesky_inverse(H)`
3. 逐块量化权重，并传播误差

### 4.3 AWQModifier

文件：[`awq/base.py`](llm-compressor/src/llmcompressor/modifiers/awq/base.py:1)

AWQ（Activation-Weighted Quantization）通过分析激活模式来保护重要权重通道：

**核心思想：**
$$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$$

通过缩放激活和权重来减少量化误差，不改变模型输出。

**代码流程：**
```python
recipe = AWQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head", "re:.*mlp.gate$"]
)
```

### 4.4 SmoothQuantModifier

文件：[`transform/smoothquant/base.py`](llm-compressor/src/llmcompressor/modifiers/transform/smoothquant/base.py:1)

通过激活平滑将量化难度从激活转移到权重：

$$Y = (X \cdot \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \cdot W)$$

其中 $s$ 是平滑缩放因子。

---

## 5. Observer 系统

文件：[`observers/base.py`](llm-compressor/src/llmcompressor/observers/base.py:1)

Observer 负责计算量化参数（scale 和 zero_point）：

### 5.1 观察者类型

| Observer | 名称 | 描述 |
|---------|------|------|
| `MemorylessMinMaxObserver` | `memoryless_minmax` | 每次独立计算 min/max（用于权重）|
| `StaticMinMaxObserver` | `static_minmax` | 累积所有批次的 min/max |
| `MinMaxObserver` | `minmax` | 移动平均 min/max |
| `MemorylessMSEObserver` | `memoryless_mse` | MSE 最优化（用于权重）|
| `MovingAverageMSEObserver` | `mse` | 移动平均 MSE 最优化 |

### 5.2 工作流程

```python
# 1. 初始化
observer = Observer.load_from_registry("minmax", base_name="input", args=quant_args)
module.register_module("input_observer", observer)

# 2. 在前向传播中调用（通过 hook）
scale, zero_point = observer(activation_tensor)

# 3. 更新模块参数
module.input_scale = scale
module.input_zero_point = zero_point

# 4. 校准完成后移除
delattr(module, "input_observer")
```

### 5.3 MSE 观察者（高精度）

[`mse.py`](llm-compressor/src/llmcompressor/observers/mse.py:1) 通过网格搜索找到最小化均方误差的 min/max 范围：

```
for p in [1.0, 0.99, 0.98, ..., 1-maxshrink]:
    scale, zp = calculate_qparams(p * min_val, p * max_val)
    error = mean((x - fake_quant(x))^norm)
    if error < best_error:
        best_min, best_max = p * min_val, p * max_val
```

---

## 6. 校准 Pipeline

### 6.1 Pipeline 选择逻辑

```python
# 在 CalibrationPipeline.from_modifiers() 中自动推断
# - 仅有 QuantizationModifier 且权重不需要校准数据 → "datafree"
# - 其他所有情况 → "sequential"

# 用户可以通过 pipeline 参数指定
oneshot(model=model, recipe=recipe, pipeline="sequential")
```

### 6.2 Sequential Pipeline（顺序管线）

文件：[`pipelines/sequential/pipeline.py`](llm-compressor/src/llmcompressor/pipelines/sequential/pipeline.py:1)

这是最常用的管线，专为大模型优化内存：

```
1. 模型分割为子图（按 sequential_targets 层边界）
   例如：[layers.0.attention, layers.0.mlp, layers.1.attention, ...]

2. 对每个子图：
   a. 第一遍前向传播 → 触发校准 hooks（收集统计数据）
   b. SEQUENTIAL_EPOCH_END → 压缩当前子图权重（GPTQ/AWQ）
   c. 第二遍前向传播（禁用 hooks）→ 传播量化后的激活

3. 中间激活卸载到 CPU，节省 GPU 内存
```

**优点：**
- 每次只加载一个子图到 GPU
- 适合量化大于 GPU 内存的模型
- 支持 GPTQ/AWQ 等需要多批次数据的算法

---

## 7. MoE 模型量化

### 7.1 MoE 特殊处理

文件：[`modeling/moe_context.py`](llm-compressor/src/llmcompressor/modeling/moe_context.py:1)

MoE 模型的专家路由会导致部分专家在校准时看不到数据，因此需要特殊处理：

**问题：** 正常路由时，每个 token 只被路由到 top-k 个专家，其他专家无法被校准
**解决：** 校准时让所有 token 通过所有专家（但只有路由的专家贡献到输出）

```python
# 在 CalibrationDeepseekV3MoE 中实现
for expert_idx, expert in enumerate(self.experts):
    if self.calibrate_all_experts:
        expert_input = hidden_states  # 所有 token
        expert_output = expert(expert_input)  # 所有专家都计算
        # 只有路由的 token 贡献到最终输出
```

### 7.2 支持的 MoE 模型

目前 `llm-compressor/modeling/` 中有预定义的 MoE 校准模块：

- `deepseek_v3.py`：DeepSeek V3/R1
- `qwen3_moe.py`：Qwen3 MoE
- `qwen3_next_moe.py`：Qwen3 Next MoE（可能包含 MiniMax 类似架构）
- `llama4.py`：Llama 4 MoE
- `glm4_moe.py`：GLM 4.7 MoE

### 7.3 为自定义 MoE 架构添加支持

如果 MiniMax-M2-5 有自定义 MoE 实现，需要：

```python
from llmcompressor.modeling.moe_context import MoECalibrationModule

@MoECalibrationModule.register("MinimaxM2MoE")  # 注册类名
class CalibrationMinimaxM2MoE(MoECalibrationModule):
    is_permanent = True  # 永久替换，无需还原
    
    def __init__(self, original, config, calibrate_all_experts=True):
        super().__init__()
        self.experts = original.experts
        self.gate = original.gate
        self.calibrate_all_experts = calibrate_all_experts
    
    def forward(self, hidden_states):
        # 实现让所有 experts 都处理 all tokens 的逻辑
        ...
```

---

## 8. MiniMax-M2-5 量化方案

### 8.1 MiniMax-M2-5 架构特点

MiniMax-M2-5 是一个 MoE 大语言模型，其关键特点：
- 混合专家架构（MoE）
- 大规模参数量
- 可能使用 Lightning Attention 或类似注意力机制

### 8.2 推荐量化方案

#### 方案一：FP8 量化（推荐首选）

最简单，精度损失最小，推理速度快：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

model_id = "MiniMaxAI/MiniMax-M2-5"
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(model_id)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="FP8_DYNAMIC",
    ignore=["lm_head", "re:.*mlp.gate$"],  # 忽略 MoE gate 层
)

oneshot(
    model=model,
    recipe=recipe,
    dataset="HuggingFaceH4/ultrachat_200k",
    num_calibration_samples=512,
    max_seq_length=2048,
    moe_calibrate_all_experts=True,  # 确保所有专家被校准
)

model.save_pretrained("MiniMax-M2-5-FP8", save_compressed=True)
```

#### 方案二：W4A16 GPTQ 量化（高压缩比）

```python
from llmcompressor.modifiers.gptq import GPTQModifier

recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head", "re:.*mlp.gate$"],
    block_size=128,
    dampening_frac=0.01,
    actorder="static",
)

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=2048,
    num_calibration_samples=512,
    sequential_targets=["MiniMaxM2DecoderLayer"],  # 按层顺序处理
)
```

#### 方案三：SmoothQuant + W8A8 INT8 量化

```python
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier

recipe = [
    SmoothQuantModifier(smoothing_strength=0.5),
    QuantizationModifier(
        targets="Linear",
        scheme="W8A8",
        ignore=["lm_head", "re:.*mlp.gate$"]
    )
]
```

### 8.3 MoE 专家校准关键注意事项

MiniMax-M2-5 作为 MoE 模型，需要特别注意以下几点：

1. **自动 MoE 校准（已支持）：**
   ```python
   oneshot(
       ...,
       moe_calibrate_all_experts=True,  # 默认 True
   )
   ```
   如果 `MiniMax-M2-5` 的 MoE 类名已注册在 `MoECalibrationModule` 中，会自动处理。

2. **检查是否需要自定义 MoE 定义：**
   需要检查 MiniMax-M2-5 的 MoE 实现类名。如果 `moe_context.py` 中找不到注册记录，需要手动创建校准定义。

3. **gate 层忽略：**
   ```python
   ignore=["lm_head", "re:.*mlp.gate$"]
   ```
   MoE 的 gate 层（路由器）对量化敏感，应保持全精度。

### 8.4 内存管理策略

对于大型 MoE 模型，建议使用 sequential pipeline：

```python
oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    sequential_targets=["MiniMaxM2DecoderLayer"],  # 按解码器层名称
    sequential_offload_device="cpu",               # 中间激活卸载到 CPU
    pipeline="sequential",
)
```

### 8.5 分布式量化（多 GPU）

对于超大模型，使用分布式量化：

```bash
# GPTQ 支持 DDP
torchrun --nproc_per_node=4 quantize_minimax.py
```

---

## 9. 完整量化脚本示例

```python
"""
MiniMax-M2-5 FP8 量化脚本
参考：llm-compressor examples/quantizing_moe/deepseek_r1_example.py
"""
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

# ==================== 配置 ====================
MODEL_ID = "MiniMaxAI/MiniMax-M2-5"
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft"
NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048
SAVE_DIR = "MiniMax-M2-5-FP8-Dynamic"

# ==================== 加载模型 ====================
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# ==================== 准备校准数据 ====================
ds = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[:{NUM_CALIBRATION_SAMPLES}]")
ds = ds.shuffle(seed=42)

def preprocess(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
        )
    }

ds = ds.map(preprocess)

def tokenize(sample):
    return tokenizer(
        sample["text"],
        padding=False,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
        add_special_tokens=False,
    )

ds = ds.map(tokenize, remove_columns=ds.column_names)

# ==================== 量化 ====================
# 方案 1: FP8 动态量化（最简单，推荐）
recipe = QuantizationModifier(
    targets="Linear",
    scheme="FP8_DYNAMIC",
    ignore=["lm_head", "re:.*mlp.gate$"],
)

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    moe_calibrate_all_experts=True,   # MoE 模型必须为 True
    # sequential_targets=["MiniMaxM2DecoderLayer"],  # 如果 OOM，指定层名
)

# ==================== 保存 ====================
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
print(f"量化模型已保存到: {SAVE_DIR}")
```

---

## 10. 常见问题和解决方案

### 10.1 MoE 模型量化后 NaN 问题

**原因：** 专家未被正确校准
**解决：** 设置 `moe_calibrate_all_experts=True`，并确保模型有对应的 `MoECalibrationModule` 注册

### 10.2 OOM（内存不足）问题

**解决方案：**
1. 使用 sequential pipeline：`pipeline="sequential"`
2. 指定 `sequential_targets`（按解码器层名）
3. 设置 `sequential_offload_device="cpu"`
4. 使用磁盘卸载

### 10.3 GPTQ Hessian 计算不稳定

**原因：** 校准样本不足或数据质量差
**解决：**
1. 增加 `num_calibration_samples`（默认 512，可尝试 1024+）
2. 增加 `dampening_frac`（默认 0.01，可尝试 0.1）
3. 设置 `shuffle_calibration_samples=True`

### 10.4 自定义 MoE 架构

如果 MiniMax-M2-5 有自定义 MoE 类，需要检查转换器定义并创建对应的校准模块（参考第 7.3 节）。

---

## 11. 核心代码引用索引

| 功能 | 文件 |
|------|------|
| 主入口函数 | [`entrypoints/oneshot.py:248`](llm-compressor/src/llmcompressor/entrypoints/oneshot.py:248) |
| 量化修改器 | [`modifiers/quantization/quantization/base.py:16`](llm-compressor/src/llmcompressor/modifiers/quantization/quantization/base.py:16) |
| 量化 Mixin | [`modifiers/quantization/quantization/mixin.py:45`](llm-compressor/src/llmcompressor/modifiers/quantization/quantization/mixin.py:45) |
| 校准 Hook | [`modifiers/quantization/calibration.py:196`](llm-compressor/src/llmcompressor/modifiers/quantization/calibration.py:196) |
| GPTQ 修改器 | [`modifiers/gptq/base.py:42`](llm-compressor/src/llmcompressor/modifiers/gptq/base.py:42) |
| GPTQ 量化算法 | [`modifiers/gptq/gptq_quantize.py:70`](llm-compressor/src/llmcompressor/modifiers/gptq/gptq_quantize.py:70) |
| AWQ 修改器 | [`modifiers/awq/base.py:54`](llm-compressor/src/llmcompressor/modifiers/awq/base.py:54) |
| SmoothQuant | [`modifiers/transform/smoothquant/base.py:57`](llm-compressor/src/llmcompressor/modifiers/transform/smoothquant/base.py:57) |
| Observer 基类 | [`observers/base.py:20`](llm-compressor/src/llmcompressor/observers/base.py:20) |
| MinMax Observer | [`observers/min_max.py:10`](llm-compressor/src/llmcompressor/observers/min_max.py:10) |
| MSE Observer | [`observers/mse.py:18`](llm-compressor/src/llmcompressor/observers/mse.py:18) |
| Sequential Pipeline | [`pipelines/sequential/pipeline.py:64`](llm-compressor/src/llmcompressor/pipelines/sequential/pipeline.py:64) |
| MoE 校准上下文 | [`modeling/moe_context.py:64`](llm-compressor/src/llmcompressor/modeling/moe_context.py:64) |
| DeepSeek V3 MoE | [`modeling/deepseek_v3.py:10`](llm-compressor/src/llmcompressor/modeling/deepseek_v3.py:10) |