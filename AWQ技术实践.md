# AWQ 技术实践与工程落地指南

本文面向工程实践，系统梳理 AWQ（Activation-aware Weight Quantization）的核心原理、适配实现与落地流程，并给出“该量化哪些层”的操作建议与常见问题建议。文中给出的源码路径，均已提供可点击引用，便于快速定位到实现。

- 量化/工程实现核心： [awq/quantize/quantizer.py](AutoAWQ/awq/quantize/quantizer.py)、[awq/quantize/scale.py](AutoAWQ/awq/quantize/scale.py)
- 模型适配： [awq/models/auto.py](AutoAWQ/awq/models/auto.py)、[awq/models/qwen3.py](AutoAWQ/awq/models/qwen3.py)
- 高性能算子/推理： [awq/modules/linear/gemm.py](AutoAWQ/awq/modules/linear/gemm.py)、[awq/modules/triton/gemm.py](AutoAWQ/awq/modules/triton/gemm.py)
- 校准数据与工具： [awq/utils/calib_data.py](AutoAWQ/awq/utils/calib_data.py)
- 示例脚本： [examples/quantize.py](AutoAWQ/examples/quantize.py)、[examples/generate.py](AutoAWQ/examples/generate.py)、[examples/benchmark.py](AutoAWQ/examples/benchmark.py)、[quantize_qwen3_32b.py](quantize_qwen3_32b.py)

---

目录
- 1. 遍历/枚举模型各层（PyTorch/HF）
- 2. 哪些层该量化（实践建议与风险提示）
- 3. AutoAWQ 组件总览
  - 3.1 最优缩放比例的搜索（Scale）
  - 3.2 权重量化与打包（Packing）
  - 3.3 推理加速的工程路径
- 4. 端到端“5 阶段 / 10 步骤”流程
- 5. 实践设置建议（超参与注意事项）
- 6. 常见问题与排障
- 7. 关键文件速查（可点击）

---

1. 遍历/枚举模型各层（PyTorch/HF）

在 PyTorch / HuggingFace 模型中，可用 named_modules() 或 named_parameters() 遍历子模块。示例：

```python
import torch
from transformers import AutoModelForCausalLM

# 假设是 HuggingFace 模型
model_name = "/models/Qwen/Qwen3-32B"
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")

# 打印所有模块
for name, module in model.named_modules():
    print(name, type(module))
```

- name 是模块在模型中的路径（如 model.layers.0.mlp.fc1）
- type(module) 是模块类型（如 nn.Linear, nn.LayerNorm, nn.Embedding）

若只关心可量化的权重层，可过滤 nn.Linear / nn.Conv2d / nn.Embedding 等。

---

2. 哪些层该量化（实践建议）

AWQ 的目标是在尽可能不损失质量的前提下，显著压缩并加速推理。不同层对量化的敏感度不同，建议如下表所示：

| 层类型 | 作用 | 量化后的典型影响 | 建议 | 说明 |
|---|---|---|---|---|
| Embedding (embed_tokens) | token id 映射到语义向量 | 语义漂移、罕见词理解变差 | ❌ 不建议 | 参数占比不大，收益小风险高 |
| Q_proj (Attention) | 生成 Query 计算注意力 | 注意力分布变形、长文本不稳 | ⚠️ 谨慎 | 可量化但质量敏感 |
| K_proj (Attention) | 生成 Key | 与 Q 同样敏感 | ⚠️ 谨慎 | 影响上下文对齐 |
| V_proj (Attention) | 生成 Value | 表示略失真 | ✅ 建议 | 相对安全 |
| O_proj (Attention) | 输出映射回隐藏空间 | 轻微表达下降 | ✅ 建议 | 一般安全 |
| MLP gate_proj | 门控/通道选择 | 激活稀疏性略变 | ✅ 强烈建议 | 参数多、收益大 |
| MLP up_proj | 维度扩展（常 4x） | 数值压缩误差 | ✅ 强烈建议 | 参数占比最高 |
| MLP down_proj | 压回隐藏维度 | 轻微表达损失 | ✅ 强烈建议 | 非常安全 |
| LayerNorm/RMSNorm | 稳定分布、控制尺度 | 数值不稳、易爆 | ❌ 不要量化 | 极度敏感 |
| 激活函数（SiLU/GELU） | 非线性 | 不适合量化 | ❌ 不量化 | 非权重参数 |
| Final LayerNorm (model.norm) | 输出前归一化 | 直接影响 logits | ❌ 不量化 | 极敏感 |
| lm_head | 隐藏态到词表 | 直接影响生成 token | ⚠️ 建议保留 FP16 | 可量化但质量下滑明显 |

经验法则：
- “FFN 三件套”（gate/up/down）几乎总是首选量化目标。
- Attention 中 V/O 相对安全，Q/K 谨慎处理，长上下文任务建议保留更高精度。
- Norm/激活/最终 Norm 均不量化；lm_head 视任务容忍度决定，生成质量优先则保留 FP16。

---

3. AutoAWQ 组件总览

AutoAWQ 的工程实现可分为三块：

- 核心量化逻辑：见 [awq/quantize/quantizer.py](AutoAWQ/awq/quantize/quantizer.py)
  - 激活感知（Activation-aware）：用小批校准数据收集激活分布，识别“显著权重”（少量但关键）。
  - 最优缩放搜索：网格搜索缩放比例/裁剪范围，优先保护显著权重通道。
  - 权重打包：将 4-bit 权重按位打包入 int32，便于存储与高效加载。
- 模型适配层：见 [awq/models/auto.py](AutoAWQ/awq/models/auto.py)、[awq/models/qwen3.py](AutoAWQ/awq/models/qwen3.py)
  - 根据 config.json 的 model_type 自动选择对应实现，定义如何获取层结构及需要量化的 Linear。
- 高效推理模块：见 [awq/modules/linear/gemm.py](AutoAWQ/awq/modules/linear/gemm.py)、[awq/modules/triton/gemm.py](AutoAWQ/awq/modules/triton/gemm.py)
  - 将 nn.Linear 替换为 WQLinear，底层定制算子在 GPU 上“实时反量化 + GEMM”，最大化带宽与吞吐优势。

3.1 最优缩放比例的搜索（Scale）

动机：在“保护极少数关键权重”与“保留绝大多数普通权重”的误差博弈中找到平衡。AWQ 使用小批校准数据，对缩放比例 ratio∈[0,1) 进行网格搜索（典型 20 档），评估每档下的输出误差，选择最优 scales。

关键要点：
- duo_scaling 开启时，scales 同时由激活均值 x_mean 与权重均值 w_mean 决定；否则仅由 x_mean 决定。
- ratio=0 相当于不保护（退化为 RTN）；ratio 越大，激活越大的通道被放大越多，得到更强保护。
- 对每个候选 scales：模拟“放大→伪量化→前向→计算与 FP16 基准的误差（MSE）”，记录最优方案。
- 应用等价缩放：在 [awq/quantize/scale.py](AutoAWQ/awq/quantize/scale.py) 中，除对目标 Linear 权重乘以 s 外，还会对计算图前驱（LayerNorm/RMSNorm/上一层输出）执行“除以 s”，以保持数学等价。

3.2 权重量化与打包（Packing）

背景：硬件与框架没有“原生 int4 类型”。若 4-bit 数值仍以 16-bit/32-bit 存储，将浪费 75%/87.5% 空间。打包即用位运算将 8 个 4-bit 拼入 1 个 int32：
- 例：Packed = W0 | (W1<<4) | (W2<<8) | … | (W7<<28)
- 目标：
  - 极致省显存：例如 Qwen3-32B 可从 FP16 的 60+GB 降至 ~20GB，单卡 24GB 可运行。
  - 突破带宽瓶颈：一次从显存搬运 1 个 int32，即含 8 个权重，显著提升“单位搬运量”的有效算力利用率。

3.3 推理加速的工程路径

- 偷梁换柱：加载量化模型时，用 WQLinear 替换 nn.Linear，参见 [awq/modules/linear/gemm.py](AutoAWQ/awq/modules/linear/gemm.py)。
- On-the-fly 反量化 + GEMM：底层算子在寄存器/共享内存中即时解包 4-bit → 按 Scale/Zero 还原为 FP16 → 立刻送入 Tensor Core 乘法；不将恢复后的 FP16 写回显存，最大化带宽收益。
- 流水线过程：读取压缩包 → 瞬间解压 → 相乘 → 丢弃中间 FP16。

---

4. 端到端“5 阶段 / 10 步骤”流程

第一阶段：准备（Preparation）
1) 加载原始模型与分词器（通常 FP16/BF16）
2) 准备校准数据集（如 WikiText 128 条长句），见 [awq/utils/calib_data.py](AutoAWQ/awq/utils/calib_data.py)
- 通俗理解：把“病人”请上手术台，并准备“手术刀”（Tokenizer）；发测试卷以观测“脑电波”。

第二阶段：观察与收集（Observation）
3) 前向传播并在 Linear 处收集输入激活分布（逐层/分模块记录）
- 通俗理解：记录“哪些神经元最活跃”，以识别需要保护的显著通道。

第三阶段：核心算法（Core AWQ）
4) 网格搜索最优缩放比例（典型 20 档 ratio），最小化与 FP16 基准输出的误差
5) 应用等价缩放：对当前层权重乘 s，同时对前驱算子权重除 s，保证数学等价
6) 可选的最优截断（Clip）搜索：对极端离群权重做阈值裁剪，进一步匹配量化网格
- 通俗理解：既给“大明星”加戏（乘 s），也把上个场景灯光调暗（除 s）；过高/过低的“极端个体”适度修剪。

第四阶段：量化与打包（Quantize & Pack）
7) 计算量化步长与零点（quant_scale/zero_point），适配 4-bit（0~15）
8) 真实量化（四舍五入为 INT4）并执行位级打包（8×4-bit → 1×int32）
- 通俗理解：把食材彻底脱水（变整数），再用真空压缩袋把 8 份装进 1 包。

第五阶段：收尾与保存（Finalization）
9) 算子替换：将 nn.Linear 替换为 WQLinear（识别/处理打包后的 INT32 权重）
10) 保存模型：权重、quant_scale、zero_point、quantization_config 等写入 safetensors
- 通俗理解：手术完成，出院归档，附最新体检报告。

---

5. 实践设置建议（超参与注意事项）

- 校准数据
  - 数量/长度：经典做法为 ~128 条长句；覆盖目标任务领域更佳。
  - 质量优先：覆盖多样语料可提升稳健性；避免过度重复或过短文本。
- 量化组与对齐
  - group_size：常用 128；过大易挤压小权重，过小则元数据与调度成本上升。
  - per-group scale/zero：按组存储 scale/zero 可在精度与开销间取平衡。
- Duo scaling 与裁剪
  - duo_scaling：对高波动层/任务通常更稳；也可尝试关闭对比质量/速度。
  - clip 搜索：对“重尾”权重分布有效；若质量敏感场景建议开启。
- 层选择
  - FFN 三层强烈建议量化；Attention 的 V/O 一般可量，Q/K 谨慎（长上下文/对齐敏感任务可保高精度）。
  - Norm/激活/最终 Norm 不量化；lm_head 生成质量优先时保留 FP16。
- 推理与兼容
  - 算子选择：优先使用项目内置高性能实现（见 [awq/modules/linear/gemm.py](AutoAWQ/awq/modules/linear/gemm.py)、[awq/modules/triton/gemm.py](AutoAWQ/awq/modules/triton/gemm.py)）。
  - 硬件支持：不同 GPU/驱动/CUDA 组合下吞吐有差异，建议基准测试对比。
- 示例与脚本
  - 参考 [examples/quantize.py](AutoAWQ/examples/quantize.py) 和项目根目录 [quantize_qwen3_32b.py](quantize_qwen3_32b.py) 配置实际量化流程。
  - 推理与性能验证可用 [examples/generate.py](AutoAWQ/examples/generate.py)、[examples/benchmark.py](AutoAWQ/examples/benchmark.py)。

---

6. 常见问题与排障

- 长上下文退化
  - 现象：长串联推理/检索问答中质量下滑。
  - 建议：保留 Q/K 更高精度；增加校准样本长度；开启 duo_scaling；适度减小 group_size。
- 生成质量下降（困惑度升高）
  - 现象：续写混乱、重复/停滞。
  - 建议：保留 lm_head 为 FP16；加强校准语料的目标域覆盖；适度开启 clip。
- 速度未显著提升
  - 现象：与 FP16 相近。
  - 建议：确认已替换为 WQLinear；检查算子兼容与内核选择；核对打包格式与对齐；确保 batch/kv 缓存策略合理。
- OOM 或显存未明显下降
  - 现象：显存峰值近似 FP16。
  - 建议：确认 int4 打包已生效；检查 per-group 元数据开销；验证加载路径未回退至 FP16；清理未用缓存。
- 任务/领域迁移
  - 现象：跨域质量不稳。
  - 建议：为新领域重跑校准；混入代表性语料；必要时提高关键层精度比例。

---

7. 关键文件速查（可点击）

- 量化流程核心： [awq/quantize/quantizer.py](AutoAWQ/awq/quantize/quantizer.py)、[awq/quantize/scale.py](AutoAWQ/awq/quantize/scale.py)
- 模型适配： [awq/models/auto.py](AutoAWQ/awq/models/auto.py)、[awq/models/qwen3.py](AutoAWQ/awq/models/qwen3.py)
- 推理算子： [awq/modules/linear/gemm.py](AutoAWQ/awq/modules/linear/gemm.py)、[awq/modules/triton/gemm.py](AutoAWQ/awq/modules/triton/gemm.py)
- 校准工具： [awq/utils/calib_data.py](AutoAWQ/awq/utils/calib_data.py)
- 示例/脚本： [examples/quantize.py](AutoAWQ/examples/quantize.py)、[examples/generate.py](AutoAWQ/examples/generate.py)、[examples/benchmark.py](AutoAWQ/examples/benchmark.py)、[quantize_qwen3_32b.py](quantize_qwen3_32b.py)

---

附录：快速示例

1) 列出模型层并筛选可量化 Linear
```python
from transformers import AutoModelForCausalLM
import torch.nn as nn

model = AutoModelForCausalLM.from_pretrained("/models/Qwen/Qwen3-32B")
linear_layers = []
for name, module in model.named_modules():
    if isinstance(module, nn.Linear):
        linear_layers.append(name)
print("\n".join(linear_layers))
```

2) 量化-生成-基准三件套入口
- 量化： [examples/quantize.py](AutoAWQ/examples/quantize.py)、[quantize_qwen3_32b.py](quantize_qwen3_32b.py)
- 生成： [examples/generate.py](AutoAWQ/examples/generate.py)
- 基准： [examples/benchmark.py](AutoAWQ/examples/benchmark.py)

说明：本文在保留技术细节的同时，重构了结构与表达，便于工程落地与二次开发。涉及的函数/实现细节请参见对应源码文件路径（以上链接已给出）。