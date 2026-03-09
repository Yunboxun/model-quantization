# model-quantization

LLM 模型量化代码集合，支持多种量化方案和模型架构。

## 目录结构

```
.
├── README.md
├── requirements.txt
├── .gitignore
│
├── minimax_m2_quantize/          # MiniMax-M2-5 量化（llm-compressor）
│   ├── __init__.py
│   ├── minimax_m2_moe.py         # MoE 校准模块（确保所有专家被校准）
│   ├── quantize_fp8.py           # FP8_DYNAMIC 量化（推荐）
│   └── quantize_w4a16_gptq.py   # W4A16 GPTQ 量化（最大压缩比）
│
├── quantize_qwen3_32b.py         # Qwen3-32B AWQ W4A16 量化
│
├── AWQ技术实践.md                 # AWQ 技术学习笔记
└── llm-compressor学习笔记.md      # llm-compressor 源码阅读笔记
```

## 外部依赖（不纳入仓库）

| 工具 | 用途 | 安装 |
|------|------|------|
| [AutoAWQ](https://github.com/casper-hansen/AutoAWQ) | AWQ 量化（标准 dense 模型） | `pip install autoawq` |
| [llm-compressor](https://github.com/vllm-project/llm-compressor) | GPTQ/FP8/SmoothQuant（vLLM 官方） | `pip install llmcompressor` |
| [Fast-Quantization-Evaluation](https://github.com/...) | 量化效果评估 | 见子目录 README |

---

## 模型量化清单

### MiniMax-M2-5（456B MoE）

> 工具：llm-compressor | 架构：MoE + Lightning Attention

| 方案 | 脚本 | 显存节省 | 耗时 | 推荐场景 |
|------|------|---------|------|---------|
| FP8_DYNAMIC | `minimax_m2_quantize/quantize_fp8.py` | ~50% | 1-2h | H100/H200 集群 |
| W4A16 GPTQ | `minimax_m2_quantize/quantize_w4a16_gptq.py` | ~75% | 24-72h | 显存极度受限 |

**使用前提：确认模型层类名**
```bash
python minimax_m2_quantize/quantize_w4a16_gptq.py --discover-classes
```

**FP8 量化**
```bash
# 多 GPU（推荐）
python minimax_m2_quantize/quantize_fp8.py

# 单机低显存（磁盘 offload）
python minimax_m2_quantize/quantize_fp8.py --use-offload
```

**W4A16 GPTQ 量化**
```bash
python minimax_m2_quantize/quantize_w4a16_gptq.py
```

**vLLM 推理**
```bash
vllm serve ./MiniMax-M2-5-FP8 --tensor-parallel-size 8
vllm serve ./MiniMax-M2-5-W4A16-G128-GPTQ --tensor-parallel-size 8
```

---

### Qwen3-32B

> 工具：AutoAWQ | 方案：W4A16 AWQ

```bash
python quantize_qwen3_32b.py
```

量化策略可选：`aggressive` / `balanced`（默认）/ `conservative`

---

## 快速安装

```bash
# 克隆仓库
git clone <your-repo-url>
cd model-quantization

# 安装依赖
pip install -r requirements.txt

# （可选）从本地源码安装 llm-compressor
pip install -e ./llm-compressor

# （可选）从本地源码安装 AutoAWQ
pip install -e ./AutoAWQ
```

---

## 量化方案选型指南

```
有 H100/H200 且追求速度？
  └→ FP8_DYNAMIC（llm-compressor）
       精度最好，速度最快，耗时最短

显存极度受限（< 4×80GB for 70B 级模型）？
  └→ W4A16 GPTQ（llm-compressor）
       节省 75% 显存，精度较好，耗时长

标准 dense 模型（< 70B），追求易用？
  └→ AWQ（AutoAWQ）
       工具成熟，速度快，Hub 资源丰富
```

### 量化精度对比

| 方案 | 显存 | 精度损失 | 推理速度 | 兼容性 |
|------|------|---------|---------|--------|
| BF16（基准） | 100% | 无 | 1× | 通用 |
| FP8 | ~50% | 极小（<0.5%） | 1.3-2×（H100） | H100/H200/RTX4090 |
| W4A16 GPTQ | ~25% | 小（1-2%） | 1.2-1.5× | 通用 |
| W4A16 AWQ | ~25% | 小（1-2%） | 1.2-1.5× | 通用 |

---

## 学习资源

- [AWQ 技术实践笔记](AWQ技术实践.md) — AWQ 原理、AutoAWQ 代码分析
- [llm-compressor 学习笔记](llm-compressor学习笔记.md) — GPTQ/FP8/SmoothQuant 原理、源码解析
- [GPTQ 论文](https://arxiv.org/abs/2210.17323)
- [AWQ 论文](https://arxiv.org/abs/2306.00978)
- [SmoothQuant 论文](https://arxiv.org/abs/2211.10438)