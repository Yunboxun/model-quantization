"""
MiniMax-M2-5 W4A16 GPTQ 量化脚本
使用 llm-compressor + GPTQModifier 对 MiniMax-M2-5 进行 4-bit 权重量化。

量化方案：W4A16
  - W4: 权重量化为 4-bit（INT4）, group_size=128
  - A16: 激活保持 BF16 不变
  - 推理时权重反量化后进行 BF16 矩阵乘法
  - 相比 BF16 节省约 75% 显存

GPTQ 原理：
  1. 前向校准数据，按层（sequential_targets）收集每层输入 X
  2. 计算 Hessian: H = 2·XᵀX
  3. Cholesky 分解求 H⁻¹
  4. 逐列（group by group）量化权重并传播量化误差
  详见: GPTQ: Accurate Post-Training Quantization (Frantar et al., 2022)

运行环境要求：
  - GPU 显存: ~8×A100(80GB) 或同等配置（sequential offload 到 CPU）
  - Python: 3.10+
  - 依赖: llm-compressor, transformers, datasets

使用方法：
  # Step 1（可选）: 先探测 MoE 层类名
  python quantize_w4a16_gptq.py --discover-classes

  # Step 2: 正式量化
  python quantize_w4a16_gptq.py

  # 或者多 GPU 分布式量化
  torchrun --nproc_per_node=8 quantize_w4a16_gptq.py
"""

import argparse
import os
import sys

# ============================================================
# 用户配置区（根据实际情况修改）
# ============================================================

# 模型路径（本地路径或 HuggingFace Hub ID）
MODEL_ID = "MiniMaxAI/MiniMax-M2-5"

# 量化输出目录
SAVE_DIR = "MiniMax-M2-5-W4A16-G128-GPTQ"

# 校准数据集
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft"

# 校准样本数（512 通常够用，增大可提升精度但耗时更长）
NUM_CALIBRATION_SAMPLES = 512

# 序列最大长度（MiniMax-M2-5 支持长上下文，但校准时用 2048 即可）
MAX_SEQUENCE_LENGTH = 2048

# 磁盘 offload 目录（权重暂存，防止 OOM）
OFFLOAD_FOLDER = "./offload_folder"

# ============================================================
# 需要根据实际架构确认的类名（见下方说明）
# ============================================================
#
# 1. sequential_targets: GPTQ 按层处理时的目标子模块类名。
#    llm-compressor 每次只把一个 sequential_target 实例加载进 GPU，
#    处理完后卸载，避免整个模型同时占用显存。
#    需要改成 MiniMax-M2-5 实际的 Decoder Layer 类名。
#
#    探测方法：
#      python -c "
#      from transformers import AutoConfig, AutoModelForCausalLM
#      config = AutoConfig.from_pretrained('MiniMaxAI/MiniMax-M2-5', trust_remote_code=True)
#      model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
#      # 打印 Decoder 层类名
#      children = list(model.model.layers.children())
#      print(type(children[0]).__name__)
#      "
#
#    常见候选：
#      MiniMaxM2DecoderLayer, MiniMaxDecoderLayer,
#      MinimaxM25DecoderLayer, MiniMaxTextDecoderLayer
#
# 2. IGNORE_LAYERS: 不进行量化的层。
#    MoE gate 层（仅路由，非计算密集）和 Lightning Attention 线性层
#    对量化敏感，建议保持 BF16。
#    Lightning Attention 使用特殊线性注意力机制，激活值分布特殊，
#    量化后可能导致精度大幅下降。

SEQUENTIAL_TARGETS = [
    # TODO: 替换为实际的类名，以下为常见候选
    "MiniMaxM2DecoderLayer",    # 最可能的候选
    # "MinimaxM25DecoderLayer",
    # "MiniMaxDecoderLayer",
]

IGNORE_LAYERS = [
    "lm_head",                          # 语言模型头，不量化
    "re:.*mlp.gate$",                   # MoE 路由 gate（softmax 层）
    "re:.*mlp.shared_expert_gate$",     # shared expert gate（如果存在）
    # Lightning Attention 相关线性层
    # MiniMax-M2-5 混合架构：部分层用 standard attention，部分用 lightning attention
    # lightning attention 的线性层对量化更敏感，建议 ignore
    "re:.*linear_attn.*",               # Lightning Attention 所有线性层
    # 如果上面 regex 太宽泛，可以用更精确的：
    # "re:.*lightning_attn.*",
    # "re:.*linear_attention.*",
]


def discover_model_classes(model_id: str):
    """
    探测 MiniMax-M2-5 的实际模块类名。
    在正式量化前运行此函数确认 sequential_targets 和 IGNORE_LAYERS 的正确性。
    """
    print("正在加载模型配置（不加载权重）...")
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        # 用 config 初始化（不下载权重），只看结构
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    except Exception as e:
        print(f"从 config 初始化失败，尝试加载 meta 设备: {e}")
        import torch
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )

    print("\n============ Decoder 层类名 ============")
    try:
        layers = model.model.layers
        print(f"Decoder 层类名: {type(layers[0]).__name__}")
        print(f"总层数: {len(layers)}")

        # 打印第一个 decoder 层的子模块
        print(f"\n第一个 decoder 层的子模块:")
        for name, child in layers[0].named_children():
            print(f"  .{name}: {type(child).__name__}")

        # 进一步展开第一级子模块
        print(f"\n第二级子模块（前5个）:")
        for name, child in list(layers[0].named_modules())[1:20]:
            print(f"  .{name}: {type(child).__name__}")

    except AttributeError:
        print("model.model.layers 不存在，尝试其他属性...")
        for attr in ["layers", "decoder", "transformer"]:
            if hasattr(model.model, attr):
                obj = getattr(model.model, attr)
                print(f"model.model.{attr}: {type(obj).__name__}")

    print("\n============ MoE / Expert 相关类名 ============")
    moe_keywords = ["moe", "expert", "mixture", "router", "gate"]
    found = {}
    for name, module in model.named_modules():
        cls = type(module).__name__.lower()
        if any(kw in cls for kw in moe_keywords):
            cls_real = type(module).__name__
            if cls_real not in found:
                found[cls_real] = name
                print(f"  {cls_real}  (示例路径: {name})")

    print("\n============ Attention 相关类名 ============")
    attn_keywords = ["attention", "attn"]
    found_attn = {}
    for name, module in model.named_modules():
        cls = type(module).__name__.lower()
        if any(kw in cls for kw in attn_keywords):
            cls_real = type(module).__name__
            if cls_real not in found_attn:
                found_attn[cls_real] = name
                print(f"  {cls_real}  (示例路径: {name})")

    print("\n============ 建议配置 ============")
    print("# sequential_targets（取 decoder 层类名）:")
    try:
        print(f'SEQUENTIAL_TARGETS = ["{type(model.model.layers[0]).__name__}"]')
    except Exception:
        pass
    print("\n# 如果存在 Lightning Attention，ignore 相关线性层")
    print('IGNORE_LAYERS 中的 regex 模式请根据上方 Attention 类名调整\n')


def main():
    parser = argparse.ArgumentParser(description="MiniMax-M2-5 W4A16 GPTQ 量化")
    parser.add_argument(
        "--discover-classes",
        action="store_true",
        help="仅探测模型类名，不执行量化",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=MODEL_ID,
        help=f"模型路径或 HuggingFace ID (默认: {MODEL_ID})",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=SAVE_DIR,
        help=f"量化结果保存目录 (默认: {SAVE_DIR})",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=NUM_CALIBRATION_SAMPLES,
        help=f"校准样本数 (默认: {NUM_CALIBRATION_SAMPLES})",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=MAX_SEQUENCE_LENGTH,
        help=f"序列最大长度 (默认: {MAX_SEQUENCE_LENGTH})",
    )
    parser.add_argument(
        "--offload-folder",
        type=str,
        default=OFFLOAD_FOLDER,
        help=f"磁盘 offload 目录 (默认: {OFFLOAD_FOLDER})",
    )
    args = parser.parse_args()

    # 仅探测类名
    if args.discover_classes:
        discover_model_classes(args.model_id)
        sys.exit(0)

    # ============================================================
    # 正式量化流程
    # ============================================================

    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier

    # 可选：导入自定义 MoE 校准模块
    # 如果 MiniMax-M2-5 的 MoE 类已注册，llm-compressor 会自动替换
    # 如果 minimax_m2_moe.py 中的类名与实际类名匹配，则此 import 生效
    try:
        import minimax_m2_quantize.minimax_m2_moe  # noqa: F401 触发 @register() 注册
        print("✓ 已导入 MiniMax MoE 校准模块")
    except ImportError:
        print("⚠ 未找到 minimax_m2_moe 模块，将使用默认 MoE 处理")

    # ── Step 1: 加载模型 ──────────────────────────────────────
    print(f"\n[Step 1] 加载模型: {args.model_id}")
    print("使用 compressed_tensors offload 避免 OOM...")

    os.makedirs(args.offload_folder, exist_ok=True)

    # 对于 456B 级别的超大 MoE 模型，使用磁盘 offload
    # auto_offload: 尽量放入 CPU，剩余放到磁盘
    try:
        from compressed_tensors.offload import load_offloaded_model

        with load_offloaded_model():
            model = AutoModelForCausalLM.from_pretrained(
                args.model_id,
                dtype="auto",                   # 使用模型原始 dtype（BF16）
                device_map="auto_offload",       # 自动分配：GPU > CPU > 磁盘
                trust_remote_code=True,
                offload_folder=args.offload_folder,
            )
        print("✓ 使用 compressed_tensors auto_offload 加载完成")

    except ImportError:
        print("compressed_tensors.offload 不可用，使用标准 device_map='auto'")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, trust_remote_code=True
    )

    # ── Step 2: 准备校准数据集 ────────────────────────────────
    print(f"\n[Step 2] 准备校准数据集: {DATASET_ID}")
    num_samples = args.num_samples
    max_seq_len = args.max_seq_len

    ds = load_dataset(
        DATASET_ID,
        split=f"{DATASET_SPLIT}[:{num_samples}]",
    )
    ds = ds.shuffle(seed=42)

    def preprocess(example):
        # ultrachat_200k 格式：messages 字段
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    def tokenize(sample):
        return tokenizer(
            sample["text"],
            padding=False,
            max_length=max_seq_len,
            truncation=True,
            add_special_tokens=False,
        )

    ds = ds.map(preprocess)
    ds = ds.map(tokenize, remove_columns=ds.column_names)
    print(f"✓ 校准数据集准备完成，共 {len(ds)} 条样本")

    # ── Step 3: 配置 GPTQ 量化方案 ───────────────────────────
    print("\n[Step 3] 配置 GPTQModifier...")
    print(f"  scheme       : W4A16")
    print(f"  group_size   : 128")
    print(f"  ignore       : {IGNORE_LAYERS}")
    print(f"  sequential   : {SEQUENTIAL_TARGETS}")

    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        # W4A16 scheme 默认 group_size=128, symmetric=True
        # 如需修改，可显式指定：
        # scheme=QuantizationScheme(
        #     targets="Linear",
        #     weights=QuantizationArgs(num_bits=4, type="int", symmetric=True, group_size=128),
        # ),
        ignore=IGNORE_LAYERS,
    )

    # ── Step 4: 执行量化（one-shot GPTQ）────────────────────
    print("\n[Step 4] 执行 GPTQ 量化...")
    print("注意：对 456B MoE 模型，此过程可能需要 24-72 小时（取决于 GPU 数量）")

    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=max_seq_len,
        num_calibration_samples=num_samples,
        # sequential_targets: 每次只将这些子模块加载进 GPU 做 GPTQ
        # 大幅减少峰值显存占用（每次只有 1 个 decoder 层在 GPU 上）
        # TODO: 确认类名与实际模型一致
        sequential_targets=SEQUENTIAL_TARGETS,
    )

    # ── Step 5: 保存量化模型 ──────────────────────────────────
    print(f"\n[Step 5] 保存量化模型到: {args.save_dir}")
    model.save_pretrained(
        args.save_dir,
        save_compressed=True,   # 使用 compressed-tensors 格式（节省磁盘）
    )
    tokenizer.save_pretrained(args.save_dir)
    print(f"✓ 量化模型已保存至: {args.save_dir}")

    # ── 打印显存信息（供参考）────────────────────────────────
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                mem = torch.cuda.memory_allocated(i) / 1024**3
                print(f"  GPU {i} 显存占用: {mem:.1f} GB")
    except Exception:
        pass

    print("\n✓ 量化完成！")
    print(f"  输出目录: {args.save_dir}")
    print(f"  使用 vLLM 推理: vllm serve {args.save_dir}")


if __name__ == "__main__":
    main()