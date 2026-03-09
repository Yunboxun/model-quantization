"""
MiniMax-M2-5 FP8 量化脚本
使用 llm-compressor + QuantizationModifier 对 MiniMax-M2-5 进行 FP8 量化。

量化方案：FP8_DYNAMIC
  - 权重：FP8（E4M3，per-tensor static 量化，校准时确定 scale）
  - 激活：FP8（E4M3，per-token dynamic 量化，推理时在线计算 scale）
  - 推理时直接 FP8 矩阵乘法，不需要反量化到 BF16
  - 相比 BF16 节省约 50% 显存，速度在 H100/H200 上提升 1.3-2x
  - 精度损失极小（FP8 精度损失 < W4A16）

与 W4A16 的对比：
  ┌─────────┬──────────┬────────┬───────────────────┬─────────────────┐
  │ 方案    │ 显存节省 │ 精度   │ 推理速度          │ 量化耗时        │
  ├─────────┼──────────┼────────┼───────────────────┼─────────────────┤
  │ FP8     │ ~50%     │ 最好   │ 最快（H100/H200） │ 最短（无 GPTQ） │
  │ W4A16   │ ~75%     │ 较好   │ 较快              │ 较长（需 GPTQ） │
  └─────────┴──────────┴────────┴───────────────────┴─────────────────┘

推荐场景：
  - 有 H100/H200 集群 → 优先选 FP8（最快且精度最好）
  - 显存极度受限 → 选 W4A16

运行环境要求：
  - GPU: H100/H200/A100（FP8 推理需要 H100/H200）
  - 显存: ~4×A100(80GB) 或同等配置（加载时 BF16 需要约 300GB）
  - Python: 3.10+
  - 依赖: llm-compressor, transformers, datasets

使用方法：
  # 单机多卡
  python quantize_fp8.py

  # 磁盘 offload 模式（低显存环境）
  python quantize_fp8.py --use-offload

  # 使用本地模型路径
  python quantize_fp8.py --model-id /path/to/MiniMax-M2-5

  # vLLM 推理（量化完成后）
  vllm serve ./MiniMax-M2-5-FP8 --tensor-parallel-size 8
"""

import argparse
import os

# ============================================================
# 用户配置区
# ============================================================

# 模型路径（本地路径或 HuggingFace Hub ID）
MODEL_ID = "MiniMaxAI/MiniMax-M2-5"

# 量化输出目录
SAVE_DIR = "MiniMax-M2-5-FP8"

# 校准数据集
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft"

# 校准样本数（FP8 不需要 GPTQ，512 样本足够统计激活分布）
NUM_CALIBRATION_SAMPLES = 512

# 序列最大长度
MAX_SEQUENCE_LENGTH = 2048

# 磁盘 offload 目录
OFFLOAD_FOLDER = "./offload_folder"

# ============================================================
# 不量化的层（保持 BF16）
# ============================================================
#
# 1. lm_head: 语言模型输出头，量化会影响 token 概率分布
#
# 2. MoE gate 层: 路由 gate 只做 softmax + topk，不做矩阵乘法，
#    保持 BF16 代价极小但可避免路由不稳定
#
# 3. Lightning Attention 线性层:
#    MiniMax-M2-5 混合注意力架构，部分层使用 Lightning Attention（线性注意力）
#    Lightning Attention 的线性层输入/输出值域特殊（含 ELU 非线性等），
#    FP8 动态量化可能导致 NaN 或精度大幅下降
#    建议先 ignore，验证正确后再逐步放开

IGNORE_LAYERS = [
    "lm_head",
    "re:.*mlp.gate$",               # MoE router softmax gate
    "re:.*mlp.shared_expert_gate$", # shared expert gate（若存在）
    "re:.*linear_attn.*",           # Lightning Attention 线性层（保守策略）
]


def main():
    parser = argparse.ArgumentParser(description="MiniMax-M2-5 FP8 量化")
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
        "--use-offload",
        action="store_true",
        help="使用磁盘 offload 加载模型（低显存环境）",
    )
    parser.add_argument(
        "--offload-folder",
        type=str,
        default=OFFLOAD_FOLDER,
        help=f"磁盘 offload 目录 (默认: {OFFLOAD_FOLDER})",
    )
    args = parser.parse_args()

    # ── 导入依赖 ──────────────────────────────────────────────
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    # 可选：导入 MoE 校准模块（确保所有专家都被校准）
    # FP8 需要统计激活分布，MoE 校准确保每个专家都有足够的校准样本
    try:
        import minimax_m2_quantize.minimax_m2_moe  # noqa: F401
        print("✓ 已导入 MiniMax MoE 校准模块")
    except ImportError:
        print("⚠ 未找到 minimax_m2_moe 模块，部分专家可能校准不足")

    # ── Step 1: 加载模型 ──────────────────────────────────────
    print(f"\n[Step 1] 加载模型: {args.model_id}")

    os.makedirs(args.offload_folder, exist_ok=True)

    if args.use_offload:
        # 磁盘 offload 模式：适合单机显存不足的情况
        print("使用磁盘 offload 模式加载模型...")
        try:
            from compressed_tensors.offload import load_offloaded_model

            with load_offloaded_model():
                model = AutoModelForCausalLM.from_pretrained(
                    args.model_id,
                    dtype="auto",
                    device_map="auto_offload",
                    trust_remote_code=True,
                    offload_folder=args.offload_folder,
                )
            print("✓ 使用 compressed_tensors auto_offload 加载完成")

        except ImportError:
            print("compressed_tensors.offload 不可用，使用 accelerate offload")
            model = AutoModelForCausalLM.from_pretrained(
                args.model_id,
                dtype="auto",
                device_map="auto",
                offload_folder=args.offload_folder,
                offload_state_dict=True,
                trust_remote_code=True,
            )
    else:
        # 标准多 GPU 模式：device_map="auto" 均匀分布在所有 GPU
        print("使用标准 device_map='auto' 加载模型...")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, trust_remote_code=True
    )
    print("✓ 模型加载完成")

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

    # ── Step 3: 配置 FP8 量化方案 ─────────────────────────────
    print("\n[Step 3] 配置 FP8_DYNAMIC 量化方案...")
    print(f"  scheme   : FP8_DYNAMIC")
    print(f"  targets  : Linear")
    print(f"  ignore   : {IGNORE_LAYERS}")
    print()
    print("  FP8_DYNAMIC 详细配置：")
    print("    weights  : FP8 E4M3, per-tensor, static (校准时统计)")
    print("    activations: FP8 E4M3, per-token, dynamic (推理时在线计算)")

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=IGNORE_LAYERS,
    )

    # ── Step 4: 执行量化（one-shot FP8）──────────────────────
    print("\n[Step 4] 执行 FP8 量化校准...")
    print("FP8 量化速度快，仅需前向传播统计激活分布，约 30-120 分钟（取决于 GPU 数量）")

    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=max_seq_len,
        num_calibration_samples=num_samples,
        # FP8 不需要 sequential_targets，直接整模型前向传播即可
        # 如果显存仍然不足，可以开启：
        # sequential_targets=["MiniMaxM2DecoderLayer"],
    )

    # ── Step 5: 保存量化模型 ──────────────────────────────────
    print(f"\n[Step 5] 保存量化模型到: {args.save_dir}")
    model.save_pretrained(
        args.save_dir,
        save_compressed=True,
    )
    tokenizer.save_pretrained(args.save_dir)
    print(f"✓ 量化模型已保存至: {args.save_dir}")

    print("\n✓ FP8 量化完成！")
    print(f"  输出目录: {args.save_dir}")
    print(f"  使用 vLLM 推理（需要 H100/H200）:")
    print(f"    vllm serve {args.save_dir} --tensor-parallel-size 8")
    print()
    print("注意：FP8 推理需要 SM89+ GPU（H100/H200/RTX4090）")
    print("在 A100 上推理时 vLLM 会自动回退到 BF16 计算（仍节省存储显存）")


if __name__ == "__main__":
    main()