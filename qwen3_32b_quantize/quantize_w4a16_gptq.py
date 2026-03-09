"""
Qwen3-32B W4A16 GPTQ 量化脚本
使用 llm-compressor + GPTQModifier 对 Qwen3-32B-Instruct 进行 4-bit 权重量化。

量化方案：W4A16
  - W4: 权重量化为 4-bit INT4，group_size=128
  - A16: 激活保持 BF16 不变
  - 推理时权重反量化后做 BF16 矩阵乘法
  - 相比 BF16 节省约 75% 显存（32B BF16 约需 64GB → 量化后约 18GB）

模型规格：
  - 参数量：32B
  - 架构：标准 dense Transformer（Qwen3，GQA + SwiGLU + RoPE）
  - 不含 MoE，无需特殊校准处理
  - BF16 需要约 64GB，可在 1×A100(80GB) 或 2×A800(40GB) 上完成量化

GPTQ 原理（简述）：
  对每一层 Linear：
    1. 前向校准数据，收集输入激活 X（shape: [n_tokens, in_features]）
    2. 计算 Hessian: H = 2 * X^T @ X
    3. Cholesky 分解求逆 H^{-1}
    4. 按 column block 逐步量化 W，并将量化误差传播到后续列
    量化后 W_q 使 ||W - W_q||_H 最小（Hessian 加权误差最小化）

运行要求：
  - GPU: 1×A100(80GB) 即可完成（sequential_targets 按层处理）
  - 耗时: 约 1-4 小时

使用方法：
  # 标准量化
  python quantize_w4a16_gptq.py

  # 指定模型路径
  python quantize_w4a16_gptq.py --model-id /path/to/Qwen3-32B-Instruct

  # 调整校准样本数（增多可提升精度，但耗时更长）
  python quantize_w4a16_gptq.py --num-samples 1024

  # vLLM 推理（量化后）
  vllm serve ./Qwen3-32B-Instruct-W4A16-G128 --tensor-parallel-size 1
"""

import argparse

# ============================================================
# 用户配置区
# ============================================================

MODEL_ID = "Qwen/Qwen3-32B-Instruct"
SAVE_DIR = "Qwen3-32B-Instruct-W4A16-G128"

DATASET_ID = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft"

NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048

# ============================================================
# 不量化的层
# ============================================================
# lm_head: 输出层，量化会影响最终 token 概率分布
# embed_tokens 会被 GPTQModifier 自动跳过（非 Linear 目标）

IGNORE_LAYERS = [
    "lm_head",
]

# ============================================================
# Sequential targets
# ============================================================
# 每次只将一个 Qwen3DecoderLayer 加载进 GPU 做 GPTQ，
# 大幅降低峰值显存（无需同时持有全部 32B 权重）。
# Qwen3-32B 的 decoder 层类名为 Qwen3DecoderLayer。

SEQUENTIAL_TARGETS = ["Qwen3DecoderLayer"]


def main():
    parser = argparse.ArgumentParser(description="Qwen3-32B W4A16 GPTQ 量化")
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--save-dir", type=str, default=SAVE_DIR)
    parser.add_argument("--num-samples", type=int, default=NUM_CALIBRATION_SAMPLES)
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQUENCE_LENGTH)
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier

    # ── Step 1: 加载模型 ──────────────────────────────────────
    print(f"\n[Step 1] 加载模型: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype="auto",       # 使用模型原始 dtype（BF16）
        device_map="auto",  # 自动分配到可用 GPU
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

    ds = load_dataset(DATASET_ID, split=f"{DATASET_SPLIT}[:{num_samples}]")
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

    # ── Step 3: 配置 GPTQ ────────────────────────────────────
    print("\n[Step 3] 配置 GPTQModifier (W4A16, group_size=128)...")
    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=IGNORE_LAYERS,
    )

    # ── Step 4: 执行量化 ──────────────────────────────────────
    print("\n[Step 4] 执行 GPTQ 量化...")
    print(f"  sequential_targets: {SEQUENTIAL_TARGETS}")
    print("  预计耗时: 1-4 小时（1×A100 80GB）")

    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=max_seq_len,
        num_calibration_samples=num_samples,
        sequential_targets=SEQUENTIAL_TARGETS,
    )

    # ── Step 5: 保存 ──────────────────────────────────────────
    print(f"\n[Step 5] 保存量化模型到: {args.save_dir}")
    model.save_pretrained(args.save_dir, save_compressed=True)
    tokenizer.save_pretrained(args.save_dir)

    print(f"\n✓ 量化完成！输出目录: {args.save_dir}")
    print(f"  vLLM 推理: vllm serve {args.save_dir}")


if __name__ == "__main__":
    main()