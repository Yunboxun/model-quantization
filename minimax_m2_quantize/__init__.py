"""
minimax_m2_quantize
===================
使用 llm-compressor 对 MiniMax-M2-5 进行量化的工具包。

文件说明：
  minimax_m2_moe.py       - MoE 校准模块（确保所有专家被校准）
  quantize_fp8.py         - FP8_DYNAMIC 量化脚本（推荐，速度快精度高）
  quantize_w4a16_gptq.py  - W4A16 GPTQ 量化脚本（最大压缩比）

快速开始：
  # FP8 量化
  python minimax_m2_quantize/quantize_fp8.py

  # W4A16 GPTQ 量化（先探测类名）
  python minimax_m2_quantize/quantize_w4a16_gptq.py --discover-classes
  python minimax_m2_quantize/quantize_w4a16_gptq.py
"""