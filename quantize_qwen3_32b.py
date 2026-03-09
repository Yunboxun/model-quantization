from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import os

# ==========================================
# 1. 配置参数 (Configuration)
# ==========================================
# 请将这里的 model_path 替换为你本地的 Qwen3-32B 模型路径，
# 或者 HuggingFace 上的模型 ID (例如: 'Qwen/Qwen3-32B-Instruct')
model_path = 'Qwen/Qwen3-32B-Instruct' 
quant_path = 'Qwen3-32B-Instruct-awq-4bit'

# ==========================================
# 2. 量化策略选择 (Quantization Level)
# ==========================================
# 基于对不同层的敏感度分析，这里提供三种量化策略供选择：
#
# 【分析】
# - 不可量化(自动跳过): LayerNorm, RMSNorm, Activation(SiLU/GELU)等非Linear层，AWQ会自动跳过，无需手动配置。
# - 强烈不建议量化: embed_tokens (词表映射，占比小但极敏感)
# - 建议保留FP16: lm_head (直接影响最终输出概率，影响生成质量)
# - 敏感(谨慎量化): q_proj, k_proj (影响注意力分布和长文本理解)
# - 安全(强烈建议量化): v_proj, o_proj, mlp(gate/up/down) (参数大户，量化收益极高，损失极小)

QUANT_LEVEL = "balanced"  # 可选: "aggressive", "balanced", "conservative"

if QUANT_LEVEL == "aggressive":
    # 激进模式：极致省显存。只保留 embedding，连 lm_head 和 Q/K 都量化。
    skip_modules = ["embed_tokens"]
elif QUANT_LEVEL == "balanced":
    # 平衡模式（默认推荐）：保留 embedding 和 lm_head，其余全量化。这是目前的行业标准。
    skip_modules = ["embed_tokens", "lm_head"]
elif QUANT_LEVEL == "conservative":
    # 保守模式：最高精度。保留 embedding, lm_head，并且保留敏感的 q_proj 和 k_proj。
    # 仅量化 v_proj, o_proj 和 MLP 层。适合对长文本和推理逻辑要求极高的场景。
    skip_modules = ["embed_tokens", "lm_head", "q_proj", "k_proj"]

print(f"[*] 当前选择量化策略: {QUANT_LEVEL.upper()}")
print(f"[*] 保持 FP16 不量化的层: {skip_modules}")

# 量化核心配置
quant_config = {
    "zero_point": True,
    "q_group_size": 128,
    "w_bit": 4,
    "version": "GEMM", # 若后续需追求极致推理速度，可改为 "marlin"
    "modules_to_not_convert": skip_modules
}

def main():
    print(f"[*] 开始准备量化流程...")
    print(f"[-] 原始模型路径: {model_path}")
    print(f"[-] 输出模型路径: {quant_path}")
    print(f"[-] 量化配置: {quant_config}")

    # ==========================================
    # 2. 加载原始模型和 Tokenizer
    # ==========================================
    print("\n[*] 正在加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    print("\n[*] 正在加载 FP16 原始模型到内存...")
    # 注意: 加载 32B 模型大约需要 64GB 内存。
    # AWQ 会逐层加载到 GPU 进行量化，所以只要你的主内存(RAM)或者显存够大即可。
    model = AutoAWQForCausalLM.from_pretrained(
        model_path, 
        safetensors=True, 
        low_cpu_mem_usage=True, # 降低峰值内存占用
        trust_remote_code=True
    )

    # ==========================================
    # 3. 执行 AWQ 量化
    # ==========================================
    print("\n[*] 开始执行 AWQ 量化... (这对于 32B 模型可能需要 1~3 小时，请耐心等待)")
    # 这里的 quantize 方法内部会执行:
    # 1. 准备校准数据 (WikiText)
    # 2. 逐层观察激活值
    # 3. 网格搜索最优 Scale 并应用
    # 4. 截断、4bit伪量化并打包为 INT32
    model.quantize(tokenizer, quant_config=quant_config)

    # ==========================================
    # 4. 保存量化后的模型
    # ==========================================
    print(f"\n[*] 量化完成！正在保存到 {quant_path} ...")
    # 如果输出文件夹不存在则创建
    os.makedirs(quant_path, exist_ok=True)
    
    model.save_quantized(quant_path)
    tokenizer.save_pretrained(quant_path)

    print(f"\n[+] 恭喜！量化模型已成功保存至: {quant_path}")
    print(f"    包含打包好的 INT32 权重 (safetensors) 和量化配置。")

if __name__ == '__main__':
    main()