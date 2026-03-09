"""
MiniMax-M2-5 MoE 校准模块

MiniMax-M2-5 使用混合专家架构。在量化校准时，需要确保所有专家都被激活，
否则部分专家的权重无法被正确校准，导致量化后推理精度下降。

这个模块通过替换原始 MoE 路由逻辑，使校准时所有 token 都通过所有专家。

使用方式：
    在量化脚本中导入此模块，llm-compressor 会自动识别并替换对应的 MoE 层。

    from minimax_m2_quantize import minimax_m2_moe  # noqa: 触发注册

注意：
    - MiniMax-M2-5 的 MoE 实现类名需要运行时确认：
        python -c "from transformers import AutoModelForCausalLM; model = AutoModelForCausalLM.from_pretrained('MiniMaxAI/MiniMax-M2-5', trust_remote_code=True); [print(type(m).__name__) for n, m in model.named_modules() if 'moe' in type(m).__name__.lower() or 'expert' in type(m).__name__.lower()]"
    
    - 如果类名不同，请修改 @MoECalibrationModule.register() 中的名称
    
    - MiniMax-M2-5 可能使用以下类名之一：
        * MiniMaxMoE
        * MinimaxMoEBlock  
        * MiniMaxM2MoE
        * MinimaxM25MoE
        
    当前实现基于类似 Qwen3-MoE 的架构假设，如果架构不同请相应修改。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from llmcompressor.modeling.moe_context import MoECalibrationModule

if TYPE_CHECKING:
    pass


# ============================================================
# 版本 1：基于 Qwen3-MoE 风格的标准 sparse MoE 架构
# 适用类名: MiniMaxMoE, MinimaxMoEBlock, MiniMaxM2MoE 等
# 请根据实际类名修改 register() 中的参数
# ============================================================

@MoECalibrationModule.register("MiniMaxMoE")
class CalibrationMiniMaxMoE(MoECalibrationModule):
    """
    MiniMax-M2-5 MoE 校准模块（标准 sparse MoE 风格）。
    
    在校准时将所有 token 路由到所有专家，确保每个专家都收到足够的校准数据。
    原始路由权重仍然用于计算最终输出（不影响校准数据质量）。
    
    is_permanent=False：校准完成后恢复原始 MoE 模块。
    """

    is_permanent = False

    def __init__(
        self,
        original,
        config,
        calibrate_all_experts: bool = True,
    ):
        super().__init__()
        self.calibrate_all_experts = calibrate_all_experts

        # 从原始模块复制关键属性
        # 注意：根据实际 MiniMax-M2-5 架构调整这些属性名
        self.gate = original.gate
        self.experts = original.experts

        # 从 config 读取 MoE 配置
        # 尝试多种可能的属性名
        self.num_experts = getattr(
            config, "num_experts",
            getattr(config, "num_local_experts",
                    getattr(config, "moe_num_experts", len(original.experts)))
        )
        self.top_k = getattr(
            config, "num_experts_per_tok",
            getattr(config, "top_k_experts",
                    getattr(config, "moe_top_k", 2))
        )
        self.norm_topk_prob = getattr(config, "norm_topk_prob", True)

        # 可选的 shared expert（有些 MoE 架构包含）
        self.shared_experts = getattr(original, "shared_experts", None)

    def forward(self, hidden_states: torch.Tensor):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, hidden_dim)

        # 计算路由权重
        router_logits = self.gate(hidden_states_flat)

        routing_weights = torch.nn.functional.softmax(
            router_logits, dim=1, dtype=torch.float
        )
        routing_weights, selected_experts = torch.topk(
            routing_weights, self.top_k, dim=-1
        )
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states_flat.dtype)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=hidden_states_flat.dtype,
            device=hidden_states_flat.device,
        )

        # one-hot 掩码：[num_experts, top_k, batch*seq]
        expert_mask = torch.nn.functional.one_hot(
            selected_experts, num_classes=self.num_experts
        ).permute(2, 1, 0)

        for expert_idx, expert_layer in enumerate(self.experts):
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))

            if self.calibrate_all_experts:
                # 所有 token 都通过此专家（校准模式）
                expert_out = expert_layer(hidden_states_flat)[top_x]
            else:
                # 只有路由到此专家的 token 通过（正常推理模式）
                if len(top_x) == 0:
                    continue
                expert_out = expert_layer(hidden_states_flat[top_x])

            if len(top_x) > 0:
                current_hidden_states = expert_out * routing_weights[top_x, idx, None]
                final_hidden_states.index_add_(
                    0, top_x, current_hidden_states.to(hidden_states_flat.dtype)
                )

        final_hidden_states = final_hidden_states.reshape(
            batch_size, sequence_length, hidden_dim
        )

        # 如果有 shared expert，将其输出加入
        if self.shared_experts is not None:
            final_hidden_states = final_hidden_states + self.shared_experts(hidden_states)

        return final_hidden_states, router_logits

    def restore(self, original: torch.nn.Module) -> torch.nn.Module:
        """校准完成后恢复原始模块"""
        return original


# ============================================================
# 版本 2：DeepSeek-V3 风格（带共享专家，permanent 替换）
# 适用类名: MiniMaxM25MoE, MinimaxM2MoE 等
# 如果 MiniMax-M2-5 有 shared_experts，使用此版本
# ============================================================

@MoECalibrationModule.register("MiniMaxM25MoE")
class CalibrationMiniMaxM25MoE(MoECalibrationModule):
    """
    MiniMax-M2-5 MoE 校准模块（DeepSeek-V3 风格，带共享专家）。
    
    is_permanent=True：永久替换原始模块（无需恢复）。
    适用于有 shared_experts 的 MoE 架构。
    """

    is_permanent = True

    def __init__(
        self,
        original,
        config,
        calibrate_all_experts: bool = True,
    ):
        super().__init__()
        self.config = config
        self.calibrate_all_experts = calibrate_all_experts

        self.gate = original.gate
        self.experts = original.experts

        # 可选属性
        self.shared_experts = getattr(original, "shared_experts", None)
        self.top_k = getattr(
            config, "num_experts_per_tok",
            getattr(config, "top_k_experts", 2)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape

        # 路由
        topk_indices, topk_weights = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        # MoE 前向
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        expert_mask = torch.nn.functional.one_hot(
            topk_indices, num_classes=len(self.experts)
        )
        expert_mask = expert_mask.permute(2, 0, 1)

        for expert_idx, expert in enumerate(self.experts):
            token_indices, weight_indices = torch.where(expert_mask[expert_idx])
            has_tokens = token_indices.numel() > 0

            if self.calibrate_all_experts:
                # 所有 token 通过所有专家（校准模式）
                expert_output = expert(hidden_states)
                if has_tokens:
                    expert_weights = topk_weights[token_indices, weight_indices]
                    routed_output = expert_output[token_indices] * expert_weights.unsqueeze(-1)
                    final_hidden_states.index_add_(0, token_indices, routed_output)
            else:
                # 正常路由
                if has_tokens:
                    expert_input = hidden_states[token_indices]
                    expert_output = expert(expert_input)
                    expert_weights = topk_weights[token_indices, weight_indices]
                    routed_output = expert_output * expert_weights.unsqueeze(-1)
                    final_hidden_states.index_add_(0, token_indices, routed_output)

        hidden_states = final_hidden_states.type(hidden_states.dtype).view(*orig_shape)

        # 添加 shared experts 输出（如果存在）
        if self.shared_experts is not None:
            hidden_states = hidden_states + self.shared_experts(residuals)

        return hidden_states


def get_moe_class_name(model) -> str:
    """
    辅助函数：发现模型中的 MoE 层类名。
    
    用法：
        from minimax_m2_quantize.minimax_m2_moe import get_moe_class_name
        model = AutoModelForCausalLM.from_pretrained("MiniMaxAI/MiniMax-M2-5", ...)
        print(get_moe_class_name(model))
    """
    moe_keywords = ["moe", "expert", "mixture"]
    found_classes = set()
    
    for name, module in model.named_modules():
        class_name = type(module).__name__.lower()
        if any(kw in class_name for kw in moe_keywords):
            found_classes.add((name, type(module).__name__))
    
    if found_classes:
        print("找到以下可能的 MoE 层：")
        for name, cls in sorted(found_classes):
            print(f"  模块路径: {name}  类名: {cls}")
    else:
        print("未找到 MoE 层（关键词：moe/expert/mixture）")
    
    return found_classes