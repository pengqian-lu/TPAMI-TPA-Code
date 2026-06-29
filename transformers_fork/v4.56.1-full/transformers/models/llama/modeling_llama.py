# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Callable, Optional, Union

import torch
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...generation import GenerationMixin
from ...integrations import use_kernel_forward_from_hub
from ...masking_utils import create_causal_mask
from ...modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import check_model_inputs
from .configuration_llama import LlamaConfig
from typing import Dict, List, Optional, Tuple


logger = logging.get_logger(__name__)


@use_kernel_forward_from_hub("RMSNorm")
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LlamaRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: LlamaConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_bk(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    # ...
    
    # ==================== 全面体检代码 ====================
    print("--- Verifying RoPE Inputs ---")
    print(f"q shape: {q.shape}, dtype: {q.dtype}")
    print(f"q max: {q.max().item()}, min: {q.min().item()}, mean: {q.mean().item()}")
    print(f"q has_inf: {torch.isinf(q).any().item()}, has_nan: {torch.isnan(q).any().item()}")
    
    print(f"\ncos shape: {cos.shape}, dtype: {cos.dtype}")
    print(f"cos max: {cos.max().item()}, min: {cos.min().item()}, mean: {cos.mean().item()}")
    print(f"cos has_inf: {torch.isinf(cos).any().item()}, has_nan: {torch.isnan(cos).any().item()}")

    print(f"\nsin shape: {sin.shape}, dtype: {sin.dtype}")
    print(f"sin max: {sin.max().item()}, min: {sin.min().item()}, mean: {sin.mean().item()}")
    print(f"sin has_inf: {torch.isinf(sin).any().item()}, has_nan: {torch.isnan(sin).any().item()}")
    print("---------------------------------")
    # ========================================================

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    
    # 在这里，我们可以单独检查每一项
    term1 = q * cos
    term2 = rotate_half(q) * sin
    print(f"Term1 (q*cos) max: {term1.max().item()}")
    print(f"Term2 (rotate*sin) max: {term2.max().item()}")

    q_embed = term1 + term2
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    # @profile
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # ▼▼▼ 归因代码: 接收标志位 ▼▼▼
        run_attribution: bool = False,
        return_attn_weights: bool = False,
        # ▲▲▲ 归因代码
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]: # 修改了返回类型签名
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        # ▼▼▼ 归因代码: 根据标志位，选择性地返回额外信息 ▼▼▼
        if not run_attribution:
            if return_attn_weights:
                return attn_output, attn_weights, None, None
            return attn_output, None, None, None

        return attn_output, attn_weights, value_states, key_states
        # ▲▲▲ 归因代码

import torch.nn.functional as F
from collections import defaultdict

class LlamaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)

        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    # @profile
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        # ▼▼▼ 归因代码: 接收从顶层传来的所有归因工具和参数 ▼▼▼
        run_attribution: bool = False,
        save_intermediate_states: bool = False,
        prob_calculator: Optional[Callable] = None,
        w_chosen: Optional[torch.Tensor] = None,
        query_idx: Optional[list[int]] = None,
        rag_idx: Optional[list[int]] = None,
        prompt_len: Optional[int] = None,
        # [exp091 TF 化] 一次 forward 吃整条 response 的 TF attribution 分支（移植 exp090 qwen3）。
        run_tf_attribution: bool = False,
        attribution_dict: Optional[dict[str, torch.Tensor]] = None,
        prob_calculator_batched: Optional[Callable] = None,
        lm_head_w_chosen: Optional[torch.Tensor] = None,
        source_mask: Optional[torch.Tensor] = None,
        # ▲▲▲ 归因代码
        **kwargs: Unpack[TransformersKwargs],
    # ▼▼▼ 优化点: 修改返回类型签名，现在返回的是Tensor字典 ▼▼▼
    ) -> tuple[torch.Tensor, Optional[dict[str, torch.Tensor]]]:
    # ▲▲▲ 优化点 ▲▲▲
        # [exp091 TF 化] TF 全序列归因分支（一次 forward 拿全 response position）。
        # 数学与 per-token 分支等价，差别只在 tensor 形状（square [T,T] vs single-query [1,T_k]）。
        if run_tf_attribution:
            return self._tf_attribution_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                attribution_dict=attribution_dict,
                prob_calculator_batched=prob_calculator_batched,
                lm_head_w_chosen=lm_head_w_chosen,
                source_mask=source_mask,
                **kwargs,
            )
        # ▼▼▼ 归因代码: 如果不执行归因，则行为和原来完全一样 ▼▼▼
        # [posthoc 高层 API，历史遗留] save_intermediate_states 相关分支保留代码但默认不走；
        # TF 手工整段 forward 已替代。参数签名保留以兼容旧调用点。
        if not run_attribution:
            # hs_in = hidden_states  # [posthoc 遗留] 只在 save_intermediate_states 下使用
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, attn_w, _, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                run_attribution=False,
                # [posthoc 遗留] return_attn_weights=save_intermediate_states,
                return_attn_weights=False,
                **kwargs,
            )
            hidden_states = residual + hidden_states
            # hs_attn_out = hidden_states  # [posthoc 遗留]
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
            # [posthoc 遗留] 保存中间状态返回路径，默认不走
            # if save_intermediate_states:
            #     return hidden_states, {
            #         'hs_in': hs_in[0, -1, :].clone(),
            #         'hs_attn_out': hs_attn_out[0, -1, :].clone(),
            #         'hs_ffn_out': hidden_states[0, -1, :].clone(),
            #         'attn_weights': attn_w[0, :, -1, :].clone(),
            #     }
            return hidden_states, None
        # ▲▲▲ 归因代码

        # ▼▼▼ 归因代码: 执行完整的归因计算流程 ▼▼▼
        # ▼▼▼ 优化点: 初始化为普通字典 ▼▼▼
        layer_attribution = {}
        # ▲▲▲ 优化点 ▲▲▲
        
        # 1. 保存输入 hidden states
        hs_in = hidden_states

        # 2. Self Attention块
        residual = hidden_states
        hidden_states_normed = self.input_layernorm(hidden_states)
        attn_output, attn_weights, value_states, _ = self.self_attn(
            hidden_states=hidden_states_normed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            run_attribution=True, # 明确传递
            **kwargs,
        )
        hs_attn_out = residual + attn_output

        # 3. MLP块 (前馈网络)
        residual = hs_attn_out
        hidden_states_post_attn_normed = self.post_attention_layernorm(hs_attn_out)
        mlp_output = self.mlp(hidden_states_post_attn_normed)
        hs_ffn_out = residual + mlp_output

        # 4. 批量化 prob_calculator（A2 加速：3 次 lm_head → 1 次批量调用）
        #    prob_calculator 是只读观测，推迟到层末尾不改变任何数值
        h_batch = torch.stack([
            hs_in[0, -1, :], hs_attn_out[0, -1, :], hs_ffn_out[0, -1, :]
        ], dim=0)  # [3, hidden_size]
        p_input, p_attn_out, p_ffn_out = prob_calculator(h_batch)

        # 5. 计算Attention和FFN对概率的总贡献
        delta_attn = p_attn_out - p_input
        delta_ffn = p_ffn_out - p_attn_out
        # ▼▼▼ 优化点: ffn_contrib现在是一个float，但为了统一，我们也将其转为Tensor ▼▼▼
        layer_attribution['ffn_contrib'] = torch.tensor(delta_ffn, device=hidden_states.device)
        # ▲▲▲ 优化点 ▲▲▲
        
        # 5. --- 精细化分解Attention贡献 ---
        # 确保所有张量在同一设备上
        compute_device = hidden_states.device
        
        # a) 准备分解所需的组件
        # 注意：在KV Cache模式下，query序列长度为1，所以我们只关心最后一个token的注意力
        alphas = attn_weights[:, :, -1, :].squeeze(2) # Shape: [batch, num_heads, history_len]
        
        # 对于GQA/MQA, value_states的头数可能较少，需要重复以匹配query的头数
        v = repeat_kv(value_states, self.self_attn.num_key_value_groups) # Shape: [batch, num_heads, history_len, head_dim]

        # o_proj的权重矩阵 W_o, 并塑造成每个头对应的部分
        W_o = self.self_attn.o_proj.weight.to(compute_device)
        num_heads = self.self_attn.config.num_attention_heads
        head_dim = self.self_attn.head_dim
        # W_o.T.view(...) 是将输出投影分解到每个头的正确方法
        split_Wo = W_o.T.view(num_heads, head_dim, self.hidden_size).to(compute_device)

        # b) 计算每个头对Logit的直接贡献 (步骤 4.1)
        # 假设 batch_size=1
        alphas_b1 = alphas[0] # [num_heads, history_len]
        v_b1 = v[0] # [num_heads, history_len, head_dim]
        
        # 上下文向量 o_h = sum(alpha * v)
        o_j = torch.einsum("hs,hsd->hd", alphas_b1, v_b1) # Shape: [num_heads, head_dim]
        
        # logit贡献 δL_h = w_chosen^T * W_o_h * o_h
        # w_chosen: [hidden_size], split_Wo: [num_heads, hidden_size, head_dim], o_j: [num_heads, head_dim]
        # split_Wo real shape: [num_heads, head_dim, hidden_size]
        delta_L_j = torch.einsum("hk,hkd,d->h", o_j, split_Wo, w_chosen.to(compute_device))

        # c) 将Logit贡献转化为概率贡献比例 (步骤 4.2)
        head_prop = F.softmax(delta_L_j, dim=-1)
        # head_delta_p现在是一个Tensor
        head_delta_p = torch.tensor(delta_attn, device=compute_device) * head_prop
        
        # d) 将每个头的概率贡献追溯到输入源 (步骤 4.3)
        full_seq_len = alphas_b1.shape[1]
        self_idx = full_seq_len - 1
        past_idx = list(range(prompt_len, self_idx))

        # assert max(query_idx) <= alphas_b1.shape[1], "query_idx is larger than sequence length"
        # assert max(rag_idx) <= alphas_b1.shape[1], "rag_idx is larger than sequence length"
        # assert max(past_idx) <= alphas_b1.shape[1], "past_idx is larger than sequence length"
        
        query_weights = alphas_b1[:, query_idx].sum(dim=1) if query_idx else torch.zeros_like(head_delta_p)
        rag_weights = alphas_b1[:, rag_idx].sum(dim=1) if rag_idx else torch.zeros_like(head_delta_p)
        past_weights = alphas_b1[:, past_idx].sum(dim=1) if past_idx else torch.zeros_like(head_delta_p)
        self_weights = alphas_b1[:, self_idx]

        total_weights = query_weights + rag_weights + past_weights + self_weights + 1e-9
        
        # ▼▼▼ 优化点: 移除所有 .item() 调用，直接存储和返回Tensor ▼▼▼
        query_c = (head_delta_p * query_weights / total_weights).sum()
        rag_c = (head_delta_p * rag_weights / total_weights).sum()
        past_c = (head_delta_p * past_weights / total_weights).sum()
        self_c = (head_delta_p * self_weights / total_weights).sum()

        layer_attribution['query_contrib'] = query_c
        layer_attribution['rag_contrib'] = rag_c
        layer_attribution['past_contrib'] = past_c
        layer_attribution['self_contrib'] = self_c
        
        # 返回最终的隐状态和这一层的归因字典
        return hs_ffn_out, layer_attribution
        # ▲▲▲ 归因代码

    # ========================================================================
    # [exp091 TF 化] TF 全序列归因分支（移植 exp090 qwen3 _tf_attribution_forward）
    # ------------------------------------------------------------------------
    # 一次 forward 喂整条 [1, T_total] 序列，对所有 position 同时算 4 源贡献。
    # 数学与上面 per-token 分支严格一致，只是把"单 query token vs 全 cached key"的
    # 形状换成"square [T,T] attention 矩阵"。Llama2 是 MHA（num_kv_groups=1）。
    #
    # per-head 公式（= exp074 老脚本逐字复刻）：
    #   delta_L[n,h] = sum_d o_{h,d}(n) * Wo_w_{h,d}(n)
    #     Wo_w[n] = lm_head_w_chosen[n] @ o_proj.weight, reshape [T, H, head_dim]
    #   head_prop[n] = softmax_h(delta_L[n,:])
    #   head_delta_p[n,h] = delta_att[n] * head_prop[n,h]
    #   mass_S[n,h] = sum_{k: source(n,k)=S} A_h[n,k]
    #   total_w[n,h] = mass_query + mass_rag + mass_past + mass_self + 1e-9  (★ /total_w)
    #   head_addend_S[n,h] = head_delta_p[n,h] * mass_S[n,h] / total_w[n,h]
    #   source_S[n] = sum_h head_addend_S[n,h]
    # per-head buffer 存的就是 head_addend_S[n,h]（.sum(dim=head) 之前），构造性一致。
    # ========================================================================
    def _tf_attribution_forward(
        self,
        hidden_states,
        attention_mask,
        position_ids,
        past_key_values,
        use_cache,
        cache_position,
        position_embeddings,
        attribution_dict,
        prob_calculator_batched,
        lm_head_w_chosen,
        source_mask,
        **kwargs,
    ):
        h_prev = hidden_states  # [1, T, d]

        residual = h_prev
        hs_norm = self.input_layernorm(h_prev)
        # run_attribution=True 让 self_attn 返回 (attn_output, attn_weights, value_states, key_states)
        attn_output, attn_weights, value_states, _ = self.self_attn(
            hidden_states=hs_norm,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            run_attribution=True,
            **kwargs,
        )
        h_mid = residual + attn_output

        residual = h_mid
        hs_norm2 = self.post_attention_layernorm(h_mid)
        mlp_out = self.mlp(hs_norm2)
        h_out = residual + mlp_out

        # 三个 hidden state 一次性过 lm_head（batched probe）→ [3, T]
        h_stack = torch.stack([h_prev[0], h_mid[0], h_out[0]], dim=0)  # [3, T, d]
        p_stack = prob_calculator_batched(h_stack)  # [3, T]
        p_prev = p_stack[0]
        p_mid = p_stack[1]
        p_ffn = p_stack[2]

        delta_ffn = p_ffn - p_mid  # [T]
        delta_att = p_mid - p_prev  # [T]

        li = self.self_attn.layer_idx
        attribution_dict["ffn_per_layer"][:, li] = delta_ffn
        attribution_dict["ffn_contrib"] = attribution_dict["ffn_contrib"] + delta_ffn

        # ---- 4 源拆解（square TF 分支）----
        # attn_weights: [1, H_Q, T, T]; value_states: [1, kv_heads, T, head_dim]
        H_Q = self.self_attn.config.num_attention_heads
        head_dim = self.self_attn.head_dim
        num_kv_groups = self.self_attn.num_key_value_groups
        T = attn_weights.shape[2]
        compute_device = attn_weights.device

        alphas = attn_weights[0].float()  # [H_Q, T, T]
        v_full = repeat_kv(value_states, num_kv_groups)  # [1, H_Q, T, head_dim]（Llama2 无 GQA，n_rep=1 原样返回）
        v = v_full[0].float()  # [H_Q, T, head_dim]

        # per-head context: o[h, n, :] = sum_k A_h[n,k] V_h[k]
        o_per_pos = torch.einsum("hqk,hkd->hqd", alphas, v)  # [H_Q, T, head_dim]
        o_per_pos_tph = o_per_pos.permute(1, 0, 2).contiguous()  # [T, H_Q, head_dim]

        # Wo_w[n] = lm_head_w_chosen[n] @ W_o, reshape [T, H_Q, head_dim]
        W_o = self.self_attn.o_proj.weight  # [d, H_Q*head_dim]
        Wo_w = (lm_head_w_chosen @ W_o).float()  # [T, H_Q*head_dim]
        Wo_w = Wo_w.view(T, H_Q, head_dim)

        # delta_L[n,h] = sum_d o * Wo_w
        delta_L = (o_per_pos_tph * Wo_w).sum(dim=-1)  # [T, H_Q]
        head_prop = F.softmax(delta_L, dim=-1)  # [T, H_Q]
        head_delta_p = delta_att.float().unsqueeze(-1) * head_prop  # [T, H_Q]

        # pair_source[n,k]：static query/rag/past bucket + k==n -> self(3) + k>n -> future(-1)
        q_idx = torch.arange(T, device=compute_device).unsqueeze(1)  # [T,1]
        k_idx = torch.arange(T, device=compute_device).unsqueeze(0)  # [1,T]
        src_k = source_mask.unsqueeze(0).expand(T, T)  # [T,T]
        pair_source = src_k.clone()
        self_mask = (k_idx == q_idx)
        pair_source = torch.where(self_mask, torch.full_like(pair_source, 3), pair_source)
        future_mask = (k_idx > q_idx)
        pair_source = torch.where(future_mask, torch.full_like(pair_source, -1), pair_source)

        # 每源 per-head mass [T, H_Q]
        mass = {}
        for src_id, name in [(0, "query"), (1, "rag"), (2, "past"), (3, "self")]:
            bucket = (pair_source == src_id).to(alphas.dtype)  # [T, T]
            m = (alphas * bucket.unsqueeze(0)).sum(dim=-1)  # [H_Q, T]
            mass[name] = m.transpose(0, 1)  # [T, H_Q]

        # ★ /total_w 归一（= exp074 老脚本公式）
        total_w = mass["query"] + mass["rag"] + mass["past"] + mass["self"] + 1e-9  # [T, H_Q]

        src_keys = [(0, "query", "query_contrib"), (1, "rag", "rag_contrib"),
                    (2, "past", "past_contrib"), (3, "self", "self_contrib")]
        for src_id, name, key in src_keys:
            head_addend = head_delta_p * mass[name] / total_w  # [T, H_Q]
            attribution_dict[key] = attribution_dict[key] + head_addend.sum(dim=-1)  # [T]
            # per-head buffer: [T_total, L, H_Q, 4][:, li, :, src_id]
            attribution_dict["head_region_per_layer"][:, li, :, src_id] = head_addend.to(
                attribution_dict["head_region_per_layer"].dtype
            )

        return h_out, None


@auto_docstring
class LlamaPreTrainedModel(PreTrainedModel):
    config: LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": LlamaDecoderLayer,
        "attentions": LlamaAttention,
    }


@auto_docstring
class LlamaModel(LlamaPreTrainedModel):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @check_model_inputs
    # @profile
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        # ▼▼▼ 归因代码: 接收归因参数 ▼▼▼
        run_attribution: bool = False,
        save_intermediate_states: bool = False,
        prob_calculator: Optional[Callable] = None,
        w_chosen: Optional[torch.Tensor] = None,
        query_idx: Optional[List[int]] = None,
        rag_idx: Optional[List[int]] = None,
        prompt_len: Optional[int] = None,
        # [exp091 TF 化] TF 全序列归因
        run_tf_attribution: bool = False,
        attribution_dict: Optional[dict] = None,
        prob_calculator_batched: Optional[Callable] = None,
        lm_head_w_chosen: Optional[torch.Tensor] = None,
        source_mask: Optional[torch.Tensor] = None,
        # ▲▲▲ 归因代码
        **kwargs: Unpack[TransformersKwargs],
    # ▼▼▼ 归因代码: 修改返回类型 ▼▼▼
    ) -> Union[BaseModelOutputWithPast, Tuple]:
    # ▲▲▲ 归因代码
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position: torch.Tensor = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # [exp091 TF 化] TF 全序列归因路径：每层走 run_tf_attribution 分支、原地累 attribution_dict。
        # initial_hidden / hs_before_final_norm 由 ForCausalLM 用于 initial_prob / ln_contrib。
        if run_tf_attribution:
            initial_hidden_state_tf = hidden_states
            for decoder_layer in self.layers[: self.config.num_hidden_layers]:
                hidden_states, _ = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    run_tf_attribution=True,
                    attribution_dict=attribution_dict,
                    prob_calculator_batched=prob_calculator_batched,
                    lm_head_w_chosen=lm_head_w_chosen,
                    source_mask=source_mask,
                )
            hs_before_final_norm_tf = hidden_states
            hidden_states = self.norm(hidden_states)
            return (
                hidden_states,
                hs_before_final_norm_tf,
                past_key_values,
                initial_hidden_state_tf,
            )

        # ▼▼▼ 优化点: 修改累加器的初始化方式，使其能够累加Tensor ▼▼▼
        total_attribution = (
            defaultdict(lambda: torch.tensor(0.0, device=hidden_states.device))
            if run_attribution
            else None
        )
        # ▲▲▲ 优化点 ▲▲▲

        all_hidden_states_in = []
        if run_attribution:
            all_hidden_states_in.append(hidden_states)

        # [posthoc 高层 API，历史遗留] 保留代码但默认不走；TF 手工整段 forward 已替代
        # A0: 收集中间状态用于 post-hoc 归因
        # saved_layer_states = [] if save_intermediate_states else None
        # if save_intermediate_states:
        #     initial_hs = hidden_states[0, -1, :].clone()

        for decoder_layer in self.layers:
            layer_output = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                run_attribution=run_attribution,
                # [posthoc 遗留] save_intermediate_states=save_intermediate_states,
                prob_calculator=prob_calculator,
                w_chosen=w_chosen,
                query_idx=query_idx,
                rag_idx=rag_idx,
                prompt_len=prompt_len,
                **kwargs,
            )
            hidden_states, layer_extra = layer_output

            if run_attribution and layer_extra:
                for key, value in layer_extra.items():
                    total_attribution[key] += value.to(self.device)

            # [posthoc 遗留]
            # if save_intermediate_states and layer_extra:
            #     saved_layer_states.append(layer_extra)

        hs_before_final_norm = hidden_states
        hidden_states = self.norm(hidden_states)

        # [posthoc 遗留] A0: 返回正常输出 + 中间状态
        # if save_intermediate_states:
        #     return BaseModelOutputWithPast(
        #         last_hidden_state=hidden_states,
        #         past_key_values=past_key_values,
        #     ), {
        #         'initial_hidden_state': initial_hs,
        #         'hs_before_final_norm': hs_before_final_norm[0, -1, :].clone(),
        #         'final_hidden_state': hidden_states[0, -1, :].clone(),
        #         'layer_states': saved_layer_states,
        #     }

        if not run_attribution:
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=past_key_values,
            )
        else:
            # 如果执行归因，返回一个元组，包含所有需要的信息
            return (
                hidden_states,
                hs_before_final_norm,
                past_key_values,
                total_attribution,
                all_hidden_states_in[0]
            )
        # ▲▲▲ 归因代码

@auto_docstring
class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    # @profile
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        # ▼▼▼ 归因代码: 添加归因分析的入口参数 ▼▼▼
        run_attribution: bool = False,
        save_intermediate_states: bool = False,
        target_token_id: Optional[torch.LongTensor] = None,
        query_idx: Optional[List[int]] = None,
        rag_idx: Optional[List[int]] = None,
        prompt_len: Optional[int] = None,
        # [exp091 TF 化] TF 全序列归因入口
        run_tf_attribution: bool = False,
        response_mask: Optional[torch.Tensor] = None,
        source_mask: Optional[torch.Tensor] = None,
        chosen_token_ids: Optional[torch.Tensor] = None,
        # ▲▲▲ 归因代码
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[CausalLMOutputWithPast, Dict]: # 修改返回类型

        # ====================================================================
        # [exp091 TF 化] TF 全序列归因路径（一次 forward 拿全 position 的 7 源 + per-head）
        # 移植 exp090 qwen3 ForCausalLM TF 分支。与 per-token run_attribution 路径互斥；
        # per-token 路径下方原封不动（不影响 ACL 复现）。
        # ====================================================================
        if run_tf_attribution:
            assert response_mask is not None, "run_tf_attribution requires response_mask"
            assert source_mask is not None, "run_tf_attribution requires source_mask"
            assert chosen_token_ids is not None, "run_tf_attribution requires chosen_token_ids"
            assert input_ids is not None, "run_tf_attribution requires input_ids"

            # 强制 eager（取 attn_weights 必须），结束后还原。
            original_attn_impl = getattr(self.config, "_attn_implementation", None)
            try:
                if hasattr(self.config, "_attn_implementation"):
                    self.config._attn_implementation = "eager"

                compute_device = self.device
                T_total = input_ids.shape[1]
                L = self.config.num_hidden_layers
                H_Q = self.config.num_attention_heads

                lm_head_W = self.lm_head.weight  # [V, d]
                lm_head_w_chosen = lm_head_W[chosen_token_ids.to(compute_device)]  # [T, d]

                # [exp098 显存自适应] 默认整条 T 一次性算（chunk_size=None → 不分块）。
                # 只在该 sample 真撞 OOM 时临时降到 _OOM_CHUNK 走分块重算，处理完该 sample
                # 即恢复（每次调用都从"无限大"重 try，不用全局状态拖慢后续短 sample）。
                # 分块沿 T 维、块内独立 softmax（softmax 沿 V 逐行算、跨 T 位置独立），
                # 故任意 chunk_size 与一次性算逐元素恒等——只影响显存/速度，不影响归因值。
                _OOM_CHUNK = 200

                def prob_calculator_batched(h_stack, chunk_size: int = None):
                    """裸 lm_head + softmax，取已选 token 概率（ACL 金标准 Φ_no_ln，不过 final RMSNorm）。
                    final RMSNorm 的贡献单独由 ln_contrib 一源捕捉，故 probe 必须在原始 residual 空间。
                    h_stack: [N, T, d] -> [N, T]；默认整条 T 一次性算，OOM 时该次调用降块重算。"""
                    h_in = h_stack.to(compute_device)  # [N, T, d]，不过 norm
                    cid = chosen_token_ids.to(compute_device)  # [T]
                    N, T, _ = h_in.shape

                    def _run(cs):  # cs = 块大小，cs >= T 时等价一次性算
                        out = torch.empty(N, T, device=compute_device, dtype=h_in.dtype)
                        for t_start in range(0, T, cs):
                            t_end = min(t_start + cs, T)
                            logits_chunk = h_in[:, t_start:t_end, :] @ lm_head_W.T  # [N, chunk, V]
                            probs_chunk = F.softmax(logits_chunk, dim=-1)
                            cid_chunk = cid[t_start:t_end]
                            idx = cid_chunk.view(1, -1, 1).expand(N, t_end - t_start, 1)
                            out[:, t_start:t_end] = probs_chunk.gather(-1, idx).squeeze(-1)
                        return out

                    cs0 = T if chunk_size is None else chunk_size  # 默认无限大（整条 T）
                    try:
                        return _run(cs0)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        return _run(_OOM_CHUNK)

                zero_T = lambda: torch.zeros(T_total, device=compute_device, dtype=torch.float32)
                attribution_dict = {
                    "initial_prob":  zero_T(),
                    "ln_contrib":    zero_T(),
                    "ffn_contrib":   zero_T(),
                    "query_contrib": zero_T(),
                    "rag_contrib":   zero_T(),
                    "past_contrib":  zero_T(),
                    "self_contrib":  zero_T(),
                    "ffn_per_layer": torch.zeros(T_total, L, device=compute_device, dtype=torch.float32),
                    "head_region_per_layer": torch.zeros(
                        T_total, L, H_Q, 4, device=compute_device, dtype=torch.float32
                    ),
                }

                model_out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    run_tf_attribution=True,
                    attribution_dict=attribution_dict,
                    prob_calculator_batched=prob_calculator_batched,
                    lm_head_w_chosen=lm_head_w_chosen,
                    source_mask=source_mask.to(compute_device),
                )
                final_hidden_states, hs_before_final_norm, past_key_values_out, initial_hidden_states = model_out

                # initial_prob：原始 embedding 过裸 lm_head（不过 norm）→ ≈ 1/V（= exp074）
                attribution_dict["initial_prob"] = prob_calculator_batched(
                    initial_hidden_states
                )[0]  # [T]

                # final_prob_direct：最终 hidden（已过 final RMSNorm）的 logits → 已选 token 概率
                final_logits = self.lm_head(final_hidden_states)  # [1, T, V]
                final_probs = F.softmax(final_logits, dim=-1)
                cid = chosen_token_ids.to(compute_device).view(1, -1, 1)
                final_prob_direct = final_probs.gather(-1, cid).squeeze(-1)[0]  # [T]

                # ln_contrib = P(norm(last_ffn)) − P(raw last_ffn)（= exp074 L447），非零、为论文 7 源之一。
                # phi_hL = Φ_no_ln(h^(L))：最后一层 FFN 输出过裸 lm_head（不过 norm）。
                phi_hL = prob_calculator_batched(hs_before_final_norm)[0]  # [T]
                attribution_dict["ln_contrib"] = final_prob_direct - phi_hL

                # 守恒残差：全 7 源之和 ≈ 最终概率
                option1_rhs = (
                    attribution_dict["initial_prob"]
                    + attribution_dict["ln_contrib"]
                    + attribution_dict["ffn_contrib"]
                    + attribution_dict["query_contrib"]
                    + attribution_dict["rag_contrib"]
                    + attribution_dict["past_contrib"]
                    + attribution_dict["self_contrib"]
                )
                option1_residual_per_pos = (final_prob_direct - option1_rhs).abs()

                return {
                    "final_prob_direct": final_prob_direct,
                    "attribution_dict": attribution_dict,
                    "option1_residual_per_pos": option1_residual_per_pos,
                    "response_mask": response_mask,
                    "past_key_values": past_key_values_out,
                }
            finally:
                if original_attn_impl is not None and hasattr(self.config, "_attn_implementation"):
                    self.config._attn_implementation = original_attn_impl

        # [posthoc 高层 API，历史遗留] 保留代码但默认不走；TF 手工整段 forward 已替代
        # ▼▼▼ A0: save_intermediate_states 模式——正常 forward + 保存中间状态 ▼▼▼
        # if save_intermediate_states:
        #     model_output, saved_states = self.model(
        #         input_ids=input_ids,
        #         attention_mask=attention_mask,
        #         position_ids=position_ids,
        #         past_key_values=past_key_values,
        #         inputs_embeds=inputs_embeds,
        #         use_cache=use_cache,
        #         cache_position=cache_position,
        #         save_intermediate_states=True,
        #         **kwargs,
        #     )
        #     hidden_states = model_output.last_hidden_state
        #     slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        #     logits = self.lm_head(hidden_states[:, slice_indices, :])
        #     return {
        #         'logits': logits,
        #         'past_key_values': model_output.past_key_values,
        #         'saved_states': saved_states,
        #     }
        # ▲▲▲ A0 ▲▲▲

        # ▼▼▼ 归因代码: 归因模式的完整逻辑 ▼▼▼
        if run_attribution:
            # 检查必要参数
            assert target_token_id is not None, "target_token_id must be provided for attribution"
            assert query_idx is not None, "query_idx must be provided for attribution"
            assert rag_idx is not None, "rag_idx must be provided for attribution"
            assert prompt_len is not None, "prompt_len must be provided for attribution"

            compute_device = self.device
            chosen_token_id_int = target_token_id.item() 
            
            # 1. 准备归因计算工具
            unembed_matrix = self.lm_head.weight
            w_chosen = unembed_matrix[chosen_token_id_int]

            def prob_calculator_no_ln(h_state: torch.Tensor) -> float:
                """一个闭包函数，用于计算给定隐状态下目标token的概率（单次调用）"""
                # 只关心序列的最后一个token
                h_last_token = h_state[:, -1, :].to(compute_device)
                logits = self.lm_head(h_last_token)
                probs = F.softmax(logits, dim=-1)
                # 复用已经转换好的int
                return probs[0, chosen_token_id_int].item()

            def prob_calculator_batched(h_states_batch: torch.Tensor) -> list:
                """A2 加速：批量计算多个 hidden states 的目标 token 概率
                h_states_batch: [N, hidden_size] → returns list of N floats
                将每层 3 次独立 lm_head 调用合并为 1 次批量矩阵乘法"""
                logits = self.lm_head(h_states_batch.to(compute_device))  # [N, vocab_size]
                probs = F.softmax(logits, dim=-1)  # [N, vocab_size]
                return probs[:, chosen_token_id_int].tolist()  # list of N floats
            # ▲▲▲ 优化点 ▲▲▲
            
            # 2. 调用LlamaModel
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                # 传递归因参数
                run_attribution=True,
                prob_calculator=prob_calculator_batched,
                w_chosen=w_chosen,
                query_idx=query_idx,
                rag_idx=rag_idx,
                prompt_len=prompt_len,
                **kwargs,
            )
            
            # 3. 解析LlamaModel的返回结果
            (
                final_hidden_states,
                hs_before_final_norm,
                past_key_values_out,
                total_attribution, # 接收到的是Tensor字典
                initial_hidden_state,
            ) = outputs

            # 4. 计算初始概率和最终LN层的贡献
            initial_prob = prob_calculator_no_ln(initial_hidden_state)
            
            # 最终概率
            final_logits = self.lm_head(final_hidden_states[:, -1, :])
            # ▼▼▼ 优化点: 复用已经转换好的int ▼▼▼
            final_prob = F.softmax(final_logits, dim=-1)[0, chosen_token_id_int].item()
            # ▲▲▲ 优化点 ▲▲▲
            
            # LN层贡献
            prob_before_ln = prob_calculator_no_ln(hs_before_final_norm)
            ln_contrib = final_prob - prob_before_ln

            # ▼▼▼ 优化点: 在这里，在所有计算结束后，才统一将Tensor转换为float ▼▼▼
            # 1. 转换累加后的Tensor字典为float字典
            total_attribution_float = {k: v.item() for k, v in total_attribution.items()}
            
            # 2. 添加其他float类型的贡献值
            total_attribution_float['initial_prob'] = initial_prob
            total_attribution_float['ln_contrib'] = ln_contrib

            # 3. 基于float字典计算最终预测概率
            predicted_prob = sum(total_attribution_float.values())
            
            # 4. 准备最终返回的字典
            attribution_result = {
                'final_prob_direct': final_prob,
                'final_prob_predicted': predicted_prob,
                'error': abs(final_prob - predicted_prob),
                'contributions': total_attribution_float, # 使用转换后的字典
                'past_key_values': past_key_values_out,
            }
            # ▲▲▲ 优化点 ▲▲▲

            return attribution_result
        # ▲▲▲ 归因代码

        # --- 如果不执行归因，则运行原始代码 ---
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


    # ▼▼▼ [posthoc 高层 API，历史遗留] 保留代码但默认不走；TF 手工整段 forward 已替代 ▼▼▼
    # A0: Post-hoc 归因——使用 forward(save_intermediate_states=True) 保存的中间状态计算归因
    _POSTHOC_LEGACY_DISABLED = """
    def compute_attribution_posthoc(
        self,
        saved_states: dict,
        past_key_values,
        target_token_id,
        query_idx: list,
        rag_idx: list,
        prompt_len: int,
        decompose_fn=None,
        region_mask=None,
    ) -> dict:
        '''Post-hoc 归因：数学上等价于 run_attribution=True 的 forward。

        使用 forward(save_intermediate_states=True) 保存的中间状态，
        无需重新跑 transformer 层，只做归因计算（ⓐ-ⓚ）。
        关键优化：
          1. 所有层的 lm_head 调用合并为 1 次批量矩阵乘法（99→1）
          2. Wo_w 代数优化：einsum("hk,hkd,d->h") → matmul + per-head dot

        Args:
            decompose_fn: 可选的 Triton 分解函数 (alphas, V, Wo_w, delta_attn, region_mask) -> 4 floats
            region_mask: 当使用 decompose_fn 时，预构建的 [seq_len] int8 region mask
        '''
        compute_device = self.device
        chosen_id = target_token_id if isinstance(target_token_id, int) else target_token_id.item()

        unembed = self.lm_head.weight
        w_chosen = unembed[chosen_id]
        num_layers = len(saved_states['layer_states'])

        # ⓐⓑⓒ 批量化：所有层 × 3 hidden states + initial/final/pre_ln = 99 个
        all_hs_list = []
        for ls in saved_states['layer_states']:
            all_hs_list.extend([ls['hs_in'], ls['hs_attn_out'], ls['hs_ffn_out']])
        all_hs_list.extend([
            saved_states['initial_hidden_state'],
            saved_states['final_hidden_state'],
            saved_states['hs_before_final_norm'],
        ])
        all_hs = torch.stack(all_hs_list, dim=0)  # [num_layers*3+3, hidden_size]
        all_logits = self.lm_head(all_hs.to(compute_device))  # 1 次大 matmul
        all_probs = F.softmax(all_logits, dim=-1)[:, chosen_id].tolist()

        # 拆分概率值
        layer_probs = []
        for i in range(num_layers):
            layer_probs.append((all_probs[i*3], all_probs[i*3+1], all_probs[i*3+2]))
        initial_prob = all_probs[num_layers * 3]
        final_prob = all_probs[num_layers * 3 + 1]
        prob_before_ln = all_probs[num_layers * 3 + 2]

        # 逐层 attention decomposition
        total_attribution = defaultdict(float)
        total_attribution['initial_prob'] = initial_prob
        total_attribution['ln_contrib'] = final_prob - prob_before_ln

        for layer_idx, (p_in, p_attn, p_ffn) in enumerate(layer_probs):
            delta_attn = p_attn - p_in
            delta_ffn = p_ffn - p_attn
            total_attribution['ffn_contrib'] += delta_ffn

            attn_w = saved_states['layer_states'][layer_idx]['attn_weights']  # [num_heads, seq_len]
            decoder_layer = self.model.layers[layer_idx]
            num_heads = decoder_layer.self_attn.config.num_attention_heads
            num_kv_groups = decoder_layer.self_attn.num_key_value_groups
            head_dim = decoder_layer.self_attn.head_dim

            # value_states 从 KV cache 获取
            v_cache = past_key_values[layer_idx][1]  # [1, num_kv_heads, seq_len, head_dim]
            v = repeat_kv(v_cache, num_kv_groups)[0]  # [num_heads, seq_len, head_dim]

            # Wo_w 代数优化：(W_o.T @ w_chosen).view(num_heads, head_dim)
            # 原始: einsum("hk,hkd,d->h") 需 [32,128,4096] 中间张量 (64MB)
            # 优化: 1 次 matvec [4096,4096]×[4096] + 32 个 dot([128]) ≈ 0 中间内存
            W_o = decoder_layer.self_attn.o_proj.weight.to(compute_device)
            Wo_w = (W_o.T @ w_chosen.to(compute_device)).view(num_heads, head_dim)

            if decompose_fn is not None:
                # Triton 路径：2 个 fused kernel 替代 ~10 个 CUDA kernel
                query_c, rag_c, past_c, self_c = decompose_fn(
                    attn_w, v, Wo_w, delta_attn, region_mask
                )
            else:
                # PyTorch 路径（已应用 Wo_w 代数优化）
                o_j = torch.einsum("hs,hsd->hd", attn_w, v)
                delta_L_j = (o_j * Wo_w).sum(dim=1)  # per-head dot product

                head_prop = F.softmax(delta_L_j, dim=-1)
                head_delta_p = torch.tensor(delta_attn, device=compute_device) * head_prop

                full_seq_len = attn_w.shape[1]
                self_idx = full_seq_len - 1
                past_idx = list(range(prompt_len, self_idx))

                query_weights = attn_w[:, query_idx].sum(dim=1) if query_idx else torch.zeros_like(head_delta_p)
                rag_weights = attn_w[:, rag_idx].sum(dim=1) if rag_idx else torch.zeros_like(head_delta_p)
                past_weights = attn_w[:, past_idx].sum(dim=1) if past_idx else torch.zeros_like(head_delta_p)
                self_weights = attn_w[:, self_idx]

                total_weights = query_weights + rag_weights + past_weights + self_weights + 1e-9

                query_c = (head_delta_p * query_weights / total_weights).sum().item()
                rag_c = (head_delta_p * rag_weights / total_weights).sum().item()
                past_c = (head_delta_p * past_weights / total_weights).sum().item()
                self_c = (head_delta_p * self_weights / total_weights).sum().item()

            total_attribution['query_contrib'] += query_c
            total_attribution['rag_contrib'] += rag_c
            total_attribution['past_contrib'] += past_c
            total_attribution['self_contrib'] += self_c

        predicted_prob = sum(total_attribution.values())

        return {
            'final_prob_direct': final_prob,
            'final_prob_predicted': predicted_prob,
            'error': abs(final_prob - predicted_prob),
            'contributions': dict(total_attribution),
            'past_key_values': past_key_values,
        }
    """
    # ▲▲▲ [posthoc 高层 API，历史遗留] ▲▲▲


class LlamaForSequenceClassification(GenericForSequenceClassification, LlamaPreTrainedModel): ...


class LlamaForQuestionAnswering(GenericForQuestionAnswering, LlamaPreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


class LlamaForTokenClassification(GenericForTokenClassification, LlamaPreTrainedModel): ...


__all__ = [
    "LlamaForCausalLM",
    "LlamaModel",
    "LlamaPreTrainedModel",
    "LlamaForSequenceClassification",
    "LlamaForQuestionAnswering",
    "LlamaForTokenClassification",
]