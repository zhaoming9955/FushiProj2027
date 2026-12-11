"""核心手撕模块：旋转位置编码（RoPE）与因果多头自注意力（CausalSelfAttention）。

教学约束（重要）：
本文件的核心前向计算是理解 Transformer 解码器的基石，课堂练习中严禁整段让 AI 代写，
必须结合形状注释逐行手写，并通过末尾自测及 tests/test_attention.py 的因果零泄漏验证。
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.config import GPTConfig

KVCache = Tuple[torch.Tensor, torch.Tensor]
RopeCache = Tuple[torch.Tensor, torch.Tensor]


def precompute_rope_cache(
    head_dim: int,
    max_seq_len: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
) -> RopeCache:
    """预计算 RoPE 所需的 cos 与 sin 旋转表，形状均为 (max_seq_len, head_dim // 2)。

    推导直觉：
    对每个头维度两两配对形成 head_dim // 2 个二维平面，第 i 对维度的角频率为
    theta_i = base ** (-2i / head_dim)，位置 m 的旋转角为 m * theta_i。
    """
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE 要求 head_dim ({head_dim}) 为偶数")

    # 频率递减：低维转得快（感知局部相邻距离），高维转得慢（感知长距离相对关系）。
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half_dim, dtype=torch.float32, device=device) * 2.0 / head_dim)
    )  # (hs // 2,)
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)  # (T_max,)
    angles = torch.outer(positions, inv_freq)  # (T_max, hs // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """对 Q 或 K 施加旋转位置编码（LLaMA / Qwen 同款半切分配对写法）。

    输入 x 形状: (B, nh, T, hs)
    输出形状:    (B, nh, T, hs)
    """
    seq_len = x.size(2)
    half_dim = x.size(-1) // 2
    if start_pos + seq_len > cos.size(0):
        raise ValueError(
            f"位置区间 [{start_pos}, {start_pos + seq_len}) 超出预计算 RoPE 长度 {cos.size(0)}"
        )

    # 在 float32 下做旋转再转回原精度，避免 FP16 下三角函数乘法产生精度损失。
    cos_slice = cos[start_pos : start_pos + seq_len].view(1, 1, seq_len, half_dim)
    sin_slice = sin[start_pos : start_pos + seq_len].view(1, 1, seq_len, half_dim)

    x_fp32 = x.float()
    x1 = x_fp32[..., :half_dim]   # (B, nh, T, hs // 2)
    x2 = x_fp32[..., half_dim:]   # (B, nh, T, hs // 2)

    # 二维平面逆时针旋转：[x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
    rot_x1 = x1 * cos_slice - x2 * sin_slice
    rot_x2 = x1 * sin_slice + x2 * cos_slice
    return torch.cat((rot_x1, rot_x2), dim=-1).to(x.dtype)


class CausalSelfAttention(nn.Module):
    """因果多头自注意力层，显式分离 q/k/v/o 四个线性投影（与 Qwen2.5 / LLaMA 命名对齐）。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.block_size = config.block_size
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # 显式定义四个独立投影矩阵：便于直观理解，且直接对应 Proj 3 LoRA 的 target_modules。
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # 下三角布尔掩码：True 表示允许可见（过去及当前位置），False 表示遮挡（未来位置）。
        # 使用 register_buffer 注册为非参数缓冲：自动随 model.to(device) 迁移，但不参与梯度更新。
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(
        self,
        x: torch.Tensor,
        rope_cache: Optional[RopeCache] = None,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, KVCache]:
        """前向计算。

        参数:
            x:          (B, T, C) 当前输入序列特征
            rope_cache: 可选 (cos, sin)，在 modern 模式下对 Q/K 施加旋转位置编码
            kv_cache:   可选 (past_k, past_v)，推理阶段复用历史 Key/Value 避免重复计算
            start_pos:  当前序列第 0 个 token 在整段上下文中的绝对起始位置

        返回:
            out:          (B, T, C) 注意力汇聚并经输出投影后的特征
            new_kv_cache: (k, v)    更新后的完整历史 Key/Value，各为 (B, nh, T_kv, hs)
        """
        B, T, C = x.shape

        # 1. 线性投影并拆分为多头：(B, T, C) -> (B, T, nh, hs) -> (B, nh, T, hs)
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 2. 若启用 RoPE，对当前步的 Q 和 K 施加旋转位置编码（注意 V 不旋转）
        if rope_cache is not None:
            cos, sin = rope_cache
            q = apply_rotary_emb(q, cos, sin, start_pos=start_pos)
            k = apply_rotary_emb(k, cos, sin, start_pos=start_pos)

        # 3. 若传入历史 KV Cache，则沿序列维拼接，省去对历史 token 重算 K/V
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=2)  # (B, nh, T_past + T, hs)
            v = torch.cat((past_v, v), dim=2)  # (B, nh, T_past + T, hs)
        new_kv_cache = (k, v)

        T_kv = k.size(2)
        if start_pos + T > self.block_size or T_kv > self.block_size:
            raise ValueError(
                f"序列位置超出 block_size ({self.block_size}): "
                f"start_pos={start_pos}, T={T}, T_kv={T_kv}"
            )

        # 4. Scaled Dot-Product Attention：(B, nh, T, hs) @ (B, nh, hs, T_kv) -> (B, nh, T, T_kv)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # 5. 因果遮挡 + float32 Softmax（既保证遮挡位置概率严格为 0，又避免 FP16 下 -inf 溢出）
        mask_slice = self.causal_mask[:, :, start_pos : start_pos + T, :T_kv]
        scores_fp32 = scores.float().masked_fill(~mask_slice, float("-inf"))
        attn_weights = F.softmax(scores_fp32, dim=-1).to(v.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        # 6. 加权求和并合并多头：(B, nh, T, T_kv) @ (B, nh, T_kv, hs) -> (B, nh, T, hs)
        out = torch.matmul(attn_weights, v)
        # transpose 仅改步长不搬运内存（非连续），必须先 .contiguous() 再 .view()
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # 7. 输出线性投影 + 残差 Dropout：(B, T, C) -> (B, T, C)
        out = self.resid_dropout(self.o_proj(out))
        return out, new_kv_cache


if __name__ == "__main__":
    torch.manual_seed(42)
    cfg = GPTConfig(block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    attn = CausalSelfAttention(cfg)
    attn.eval()

    x = torch.randn(2, 10, 32)
    rope = precompute_rope_cache(cfg.head_dim, cfg.block_size)

    with torch.no_grad():
        # 自测 1：基础输出形状与未来信息零泄漏
        y_full, _ = attn(x, rope_cache=rope)
        assert y_full.shape == (2, 10, 32)

        x_perturbed = x.clone()
        x_perturbed[:, 6:, :] += 100.0  # 剧烈改动第 6 位及之后的“未来”输入
        y_perturbed, _ = attn(x_perturbed, rope_cache=rope)
        assert torch.allclose(y_full[:, :6, :], y_perturbed[:, :6, :], atol=1e-6)
        assert not torch.allclose(y_full[:, 6:, :], y_perturbed[:, 6:, :], atol=1e-3)

        # 自测 2：KV Cache 逐步推理与全量前向数值等价
        prefix_out, cache = attn(x[:, :6, :], rope_cache=rope, kv_cache=None, start_pos=0)
        assert torch.allclose(prefix_out, y_full[:, :6, :], atol=1e-6)
        step_outs = [prefix_out]
        for pos in range(6, 10):
            token_out, cache = attn(
                x[:, pos : pos + 1, :], rope_cache=rope, kv_cache=cache, start_pos=pos
            )
            step_outs.append(token_out)
        y_cached = torch.cat(step_outs, dim=1)
        assert torch.allclose(y_full, y_cached, atol=1e-5)

    print("attention.py 自测通过：形状正确、未来信息零泄漏、KV Cache 数值严格等价！")
