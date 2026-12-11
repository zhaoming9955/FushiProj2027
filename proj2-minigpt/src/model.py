"""miniGPT 完整解码器：RMSNorm/LayerNorm、Pre-LN Block、权重共享与 AdamW 分组。"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.attention import CausalSelfAttention, KVCache, RopeCache, precompute_rope_cache
from src.config import GPTConfig, build_preset_config, estimate_params


class RMSNorm(nn.Module):
    """均方根层归一化（Root Mean Square Layer Normalization，LLaMA / Qwen 同款）。

    相比 LayerNorm：省去“减均值（去中心化）”与偏置项，只按均方根缩放特征并乘可学习增益 weight，
    计算更简洁、显存访存更少，在大模型深层训练中稳定性与 LayerNorm 相当。
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在 float32 中求平方均值与倒数平方根，防止低精度平方上溢或下溢。
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(x.dtype) * self.weight


def build_norm(config: GPTConfig) -> nn.Module:
    """按架构模式构建归一化层：gpt2 用 LayerNorm，modern 用 RMSNorm。"""
    if config.arch_mode == "modern":
        return RMSNorm(config.n_embd, eps=config.norm_eps)
    return nn.LayerNorm(config.n_embd, eps=config.norm_eps, bias=config.bias)


class MLP(nn.Module):
    """Transformer 逐位置前馈网络：先升维 4 倍提取非线性组合特征，再投影回原维度。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden_dim = 4 * config.n_embd
        self.fc_up = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.act = nn.GELU()
        self.fc_down = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, C) -> (B, T, 4C) -> (B, T, C)
        x = self.fc_up(x)
        x = self.act(x)
        x = self.fc_down(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """Pre-LN 解码器层：先归一化再进子层，最后加回无阻碍的残差主干。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.norm_1 = build_norm(config)
        self.attn = CausalSelfAttention(config)
        self.norm_2 = build_norm(config)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cache: Optional[RopeCache] = None,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, KVCache]:
        # 子层 1：跨位置信息汇聚（Self-Attention）+ 残差连接
        attn_out, new_kv = self.attn(
            self.norm_1(x),
            rope_cache=rope_cache,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
        x = x + attn_out
        # 子层 2：单位置通道特征加工（MLP）+ 残差连接
        x = x + self.mlp(self.norm_2(x))
        return x, new_kv


class MiniGPT(nn.Module):
    """从零搭建的 Decoder-only 语言模型，支持 gpt2 基线与 modern (RoPE + RMSNorm) 切换。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        if config.arch_mode == "gpt2":
            self.wpe: Optional[nn.Embedding] = nn.Embedding(config.block_size, config.n_embd)
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)
        else:
            # modern 模式：移除绝对位置表 wpe，改由 RoPE 在每层 Attention 的 Q/K 上施加相对旋转。
            self.wpe = None
            cos, sin = precompute_rope_cache(
                head_dim=config.head_dim,
                max_seq_len=config.block_size,
                base=config.rope_base,
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.final_norm = build_norm(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # 权重共享（Weight Tying）：输入词表与输出分类头共用同一份 (V, C) 矩阵，
        # 既减少约 12.9M 重复参数，又让语义相近的 token 在输入和输出空间保持一致几何结构。
        self.lm_head.weight = self.wte.weight

        # 按 GPT-2 规范初始化，并对残差出口投影层按 1 / sqrt(2 * n_layer) 缩放。
        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2.0 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("fc_down.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[KVCache]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[KVCache]]:
        """前向传播。

        参数:
            idx:       (B, T) token ID 矩阵（int64）
            targets:   可选 (B, T) 右移 1 位的目标 token ID；传入时自动计算交叉熵损失
            kv_caches: 可选长度为 n_layer 的列表，存每层的历史 (k, v)
            start_pos: 当前输入第 0 列的绝对位置偏移（推理增量解码时为历史长度）

        返回:
            logits:        (B, T, V) 每个位置对全词表的未归一化打分
            loss:          标量平均交叉熵损失（targets 为 None 时返回 None）
            new_kv_caches: 更新后的逐层 KV Cache 列表
        """
        B, T = idx.shape
        if start_pos + T > self.config.block_size:
            raise ValueError(
                f"输入区间 [{start_pos}, {start_pos + T}) 超出模型最大上下文 {self.config.block_size}"
            )

        # 1. 词嵌入查表：(B, T) -> (B, T, C)
        x = self.wte(idx)
        if self.wpe is not None:
            positions = torch.arange(start_pos, start_pos + T, device=idx.device)  # (T,)
            x = x + self.wpe(positions)  # 广播相加：(B, T, C) + (T, C)
        x = self.emb_dropout(x)

        # 2. 逐层穿过 L 个 Pre-LN Transformer Block
        rope_cache = (
            (self.rope_cos, self.rope_sin)
            if self.rope_cos is not None and self.rope_sin is not None
            else None
        )
        new_kv_caches: List[KVCache] = []
        for layer_idx, block in enumerate(self.blocks):
            layer_cache = kv_caches[layer_idx] if kv_caches is not None else None
            x, updated_cache = block(
                x,
                rope_cache=rope_cache,
                kv_cache=layer_cache,
                start_pos=start_pos,
            )
            new_kv_caches.append(updated_cache)

        # 3. 最终归一化 + 投影到词表维：(B, T, C) -> (B, T, V)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # 交叉熵要求输入二维 (B*T, V) 与一维目标 (B*T,)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss, new_kv_caches

    def count_parameters(self) -> Dict[str, int]:
        """精确统计各组件可训练参数量（去重权重共享的 lm_head）。"""
        wte_params = self.wte.weight.numel()
        wpe_params = self.wpe.weight.numel() if self.wpe is not None else 0
        attn_params = sum(
            p.numel() for block in self.blocks for p in block.attn.parameters()
        )
        mlp_params = sum(
            p.numel() for block in self.blocks for p in block.mlp.parameters()
        )
        block_norm_params = sum(
            p.numel()
            for block in self.blocks
            for p in list(block.norm_1.parameters()) + list(block.norm_2.parameters())
        )
        final_norm_params = sum(p.numel() for p in self.final_norm.parameters())
        # model.parameters() 自动对权重共享张量去重，用于交叉核对总数。
        total_unique = sum(p.numel() for p in self.parameters())
        blocks_total = attn_params + mlp_params + block_norm_params
        assert total_unique == wte_params + wpe_params + blocks_total + final_norm_params

        return {
            "wte_tied_with_lm_head": wte_params,
            "wpe": wpe_params,
            "attention": attn_params,
            "mlp": mlp_params,
            "norms": block_norm_params + final_norm_params,
            "non_embedding": blocks_total + final_norm_params,
            "total": total_unique,
        }

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float] = (0.9, 0.95),
    ) -> torch.optim.AdamW:
        """构造分组 AdamW：2D 权重矩阵启用 weight_decay，1D 偏置与归一化缩放参数不衰减。"""
        decay_params: List[nn.Parameter] = []
        nodecay_params: List[nn.Parameter] = []
        seen_ids = set()

        for param in self.parameters():
            if not param.requires_grad or id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)


if __name__ == "__main__":
    torch.manual_seed(42)
    expected_init_loss = math.log(50257)  # 均匀预测时的理论交叉熵 ln(50257) ≈ 10.8249

    for mode in ("gpt2", "modern"):
        cfg = build_preset_config("17m", arch_mode=mode)
        model = MiniGPT(cfg)
        model.eval()

        # 1. 核对精确参数量与 config.py 理论公式逐项一致
        actual = model.count_parameters()
        expected = estimate_params(cfg)
        assert actual["total"] == expected["total"]
        assert actual["non_embedding"] == expected["non_embedding"]

        # 2. 核对前向形状与初始 Loss 合理区间（避免初始化方差过大引起“曲棍球棒”爆炸）
        fake_x = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
        fake_y = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
        with torch.no_grad():
            logits, loss, caches = model(fake_x, fake_y)
        assert logits.shape == (2, 16, cfg.vocab_size)
        assert loss is not None and abs(loss.item() - expected_init_loss) < 0.5
        assert len(caches) == cfg.n_layer and caches[0][0].shape == (2, cfg.n_head, 16, cfg.head_dim)

        # 3. 核对 AdamW 参数分组：全部可训练参数恰好覆盖 100%，无重复无遗漏
        opt = model.configure_optimizers(weight_decay=0.1, learning_rate=3e-4)
        grouped_total = sum(p.numel() for group in opt.param_groups for p in group["params"])
        assert grouped_total == actual["total"]
        assert opt.param_groups[0]["weight_decay"] == 0.1
        assert opt.param_groups[1]["weight_decay"] == 0.0

        print(
            f"[{mode:6}] 参数量 {actual['total']:,} ({actual['total'] / 1e6:.2f}M) | "
            f"Attn {actual['attention']:,} + MLP {actual['mlp']:,} | "
            f"初始 Loss {loss.item():.4f} (理论 ln(V)={expected_init_loss:.4f})"
        )

    print("model.py 全部自测通过！")
