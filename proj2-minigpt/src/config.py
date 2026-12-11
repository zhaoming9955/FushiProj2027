"""miniGPT 超参配置、不变量校验与理论参数量估算。"""

from dataclasses import asdict, dataclass
from typing import Dict


VALID_ARCH_MODES = ("gpt2", "modern")


@dataclass
class GPTConfig:
    """miniGPT 模型配置。

    默认档位约 17.6M 参数（6 层、4 头、256 维、head_dim=64），
    兼顾 10M-30M 课程目标与单卡 8GB/16GB GPU 训练速度。
    """

    vocab_size: int = 50257       # tiktoken gpt2 词表大小（含 <|endoftext|>=50256）
    block_size: int = 256         # 最大上下文长度 T（每条训练窗口的 token 数）
    n_layer: int = 6              # Transformer Block 层数 L
    n_head: int = 4               # 多头注意力头数 nh
    n_embd: int = 256             # 隐藏向量维度 C（每个头维度 hs = C // nh = 64）
    dropout: float = 0.1          # 注意力与残差分支的随机失活比例
    bias: bool = False            # 线性层与 LayerNorm 是否使用偏置（现代 LLM 通常关闭）
    arch_mode: str = "gpt2"       # "gpt2": 绝对位置编码+LayerNorm；"modern": RoPE+RMSNorm
    rope_base: float = 10000.0    # RoPE 旋转角频率底数 theta
    norm_eps: float = 1e-5        # LayerNorm / RMSNorm 数值稳定项 epsilon

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.block_size <= 0:
            raise ValueError("vocab_size 和 block_size 必须为正整数")
        if self.n_layer <= 0 or self.n_head <= 0 or self.n_embd <= 0:
            raise ValueError("n_layer、n_head、n_embd 必须为正整数")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) 必须能被 n_head ({self.n_head}) 整除"
            )
        if self.arch_mode not in VALID_ARCH_MODES:
            raise ValueError(
                f"未知 arch_mode={self.arch_mode!r}，请选择 {VALID_ARCH_MODES}"
            )
        if self.arch_mode == "modern" and self.head_dim % 2 != 0:
            raise ValueError(
                f"RoPE 需要 head_dim ({self.head_dim}) 为偶数，以便两两配对旋转"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout ({self.dropout}) 必须在 [0, 1) 区间内")

    @property
    def head_dim(self) -> int:
        """单个注意力头的维度 d_k = n_embd // n_head。"""
        return self.n_embd // self.n_head

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "GPTConfig":
        return cls(**data)


def build_preset_config(preset: str = "17m", arch_mode: str = "gpt2") -> GPTConfig:
    """按预设档位构建配置：默认 17m（17.6M），可选 30m（30.0M）。"""
    presets = {
        "17m": {"n_layer": 6, "n_head": 4, "n_embd": 256, "block_size": 256},
        "30m": {"n_layer": 6, "n_head": 6, "n_embd": 384, "block_size": 256},
    }
    if preset not in presets:
        raise ValueError(f"未知预设 {preset!r}，可选: {tuple(presets)}")
    return GPTConfig(arch_mode=arch_mode, **presets[preset])


def estimate_params(config: GPTConfig) -> Dict[str, int]:
    """按架构公式估算各模块参数量（假设 wte 与 lm_head 权重共享）。"""
    d = config.n_embd
    bias_mult = 1 if config.bias else 0

    wte_params = config.vocab_size * d
    wpe_params = config.block_size * d if config.arch_mode == "gpt2" else 0

    # 每个 Block 的 Attention: q/k/v/o 四个 (d, d) 投影矩阵 -> 4 * d^2
    attn_per_block = 4 * (d * d + bias_mult * d)
    # 每个 Block 的 MLP: fc_up (d -> 4d) + fc_down (4d -> d) -> 8 * d^2
    mlp_per_block = (d * 4 * d + bias_mult * 4 * d) + (4 * d * d + bias_mult * d)
    # 两个归一化层：RMSNorm 只有 weight (d)；LayerNorm 在 bias=False 时也只有 weight (d)
    norm_per_layer = d * (1 + (bias_mult if config.arch_mode == "gpt2" else 0))
    norms_per_block = 2 * norm_per_layer

    blocks_params = config.n_layer * (attn_per_block + mlp_per_block + norms_per_block)
    final_norm_params = norm_per_layer
    total_params = wte_params + wpe_params + blocks_params + final_norm_params
    rule_of_thumb = 12 * config.n_layer * d * d + wte_params

    return {
        "wte_tied_with_lm_head": wte_params,
        "wpe": wpe_params,
        "blocks": blocks_params,
        "final_norm": final_norm_params,
        "non_embedding": blocks_params + final_norm_params,
        "total": total_params,
        "rule_of_thumb_12Ld2_plus_Vd": rule_of_thumb,
    }


if __name__ == "__main__":
    for mode in VALID_ARCH_MODES:
        cfg = build_preset_config("17m", arch_mode=mode)
        stats = estimate_params(cfg)
        assert cfg.head_dim == 64
        ratio = stats["total"] / stats["rule_of_thumb_12Ld2_plus_Vd"]
        assert 0.99 <= ratio <= 1.02
        print(
            f"[{mode:6}] L={cfg.n_layer}, H={cfg.n_head}, D={cfg.n_embd}, "
            f"head_dim={cfg.head_dim} | 总参数 {stats['total'] / 1e6:.2f}M "
            f"(主体 {stats['non_embedding'] / 1e6:.2f}M, 经验公式 12Ld^2+Vd = "
            f"{stats['rule_of_thumb_12Ld2_plus_Vd'] / 1e6:.2f}M)"
        )

    # 验证不变量：n_embd 不能被 n_head 整除时必须报错
    try:
        GPTConfig(n_embd=250, n_head=4)
        raise AssertionError("非法配置未被拦截")
    except ValueError as exc:
        print(f"非法配置拦截通过：{exc}")

    # 验证序列化与反序列化往返一致
    sample_cfg = build_preset_config("30m", arch_mode="modern")
    assert GPTConfig.from_dict(sample_cfg.to_dict()) == sample_cfg
    print("config.py 全部自测通过！")
