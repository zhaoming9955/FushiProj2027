"""核心单元测试：验证因果自注意力零泄漏、RoPE 相对位置性、KV Cache 等价性与 RMSNorm。

运行方式（在 proj2-minigpt 根目录）：
    python -m unittest tests/test_attention.py -v
"""

import unittest

import torch

from src.attention import CausalSelfAttention, apply_rotary_emb, precompute_rope_cache
from src.config import GPTConfig
from src.model import MiniGPT, RMSNorm


class TestAttentionAndModernModules(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_causal_mask_zero_future_leakage_by_perturbation(self) -> None:
        """前向扰动法：剧烈改动位置 >= t+1 的输入，断言位置 <= t 的输出绝对不变。"""
        for mode in ("gpt2", "modern"):
            cfg = GPTConfig(
                vocab_size=128,
                block_size=16,
                n_layer=2,
                n_head=4,
                n_embd=32,
                dropout=0.0,
                arch_mode=mode,
            )
            attn = CausalSelfAttention(cfg)
            attn.eval()
            rope = (
                precompute_rope_cache(cfg.head_dim, cfg.block_size)
                if mode == "modern"
                else None
            )

            x = torch.randn(2, 12, 32)
            with torch.no_grad():
                out_orig, _ = attn(x, rope_cache=rope)
                for split_t in (1, 5, 10):
                    x_mod = x.clone()
                    x_mod[:, split_t:, :] += 50.0
                    out_mod, _ = attn(x_mod, rope_cache=rope)
                    # 过去及当前位置 (0 .. split_t - 1) 必须严格一致
                    self.assertTrue(
                        torch.allclose(out_orig[:, :split_t, :], out_mod[:, :split_t, :], atol=1e-6),
                        msg=f"mode={mode}, split_t={split_t} 检测到未来信息泄漏！",
                    )
                    # 被修改的未来位置本身输出应发生变化
                    self.assertFalse(
                        torch.allclose(out_orig[:, split_t:, :], out_mod[:, split_t:, :], atol=1e-3),
                    )

    def test_causal_mask_zero_future_leakage_by_gradient(self) -> None:
        """反向梯度法：仅对第 t 步输出反传，断言所有 j > t 位置的输入梯度严格为 0。"""
        cfg = GPTConfig(block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0, arch_mode="modern")
        attn = CausalSelfAttention(cfg)
        attn.eval()
        rope = precompute_rope_cache(cfg.head_dim, cfg.block_size)

        x = torch.randn(1, 10, 32, requires_grad=True)
        out, _ = attn(x, rope_cache=rope)
        target_pos = 4
        loss = out[0, target_pos].sum()
        loss.backward()

        assert x.grad is not None
        # 未来位置 (5..9) 对第 4 步输出的影响梯度必须全为 0
        future_grad_norm = x.grad[0, target_pos + 1 :].abs().max().item()
        past_grad_norm = x.grad[0, : target_pos + 1].abs().max().item()
        self.assertEqual(future_grad_norm, 0.0)
        self.assertGreater(past_grad_norm, 0.0)

    def test_rope_relative_position_property(self) -> None:
        """RoPE 数学核心性质：q@k 点积只依赖相对距离 (m - n)，整体平移后保持不变。"""
        head_dim = 16
        cos, sin = precompute_rope_cache(head_dim=head_dim, max_seq_len=32)

        q = torch.randn(1, 2, 1, head_dim)
        k = torch.randn(1, 2, 1, head_dim)

        # (m=2, n=5) 与整体右移 7 位后的 (m=9, n=12) 相对距离同为 -3
        q_m1 = apply_rotary_emb(q, cos, sin, start_pos=2)
        k_n1 = apply_rotary_emb(k, cos, sin, start_pos=5)
        dot_1 = (q_m1 * k_n1).sum(dim=-1)

        q_m2 = apply_rotary_emb(q, cos, sin, start_pos=9)
        k_n2 = apply_rotary_emb(k, cos, sin, start_pos=12)
        dot_2 = (q_m2 * k_n2).sum(dim=-1)

        self.assertTrue(torch.allclose(dot_1, dot_2, atol=1e-5))

    def test_kv_cache_matches_full_forward(self) -> None:
        """全模型级验收：Prefill + 逐 token KV Cache 解码与整段全量重算的 logits 严格等价。"""
        for mode in ("gpt2", "modern"):
            cfg = GPTConfig(
                vocab_size=128,
                block_size=24,
                n_layer=3,
                n_head=4,
                n_embd=32,
                dropout=0.0,
                arch_mode=mode,
            )
            model = MiniGPT(cfg)
            model.eval()
            tokens = torch.randint(0, cfg.vocab_size, (2, 14), dtype=torch.long)

            with torch.no_grad():
                logits_full, _, _ = model(tokens)

                # 先预填充前 6 个 token，再逐个喂入第 6..13 个 token
                prefill_logits, _, caches = model(tokens[:, :6], kv_caches=None, start_pos=0)
                step_logits = [prefill_logits]
                for pos in range(6, 14):
                    cur_logits, _, caches = model(
                        tokens[:, pos : pos + 1], kv_caches=caches, start_pos=pos
                    )
                    step_logits.append(cur_logits)
                logits_cached = torch.cat(step_logits, dim=1)

            self.assertTrue(
                torch.allclose(logits_full, logits_cached, atol=1e-4),
                msg=f"mode={mode} KV Cache 输出与全量前向不一致！",
            )

    def test_rmsnorm_matches_formula(self) -> None:
        """验证 RMSNorm 严格按 x / sqrt(mean(x^2) + eps) * weight 计算。"""
        norm = RMSNorm(dim=8, eps=1e-6)
        x = torch.randn(3, 5, 8)
        y = norm(x)
        expected = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
        self.assertTrue(torch.allclose(y, expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
