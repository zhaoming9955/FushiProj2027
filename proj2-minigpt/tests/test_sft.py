"""第 8–11 步验收。合成数据和小模型即可，无需下载权重。"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.config import GPTConfig
from src.evaluate_sft import answer_question, exact_match
from src.model import MiniGPT
from src.prepare_sft import TYPES, build_splits
from src.sft_dataset import collate_batch, encode_pair, format_prompt
from src.sft_train import answer_loss, full_optimizer


class SFTTests(unittest.TestCase):
    def test_split_by_fact_and_pair_questions(self):
        data = build_splits()
        self.assertEqual([len(data[k]) for k in ("train", "val", "test", "rephrased")],
                         [12000, 400, 400, 400])
        seen = set()
        for split in ("train", "val", "test"):
            rows = data[split]
            for i in range(0, len(rows), 4):
                group = rows[i:i + 4]
                context = group[0]["context"]
                self.assertEqual(tuple(r["type"] for r in group), TYPES)
                facts = context.rstrip(".").split(". ")
                self.assertEqual(len(facts), 2)
                for fact in facts:
                    self.assertNotIn(fact, seen)
                    seen.add(fact)
                for r in group:
                    self.assertEqual(context, r["context"])
                    self.assertIn(r["answer"], context)
        for a, b in zip(data["test"], data["rephrased"]):
            self.assertNotEqual(a["question"], b["question"])
            self.assertEqual(dict(a, question=b["question"]), b)

    def test_first_answer_eos_and_padding(self):
        a = encode_pair([10, 11, 12], [20, 21], 99, 5)
        b = encode_pair([11], [22], 99, 5)
        x, y = collate_batch([a, b])
        self.assertEqual(x.tolist(), [[10, 11, 12, 20, 21], [11, 22, 0, 0, 0]])
        self.assertEqual(y.tolist(), [[-100, -100, 20, 21, 99], [22, 99, -100, -100, -100]])
        self.assertEqual(y.dtype, torch.long)

    def test_reject_bad_inputs(self):
        for prompt, answer in [([], [2]), ([1], []), ([1, 2], [3, 4])]:
            with self.assertRaises(ValueError):
                encode_pair(prompt, answer, 99, 3)
        with self.assertRaises(ValueError):
            format_prompt("Story", "  ")

    def test_all_parameters_and_real_update(self):
        cfg = GPTConfig(vocab_size=64, block_size=8, n_layer=1, n_head=2,
                        n_embd=16, dropout=0.0, arch_mode="modern")
        model = MiniGPT(cfg).requires_grad_(False)
        optimizer = full_optimizer(model, 0.001)
        params = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertCountEqual(list(map(id, model.parameters())), list(map(id, params)))
        self.assertTrue(all(p.requires_grad for p in params))
        x, y = collate_batch([encode_pair([1, 2, 3], [4], 5, 8)])
        before = model.wte.weight.detach().clone()
        _, loss, _ = model(x, y)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in params))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.wte.weight))

    def test_loss_weighted_by_valid_tokens(self):
        batches = [(torch.tensor(1.), torch.tensor([2, 3, -100])),
                   (torch.tensor(4.), torch.tensor([-100, -100, 3]))]
        class FakeModel(torch.nn.Module):
            def forward(self, x, y):
                return None, x, None
        self.assertAlmostEqual(answer_loss(FakeModel(), batches, torch.device("cpu"), None), 2.)

    def test_only_score_generated_suffix(self):
        model = SimpleNamespace(config=SimpleNamespace(block_size=256))
        enc = SimpleNamespace(encode_ordinary=lambda text: list(text.encode()),
                              decode=lambda ids: bytes(ids).decode(), eot_token=99)
        with patch("src.evaluate_sft.generate_tokens",
                   side_effect=lambda m, ids, n, **kwargs: ids + list(b" John")) as gen:
            self.assertEqual(answer_question(model, enc, "John went.", "Who?"), "John")
            self.assertEqual(bytes(gen.call_args.args[1]), b"Question: Who?\nStory: John went.\nAnswer:")
            self.assertEqual(gen.call_args.kwargs["temperature"], 0.)
            with self.assertRaises(ValueError):
                answer_question(model, enc, "A" * 256, "Who?")
        self.assertTrue(exact_match(" JOHN. ", "John"))
        self.assertFalse(exact_match("John went.", "John"))
        self.assertFalse(exact_match("John", "Jo"))


if __name__ == "__main__":
    unittest.main()
