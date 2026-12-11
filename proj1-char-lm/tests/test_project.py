"""用纯 ASCII 小样本检查关键步骤。运行 python -m unittest discover -s tests -v。"""

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ProjectTests(unittest.TestCase):
    def test_windows_include_newline_and_eos_without_crossing_blocks(self):
        from src.lm_data import build_dataset, build_vocab
        import torch

        blocks = ["a\nb", "c"]
        vocab = build_vocab(blocks, min_count=1)
        bos, eos = vocab.index("<BOS>"), vocab.index("<EOS>")
        ch_a, newline = vocab.index("a"), vocab.index("\n")
        ch_b, ch_c = vocab.index("b"), vocab.index("c")
        inputs, targets = build_dataset(blocks, vocab, context_size=2)
        self.assertEqual(inputs.tolist(), [[bos, bos], [bos, ch_a],
                                           [ch_a, newline], [newline, ch_b], [bos, bos], [bos, ch_c]])
        self.assertEqual(targets.tolist(), [ch_a, newline, ch_b, eos, ch_c, eos])
        self.assertEqual(inputs.dtype, torch.long)

    def test_whole_blocks_split_before_building_vocab(self):
        from src.lm_data import build_dataset, build_vocab, split_blocks

        blocks = list("abcdefghij")
        splits = split_blocks(blocks, seed=42)
        self.assertEqual([len(splits[name]) for name in ("train", "val", "test")], [8, 1, 1])
        self.assertCountEqual(splits["train"] + splits["val"] + splits["test"], blocks)
        self.assertEqual(splits, split_blocks(blocks, seed=42))
        vocab = build_vocab(splits["train"], min_count=1)
        _, targets = build_dataset(splits["val"], vocab, context_size=1)
        self.assertEqual(targets.tolist(), [vocab.index("<UNK>"), vocab.index("<EOS>")])

    def test_repeated_pairs_accumulate_and_smoothing_handles_empty_row(self):
        from src import bigram_count
        from src.lm_data import count_transitions
        import torch

        inputs = torch.tensor([[0], [0], [0]])
        targets = torch.tensor([0, 1, 1])
        counts = count_transitions(inputs, targets, vocab_size=2)
        self.assertEqual(counts.tolist(), [[1, 2], [0, 0]])
        probabilities = bigram_count.count_probabilities(counts, alpha=1)
        torch.testing.assert_close(probabilities, torch.tensor([[0.4, 0.6], [0.5, 0.5]]))
        expected = -(math.log(0.4) + 2 * math.log(0.6)) / 3
        self.assertAlmostEqual(bigram_count.mean_nll(probabilities, inputs, targets), expected, places=6)

    def test_bos_cannot_be_sampled(self):
        from src.lm_data import sample_next
        import torch

        generator = torch.Generator().manual_seed(2)
        logits = torch.tensor([100.0, 0.0, -100.0])
        self.assertEqual(sample_next(logits, 1.0, generator), 1)
        self.assertEqual(logits[0].item(), 100.0)

    def test_linear_model_converges_to_smoothed_count_solution(self):
        from src import bigram_nn
        import torch

        counts = torch.tensor([[7, 1], [0, 2]])
        trained_probabilities, initial_loss, final_loss = bigram_nn.fit_tiny_bigram(counts, alpha=0.5)
        expected = torch.tensor([[7.5 / 9, 1.5 / 9], [0.5 / 3, 2.5 / 3]])
        torch.testing.assert_close(trained_probabilities, expected, atol=0.0002, rtol=0)
        torch.testing.assert_close(bigram_nn.analytic_logits(counts, 0.5).softmax(dim=1), expected)
        self.assertGreater(initial_loss, final_loss)

    def test_mlp_shape_and_nearly_uniform_initial_predictions(self):
        from src.mlp_lm import MLPLanguageModel
        import torch

        model = MLPLanguageModel(8, 3, 4, 12, use_batchnorm=True)
        logits = model(torch.tensor([[0, 0, 2], [0, 2, 1]]))
        self.assertEqual(tuple(logits.shape), (2, 8))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([2, 1]))
        self.assertAlmostEqual(loss.item(), math.log(8), delta=0.02)

    def test_checkpoint_roundtrip_preserves_eval_logits(self):
        from src import mlp_lm
        import torch

        vocab = ["<BOS>", "<EOS>", "<UNK>", "\n", "a"]
        model = mlp_lm.MLPLanguageModel(len(vocab), 2, 3, 4, use_batchnorm=True)
        inputs = torch.tensor([[0, 0], [0, 4]])
        model(inputs)  # 更新一次 BatchNorm 的运行统计量。
        model.eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            mlp_lm.save_checkpoint(path, model, vocab)
            restored, restored_vocab = mlp_lm.load_checkpoint(path, "cpu")
            self.assertEqual(vocab, restored_vocab)
            self.assertFalse(restored.training)
            torch.testing.assert_close(restored(inputs), model(inputs))

    def test_cli_accepts_prefix_with_unknown_character(self):
        from src.app import generate_from_checkpoint
        from src import mlp_lm
        import torch

        vocab = ["<BOS>", "<EOS>", "<UNK>", "\n", "a"]
        model = mlp_lm.MLPLanguageModel(len(vocab), 2, 3, 4, use_batchnorm=False)
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.fill_(-100)
            model.output.bias[1] = 100
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            mlp_lm.save_checkpoint(path, model, vocab)
            text, ended = generate_from_checkpoint(path, "Za", 5, 0.8, 1)
            self.assertEqual(text, "Za")
            self.assertTrue(ended)

    def test_missing_checkpoint_message_names_the_training_output(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.pt"
            # 新开一个 Python 进程，检验学生实际从终端执行时看到的报错。
            result = subprocess.run(
                [sys.executable, "-m", "src.app", "--checkpoint", str(missing)],
                cwd=project, capture_output=True, encoding="utf-8", check=False,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--checkpoint runs/mlp/model.pt", result.stderr)


if __name__ == "__main__":
    unittest.main()
