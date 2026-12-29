"""Offline regression tests for the experiment protocol and update equations."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import cifar_muon_compare as lab


CPU = torch.device("cpu")


def cpu_args(*extra):
    with patch("sys.argv", [
        "cifar_muon_compare.py", "--device", "cpu", "--num-workers", "0",
        "--width", "4", "--blocks", "1", "1", "1", "1", "--epochs", "3", *extra,
    ]):
        return lab.parse_args()


class OptimizerTests(unittest.TestCase):
    def test_first_update_matches_equations(self):
        grad = torch.tensor([3., -4.])
        p = nn.Parameter(torch.tensor([2., -1.]))
        p.grad = grad
        sgd = lab.ManualSGD([p], lr=0.1, momentum=0.9, weight_decay=0.2)
        sgd.step()
        torch.testing.assert_close(p, torch.tensor([1.66, -0.58]))
        q = nn.Parameter(torch.tensor([2., -1.]))
        q.grad = grad
        adamw = lab.ManualAdamW([q], lr=0.1, weight_decay=0.2)
        adamw.step()
        torch.testing.assert_close(q, torch.tensor([1.86, -0.88]))

    def test_muon_matrix_and_bias_groups(self):
        layer = nn.Linear(2, 3)
        opt = lab.ManualMuonAdamW(layer.named_parameters(), weight_decay=0)
        self.assertEqual(opt.matrix_names, ["weight"])
        self.assertEqual(opt.other_names, ["bias"])
        initial = layer.weight.detach().clone()
        # A zero matrix must stay zero throughout Newton-Schulz normalization.
        layer.weight.grad = torch.zeros_like(initial)
        layer.bias.grad = torch.ones_like(layer.bias)
        bias = layer.bias.detach().clone()
        opt.step()
        torch.testing.assert_close(layer.weight, initial)
        torch.testing.assert_close(layer.bias, bias - opt.adamw.lr)
        update = lab.zeropower_via_newtonschulz5(torch.ones(5, 2))
        self.assertEqual(update.shape, (5, 2))
        self.assertTrue(torch.isfinite(update).all())

    def test_schedule_is_nonzero_including_one_epoch(self):
        self.assertEqual(lab.cosine_lr(0.05, 1, 1), 0.05)
        rates = [lab.cosine_lr(1, e, 6, warmup_epochs=2) for e in range(1, 7)]
        self.assertEqual(rates[:2], [0.5, 1.0])
        self.assertEqual(rates[2:], sorted(rates[2:], reverse=True))
        self.assertGreater(rates[-1], 0)
        opt = lab.ManualMuonAdamW(nn.Linear(2, 2).named_parameters())
        lab.set_optimizer_lr(opt, "muon_adamw", rates[-1])
        self.assertAlmostEqual(opt.lr, 0.01 * rates[-1])
        self.assertAlmostEqual(opt.adamw.lr, 0.001 * rates[-1])


class ProtocolTests(unittest.TestCase):
    def test_splits_and_batch_order_are_repeatable(self):
        data = lab.load_data("cifar10", ".", fake_data=True, aug="basic")
        args = cpu_args()
        a, val, test = lab.make_loaders(data, args, 42, CPU)
        torch.rand(50)  # unrelated calls must not perturb the sampler
        b, val2, _ = lab.make_loaders(data, args, 42, CPU)
        _, val3, _ = lab.make_loaders(data, args, 43, CPU)
        self.assertEqual(a.dataset.indices, b.dataset.indices)
        self.assertEqual(val.dataset.indices, val2.dataset.indices)
        self.assertNotEqual(val.dataset.indices, val3.dataset.indices)
        self.assertEqual(list(a.sampler), list(b.sampler))
        self.assertTrue(set(a.dataset.indices).isdisjoint(val.dataset.indices))
        self.assertEqual(len(a.dataset) + len(val.dataset), len(data[0]))
        self.assertIs(val.dataset.dataset.transform, test.dataset.transform)
        self.assertIsNot(data[0].transform, test.dataset.transform)
        self.assertGreaterEqual(test.dataset.random_offset, len(data[0]))

    def test_loss_weighted_by_examples_not_batches(self):
        x = torch.tensor([[5., 0.], [5., 0.], [0., 5.]])
        y = torch.zeros(3, dtype=torch.long)
        batches = [(x[:2], y[:2]), (x[2:], y[2:])]
        loss, acc, n = lab.evaluate(nn.Identity(), batches, nn.CrossEntropyLoss(), CPU)
        self.assertAlmostEqual(loss, nn.CrossEntropyLoss()(x, y).item(), places=6)
        self.assertAlmostEqual(acc, 200 / 3)
        self.assertEqual(n, 3)
        with self.assertRaises(RuntimeError):
            lab.evaluate(nn.Identity(), [], nn.CrossEntropyLoss(), CPU)

    def test_test_set_used_once_on_selected_state_including_ties(self):
        data = lab.load_data("cifar100", ".", fake_data=True)
        args = cpu_args("--no-save-model")
        states = []

        def mock_epoch(model, *unused, **kwargs):
            # Use the BN counter to tag which epoch's state is being evaluated.
            model.stem[1].num_batches_tracked.add_(1)
            return 1.5, 50., 0, 100

        def mock_eval(model, loader, *unused, **kwargs):
            epoch = model.stem[1].num_batches_tracked.item()
            states.append((len(loader.dataset), epoch))
            if loader.dataset is data[2]:
                return 1., 40., len(loader.dataset)
            return 1., [10., 30., 30.][epoch - 1], len(loader.dataset)

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(lab, "train_one_epoch", mock_epoch), \
                patch.object(lab, "evaluate", mock_eval):
            output = Path(tmp)
            rows = lab.run_one_experiment(42, "cifar100", "sgd", data, args, CPU, output)
            self.assertFalse(list(output.glob("*.pt")))
            self.assertEqual(states, [(51, 1), (51, 2), (51, 3), (128, 2)])
            self.assertEqual([r.test_acc for r in rows], [None, 40., None])
            summary = lab.summarize_rows(rows)[0]
            self.assertEqual(summary["best_epoch"], 2)
            self.assertEqual(summary["best_val_acc"], 30.)
            self.assertEqual(summary["test_acc"], 40.)
            lab.save_summary_mean_std(rows, output)
            with (output / "summary_mean_std.csv").open() as f:
                result = next(csv.DictReader(f))
            self.assertEqual(float(result["test_acc_mean"]), 40.)
            self.assertEqual(float(result["test_acc_std"]), 0.)


if __name__ == "__main__":
    unittest.main()
