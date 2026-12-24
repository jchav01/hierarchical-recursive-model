import unittest

import torch

import experiment as e


class ForecastTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(2)
        self.train, self.valid, self.test = e.datasets(7)
        self.x, self.y = e.reports(self.train, torch.Generator().manual_seed(7), 12)

    def test_splits_and_labels(self):
        rows = torch.cat([self.train, self.valid, self.test])
        self.assertEqual(len(torch.unique(rows, dim=0)), 4096)
        owner = torch.where(self.x[:, :, 1] == 10, self.x[:, :, 0], self.x[:, :, 2])
        self.assertTrue(torch.equal(owner, self.y))
        self.assertTrue(torch.equal(self.y[:, 8:], self.y[:, 2:4]))

    def test_training_forecasts_match_prefix_only_inference(self):
        for mode in ("learned", "last", "residual", "ordered"):
            reader, second, third = e.Reader(), e.Level(4, mode), e.Level(2, mode)
            models = reader, second, third, e.Direct()
            f = e.features(models, self.x[:, :8])
            altered = self.x.clone()
            altered[:, 8:] = 0
            for x in (self.x, altered):
                h = reader(x).flatten(1, 2)
                torch.testing.assert_close(second.loss(h[:, :-4])[0], f["level2"])
                torch.testing.assert_close(third.loss(second.trace(h))[0], f["level3"])

    def test_context_limit(self):
        models = e.Reader(), e.Level(4, "learned"), e.Level(2, "learned"), e.Direct()
        x = self.x[:, :8].clone()
        before = e.features(models, x)
        x[:, :4] = 0
        after = e.features(models, x)
        for key in ["level2", "short"]:
            torch.testing.assert_close(before[key], after[key])
        self.assertFalse(torch.allclose(before["level3"], after["level3"]))

    def test_learned_constructor_gets_gradient(self):
        level = e.Level(4, "learned")
        pred, truth, match = level.loss(torch.randn(5, 36, e.D))
        (level.decode(pred).square().mean() + match).backward()
        self.assertGreater(level.gate.weight.grad.abs().sum().item(), 0)
        self.assertGreater(level.value.weight.grad.abs().sum().item(), 0)

    def test_freezing_and_reproducibility(self):
        runs = []
        for _ in range(2):
            torch.manual_seed(9)
            models = e.train(self.train, 9, 2, "learned")
            self.assertTrue(all(not p.requires_grad for m in models for p in m.parameters()))
            runs.append(e.features(models, self.x[:, :8]))
        for key in runs[0]:
            torch.testing.assert_close(runs[0][key], runs[1][key])


if __name__ == "__main__":
    unittest.main()
