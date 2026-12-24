import unittest

import torch

from compass import Predictor, normalize, retrieval
from compass_cache import ACTIONS, DIRECTIONS, STATES, prompts


class CompassTests(unittest.TestCase):
    def test_phrase_split(self):
        for templates in (ACTIONS, [[s.format(d) for d in DIRECTIONS] for s in STATES]):
            self.assertEqual(len(set(sum(templates, []))), 32)
        tests = list(prompts())
        self.assertEqual(len(tests), 160)
        for n in (1, 2):
            counts = [sum(k == n and y == d for _, y, k in tests) for d in range(4)]
            self.assertEqual(len(set(counts)), 1)
        self.assertIn(("I am looking north. I swing left. I swing right. I am now facing", 0, 2), tests)

    def test_future_templates_do_not_change_train_features(self):
        for shape in [(64, 10), (64, 5, 10)]:
            x = torch.randn(shape)
            y = normalize(x, center_pool=True)
            x.reshape(2, 32, -1)[:, 24:] += 100
            torch.testing.assert_close(y[:, :24], normalize(x, center_pool=True)[:, :24])

    def test_padding_and_gradients(self):
        net = Predictor(10, 8, pool=True)
        x = torch.randn(2, 24, 5, 10)
        z = net.constructor(x)
        torch.testing.assert_close(z, net.constructor(torch.nn.functional.pad(x, (0, 0, 0, 4))))
        net(z, torch.arange(4), torch.arange(4)).sum().backward()
        self.assertGreater(net.constructor[0].score.weight.grad.abs().sum().item(), 0)

    def test_retrieval(self):
        self.assertEqual(retrieval(torch.eye(4).repeat(2, 8, 1)), [1., 1.])


if __name__ == "__main__":
    unittest.main()
