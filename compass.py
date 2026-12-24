"""Learn a signature space from one-turn prediction and reuse it for two turns."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class Pool(nn.Module):
    """Learn a score per token while fitting the second-stage objective."""
    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1, bias=False)

    def forward(self, x):
        mask = x.abs().sum(-1, keepdim=True) == 0
        weights = self.score(x).masked_fill(mask, -torch.inf).softmax(-2)
        return (weights * x).sum(-2)


class Predictor(nn.Module):
    def __init__(self, width, size, pool=False):
        super().__init__()
        self.constructor = nn.Sequential(
            Pool(width) if pool else nn.Identity(),
            nn.Linear(width, size), nn.LayerNorm(size), nn.Tanh())
        self.step = nn.Sequential(nn.Linear(2*size, 2*size), nn.GELU(), nn.Linear(2*size, size))

    def forward(self, z, direction, action):
        state = z[0, direction]
        turn = z[1, action]
        forecast = self.step(torch.cat([state, turn], -1))
        return 10 * F.normalize(forecast) @ F.normalize(z[0, :4]).T


def normalize(x, center_pool=False):
    # Estimate centering and scale exclusively from the six training templates.
    if x.ndim == 3:
        z = F.normalize(x, dim=-1).reshape(2, 32, x.size(1), -1)
        if center_pool:
            valid = z.abs().sum(-1) > 0
            center = z[:, :24][valid[:, :24]].mean(0)
            z = (z - center) * valid.unsqueeze(-1)
        return z * x.size(-1)**.5
    x = x.reshape(2, 8, 4, -1)
    center = x[:, :6].mean((0, 1, 2))
    x = x - center
    return (x / x[:, :6].square().mean().sqrt().clamp_min(1e-6)).flatten(1, 2)


def accuracy(pred, target):
    return round((pred == target).float().mean().item(), 5)


def retrieval(z):
    # Is the nearest canonical signature the correct paraphrase?
    z = F.normalize(z, dim=-1)
    scores = z[:, 24:] @ z[:, :4].transpose(1, 2)
    return [accuracy(s.argmax(-1), torch.arange(4).repeat(2)) for s in scores]


@torch.no_grad()
def measure(net, x, train):
    z = net.constructor(x)
    d, a = train.T
    result = {"train": accuracy(net(z, d, a).argmax(-1), (d+a) % 4),
              "retrieval_state_turn": retrieval(z)}
    d, a, b = torch.cartesian_prod(*[torch.arange(4)] * 3).T
    for template, label in [(6, "short"), (7, "long")]:
        offset = 4 * template
        first = net(z, d + offset, a + offset).argmax(-1)
        # Reuse the selected canonical state with a new action. No gold intermediate.
        second = net(z, first, b + offset).argmax(-1)
        result[label] = [accuracy(first, (d+a) % 4), accuracy(second, (d+a+b) % 4)]
    return result


def run(x, size, seed):
    torch.manual_seed(seed)
    train = torch.cartesian_prod(torch.arange(24), torch.arange(24))
    net = Predictor(x.size(-1), size, x.ndim == 4)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    rows = {}
    for step in range(301):
        if step in (0, 50, 150, 300):
            rows[step] = measure(net, x, train)
        if step == 300:
            break
        d, a = train[torch.randint(len(train), (96,))].T
        z = net.constructor(x[:, :24])
        # Each positive is the signature of one true direction sentence.
        # All other direction sentences are competing candidates.
        loss = F.cross_entropy(net(z, d, a), (d+a) % 4)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(parameters=sum(p.numel() for p in net.parameters()), history=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("compass.pt"))
    parser.add_argument("--out", type=Path, default=Path("compass.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = torch.load(args.cache, weights_only=True)
    direct = torch.tensor(data["direct"]).view(2, 80, 3)
    result = dict(model=data["source"], revision=data["revision"], torch=torch.__version__,
                  direct={}, features={})
    for label, rows in zip(("short", "long"), direct):
        result["direct"][label] = [accuracy(rows[rows[:, 0] == n, 2], rows[rows[:, 0] == n, 1])
                                   for n in (1, 2)]
    print("Direct pretrained", result["direct"], flush=True)
    for name in ("counts", "last", "mean", "logits", "middle", "middle_centered"):
        x = normalize(data[name.removesuffix("_centered")], name.endswith("_centered"))
        feature = {"raw_retrieval_state_turn": retrieval(x.sum(-2) if x.ndim == 4 else x)}
        for size in (8, 32):
            runs = [run(x, size, seed) for seed in (7, 19, 41)]
            feature[size] = runs
            final = [r["history"][300] for r in runs]
            print(name, size, runs[0]["parameters"],
                  {key: torch.tensor([f[key] for f in final]).mean(0).tolist()
                   for key in ("train", "short", "long", "retrieval_state_turn")}, flush=True)
        result["features"][name] = feature
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
