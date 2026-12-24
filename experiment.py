"""Three-stage causal forecasting on recurring ownership reports."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

WORDS = "Ada Ben Cy Di key cup book pen map bag owns belongs_to .".split()
V = len(WORDS)
D = 32
PAST = 8


def datasets(seed):
    # Disjoint assignments, including rotations of the starting object.
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randperm(4**6, generator=rng)
    tables = (ids[:, None] // (4 ** torch.arange(6))) % 4
    return tables[:3072], tables[3072:3584], tables[3584:]


def reports(tables, rng, count=None):
    if count is not None:
        tables = tables[torch.randint(len(tables), (count,), generator=rng)]
    start = torch.randint(6, (len(tables), 1), generator=rng)
    obj = (start + torch.arange(PAST + 2)) % 6
    owner = tables.gather(1, obj)
    reverse = torch.rand(obj.shape, generator=rng) < .5
    x = torch.stack([torch.where(reverse, obj + 4, owner), 10 + reverse.long(),
                     torch.where(reverse, owner, obj + 4), torch.full_like(obj, 12)], -1)
    return x, owner


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.rnn = nn.GRU(D, D, batch_first=True)
        self.head = nn.Linear(D, V)

    def forward(self, x):
        # Reset between reports. No lookahead across the forecast boundary.
        h, _ = self.rnn(self.emb(x.flatten(0, 1)))
        return h.reshape(*x.shape, D)


class Level(nn.Module):
    def __init__(self, group, mode):
        super().__init__()
        self.group = group
        self.mode = mode
        self.value = nn.Linear(D, D)
        self.gate = nn.Linear(D, 1)
        self.predict = nn.Sequential(nn.Linear(4 * D, 64), nn.GELU(), nn.Linear(64, D))
        self.decode = nn.Linear(D, 2 * 4 * V)
        if mode == "ordered" and group == 2:
            # Keep control initialization identical across ablations.
            with torch.random.fork_rng(devices=[]):
                self.pair = nn.Linear(2 * D, D)

    def signatures(self, activity):
        a = activity.reshape(len(activity), -1, self.group, D)
        if self.mode == "ordered" and self.group == 2:
            return self.pair(a.flatten(2))
        if self.mode == "last":
            return a[:, :, -1]
        weights = self.gate(a).softmax(2)
        return (weights * self.value(a).tanh()).sum(2)

    def forward(self, activity):
        s = self.signatures(activity)
        windows = F.pad(s, (0, 0, 3, 0)).unfold(1, 4, 1).transpose(-1, -2)
        return self.predict(windows.flatten(2))

    def trace(self, activity):
        """Optionally preserve the observed signature beside the forecast."""
        z = self(activity)
        return z + self.signatures(activity) if self.mode in ("residual", "ordered") else z

    def loss(self, activity):
        # Only the last group is future. Train a shared decoder on real
        # and forecast signatures. The decoder never receives a prefix.
        history = activity[:, :-self.group]
        truth = self.signatures(activity[:, -self.group:])[:, 0]
        forecast = self(history)[:, -1]
        return forecast, truth, F.mse_loss(forecast, truth.detach())


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Embedding(V, 8), nn.Flatten(),
                                 nn.Linear(PAST * 4 * 8, 48), nn.GELU(), nn.Linear(48, D))
        self.decode = nn.Linear(D, 8 * V)

    def forward(self, x):
        return self.net(x)


def ce(scores, tokens):
    return F.cross_entropy(scores.reshape(-1, V), tokens.reshape(-1))


def train(train_set, seed, steps, mode):
    rng = torch.Generator().manual_seed(seed + 11)
    reader, second, third = Reader(), Level(4, mode), Level(2, mode)
    direct = Direct()

    def fit(net, objective):
        opt = torch.optim.AdamW(net.parameters(), lr=.004)
        for _ in range(steps):
            x, _ = reports(train_set, rng, 96)
            opt.zero_grad()
            loss = objective(x)
            loss.backward()
            opt.step()
        net.eval().requires_grad_(False)

    fit(reader, lambda x: ce(reader.head(reader(x)[:, :, :-1]), x[:, :, 1:]))

    def layer_loss(x, level):
        h = reader(x).flatten(1, 2)
        if level is second:
            # One future report for signature matching, two for grounding.
            h = h[:, :-4]
            n = 4
        else:
            h = second.trace(h)
            n = 8
        pred, truth, match = level.loss(h)
        future = x[:, PAST:].flatten(1)
        observed = level.decode(truth).view(len(x), 8, V)[:, :n]
        return ce(level.decode(pred), future) + ce(observed, future[:, :n]) + match

    for level in [second, third]:
        fit(level, lambda x: layer_loss(x, level))
    fit(direct, lambda x: ce(direct.decode(direct(x[:, :PAST])), x[:, PAST:]))
    return reader, second, third, direct


@torch.no_grad()
def features(models, prefix):
    reader, second, third, direct = models
    h = reader(prefix)
    z = second(h.flatten(1, 2))
    return {"blank": torch.zeros(len(h), D), "short": h[:, -1, -1],
            "level2": z[:, -1], "level3": third(second.trace(h.flatten(1, 2)))[:, -1], "direct": direct(prefix)}


def evaluate(models, train_set, heldout, seed):
    rng = torch.Generator().manual_seed(seed + 50)
    x, y = reports(train_set, rng, 4096)
    u, v = reports(heldout, rng)
    train_features = features(models, x[:, :PAST])
    test_features = features(models, u[:, :PAST])
    result = {}
    for name, a in train_features.items():
        b = test_features[name]
        # Independent probes trained only after all predictors are frozen.
        torch.manual_seed(seed + 100)
        probe = nn.Linear(D, 2 * 4 + 8 * V)
        opt = torch.optim.Adam(probe.parameters(), lr=.04)
        for _ in range(120):
            scores = probe(a)
            loss = F.cross_entropy(scores[:, :8].reshape(-1, 4), y[:, PAST:].flatten())
            loss = loss + ce(scores[:, 8:], x[:, PAST:])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            scores = probe(b)
            facts = scores[:, :8].view(-1, 2, 4)
            target = v[:, PAST:]
            acc = (facts.argmax(-1) == target).float().mean(0)
            result[name] = dict(owner_accuracy=acc.tolist(),
                                token_nll=ce(scores[:, 8:], u[:, PAST:]).item(),
                                feature_sd=b.std(0).mean().item())
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps", type=int, default=400)
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--mode", choices=["learned", "last", "residual", "ordered"], default="learned")
    cli.add_argument("--out", type=Path, default=Path("run.json"))
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("steps must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    train_set, valid, test = datasets(args.seed)
    models = train(train_set, args.seed, args.steps, args.mode)
    counts = [sum(p.numel() for p in m.parameters()) for m in models]
    report = dict(seed=args.seed, steps=args.steps, mode=args.mode, torch=torch.__version__,
                  parameters=dict(zip(["reader", "level2", "level3", "direct"], counts)),
                  validation=evaluate(models, train_set, valid, args.seed),
                  test=evaluate(models, train_set, test, args.seed))
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Forecast        owner +1   owner +2   token NLL")
    for name, row in report["test"].items():
        a, b = row["owner_accuracy"]
        print(f"{name:14} {a:8.1%}   {b:8.1%}   {row['token_nll']:9.3f}")


if __name__ == "__main__":
    main()
