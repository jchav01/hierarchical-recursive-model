"""Untrained analogy test. Each consecutive pair is demonstration, application."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DEV = 6
# subject | base present past participle contrasting-present | object
ROWS = """John|open opens opened opened closes|the door
Mary|buy buys bought bought sells|the house
The guard|lock locks locked locked unlocks|the gate
The driver|start starts started started stops|the engine
Helen|raise raises raised raised lowers|the flag
Tom|fill fills filled filled empties|the bucket
The manager|hire hires hired hired fires|the clerk
The teacher|praise praises praised praised criticizes|the pupil
Anna|push pushes pushed pushed pulls|the cart
Peter|accept accepts accepted accepted rejects|the offer
The child|break breaks broke broken fixes|the toy
The chef|heat heats heated heated cools|the soup
A mechanic at the garage|tighten tightens tightened tightened loosens|a rusty bolt
An assistant in the lab|connect connects connected connected disconnects|a red cable
Our new editor|shorten shortens shortened shortened lengthens|an article about farming
My older sister|pack packs packed packed unpacks|a suitcase for the trip
Alice, the team captain,|lead leads led led follows|the group
Robert, a local merchant,|lend lends lent lent borrows|the bicycle
A nurse who works nights|wake wakes woke woken calms|the patient in room six
A scientist who studies plants|freeze freezes froze frozen thaws|the sample from Brazil
Their youngest son|hide hides hid hidden reveals|a secret from the past
Our neighbor across the street|plant plants planted planted uproots|a young tree
The woman with a blue hat|catch catches caught caught releases|a small fish
The man in a wool coat|light lights lit lit extinguishes|a candle by the window
Each member of the board|approve approves approved approved opposes|the proposed merger
Every player on the field|attack attacks attacked attacked defends|the castle in the game
The pilot flying the plane|extend extends extended extended retracts|the landing gear
The technician wearing gloves|assemble assembles assembled assembled dismantles|the device on the bench
A visitor from Spain|remove removes removed removed adds|a decorative sticker
A librarian from Canada|keep keeps kept kept discards|an old manuscript
Her friend who lives upstairs|remember remembers remembered remembered forgets|the password for the router
His colleague who travels often|love loves loved loved hates|the food at the airport
Diana, a computer programmer,|ignore ignores ignored ignored notices|a warning on the screen
A retired judge in London|allow allows allowed allowed forbids|the use of cameras
The owner of a small hotel|increase increases increased increased decreases|the price of breakfast
The director of a local museum|include includes included included excludes|a painting by Monet"""
EDGES = {"past": (0, 1), "present": (1, 0), "negative": (0, 2),
         "affirmative": (2, 0), "question": (0, 3), "passive": (0, 4),
         "contrast": (0, 5), "sameB_present": (1, 0), "sameB_affirmative": (2, 0)}


def lower(s):
    return s if s.split()[0].rstrip(",") in {
        "John", "Mary", "Helen", "Tom", "Anna", "Peter", "Alice", "Robert", "Diana"
    } else s[0].lower() + s[1:]


def forms(row):
    s, v, o = row.split("|")
    base, now, past, participle, opposite = v.split()
    return [f"{s} {now} {o}.", f"{s} {past} {o}.", f"{s} does not {base} {o}.",
            f"Does {lower(s)} {base} {o}?", f"{o[0].upper()+o[1:]} is {participle} by {lower(s)}.",
            f"{s} {opposite} {o}.", f"{s} did not {base} {o}."]


@torch.inference_mode()
def encode(path):
    opts = dict(local_files_only=True) if path else dict(revision=REVISION)
    source = path or "HuggingFaceTB/SmolLM2-135M"
    tokenizer = AutoTokenizer.from_pretrained(source, **opts)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(source, use_safetensors=True, **opts).eval()
    texts = [s for row in ROWS.splitlines() for s in forms(row)]
    ids = tokenizer(texts, add_special_tokens=False).input_ids
    vocab = sorted(set(sum(ids, [])))
    counts = torch.tensor([[row.count(v) for v in vocab] for row in ids]).float()
    states = []
    for i in range(0, len(texts), 12):
        batch = tokenizer(texts[i:i+12], padding=True, add_special_tokens=False, return_tensors="pt")
        mask = batch.attention_mask
        length = mask.sum(1)
        h = model(**batch, use_cache=False, output_hidden_states=True).hidden_states[1:]
        pooled = [torch.stack([x[torch.arange(len(x)), length-1],
                               (x*mask.unsqueeze(-1)).sum(1)/length[:, None]]) for x in h]
        states.append(torch.stack(pooled))
        del h, pooled
    # 60 representations x paired examples x role x wording x width
    return torch.cat(states, 2).reshape(60, -1, 2, 7, 576), counts.reshape(1, -1, 2, 7, len(vocab))


def analogy(x, source, target, wrong, fixed, average, random_delta):
    a, b = x[:, :, 0, source], x[:, :, 0, target]
    candidates = x[:, :, 1]
    c, d = candidates[:, :, fixed[0]], candidates[:, :, fixed[1]]
    # All seven versions of the query, plus a copied demonstration.
    options = F.normalize(torch.cat((candidates, b.unsqueeze(2)), 2), dim=-1)
    predictions = {"shift": c+b-a, "unchanged": c, "copy": b, "C_plus_B": c+b,
                   "random_other": c+random_delta, "reverse": c+a-b, "wrong": c+wrong, "dev_average": c+average}
    scores = {}
    for key, vec in predictions.items():
        sims = (F.normalize(vec, dim=-1).unsqueeze(2)*options).sum(-1)
        other = sims.clone()
        other[:, :, fixed[1]] = -torch.inf
        margin = sims[:, :, fixed[1]] - other.amax(-1)
        scores[key] = (margin > 1e-6).float()
    # Stress test with two more sentences expressing the target form.
    # Roll separately inside each split to avoid crossing the boundary.
    foils = [torch.cat((d[:, :DEV].roll(k, 1), d[:, DEV:].roll(k, 1)), 1) for k in (1, 2)]
    shift = c+b-a
    win = scores["shift"].clone()
    for foil in foils:
        win *= (F.cosine_similarity(shift, d, dim=-1) >
                F.cosine_similarity(shift, foil, dim=-1)+1e-6)
    scores["ten_candidates"] = win
    scores["closer"] = (F.cosine_similarity(c+b-a, d, dim=-1) >
                         F.cosine_similarity(c, d, dim=-1)+1e-6).float()
    return scores


def score(x):
    deltas = [x[:, :, 0, t]-x[:, :, 0, s] for s, t in EDGES.values()]
    rng = np.random.default_rng(2026)
    out = []
    for i, (name, (s, t)) in enumerate(EDGES.items()):
        fixed = (6, 2) if i == 7 else (6, 1) if i == 8 else (s, t)
        # Wrong change on identical demonstration content, swapped for the same-B pair.
        wrong = deltas[[2, 3, 4, 1, 5, 6, 0, 8, 7][i]]
        choices = [k for k in range(7) if EDGES[list(EDGES)[k]] != (s, t)]
        random_delta = torch.stack([deltas[rng.choice(choices)][:, rng.integers(DEV)]
                                    for _ in range(x.size(1))], 1)
        out.append(analogy(x, s, t, wrong, fixed, deltas[i][:, :DEV].mean(1, keepdim=True),
                           random_delta))
    return {k: torch.stack([o[k] for o in out], -1).numpy() for k in out[0]}


def label(index):
    return f"{index//2+1}-" + ("mean" if index % 2 else "last")


def summarize(raw, folder):
    dev = raw["shift"][:, :DEV, :7].mean((1, 2))
    best = int(dev.argmax())
    test = {k: v[best, DEV:] for k, v in raw.items()}
    with (folder/"analogy_layers.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer_pool", "dev_shift", *raw])
        for i in range(len(dev)):
            writer.writerow([label(i), dev[i], *[v[i, DEV:, :7].mean() for v in raw.values()]])
    with (folder/"analogy_trials.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_index", "change", *test])
        for j in range(len(test["shift"])):
            for k, name in enumerate(EDGES):
                writer.writerow([j+DEV, name, *[int(v[j, k]) for v in test.values()]])
    idx = np.random.default_rng(42).integers(0, len(test["shift"]), (10000, len(test["shift"])))
    stats = {}
    for key, arr in test.items():
        diff = (test["shift"][:, :7]-arr[:, :7]).mean(1)
        ci = np.quantile(diff[idx].mean(1), [.025, .975]).tolist()
        stats[key] = dict(hits=int(arr[:, :7].sum()), by_change=arr.sum(0).astype(int).tolist(),
                          shift_minus_method_95pct=ci)
    summary = dict(revision=REVISION, selected=label(best), dev=float(dev[best]),
                   pairs=len(test["shift"]), changes=list(EDGES), stats=stats,
                   both_same_B=int(test["shift"][:, 7:].all(1).sum()))
    (folder/"analogy.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    print(summary["selected"], summary["both_same_B"], {k:v["hits"] for k, v in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    vectors, counts = encode(args.model)
    results = score(vectors)
    results["token_counts"] = np.broadcast_to(score(counts)["shift"], results["shift"].shape)
    summarize(results, args.out)
