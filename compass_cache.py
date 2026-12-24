"""Cache CPU features for the compass pilot. Only this stage needs Transformers."""
import argparse

from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DIRECTIONS = ["north", "east", "south", "west"]
STATES = [
    "I am facing {}.", "I face {}.", "I look {}.", "I am pointed {}.",
    "My current heading is {}.", "I start out facing {}.",
    "I am looking {}.", "At the beginning of this trip, I find myself facing {}.",
]
ACTIONS = [
    ["I keep facing the same way.", "I turn right.", "I turn around.", "I turn left."],
    ["I go straight.", "I make a right turn.", "I reverse direction.", "I make a left turn."],
    ["I do not turn.", "I turn to my right.", "I turn back.", "I turn to my left."],
    ["I continue straight ahead.", "I rotate 90 degrees clockwise.",
     "I rotate 180 degrees.", "I rotate 90 degrees counterclockwise."],
    ["I maintain my heading.", "I take a right.", "I make a U-turn.", "I take a left."],
    ["I stay on course.", "I turn a quarter turn right.", "I turn halfway around.",
     "I turn a quarter turn left."],
    ["I keep going straight.", "I swing right.", "I turn about.", "I swing left."],
    ["After a while, I continue in exactly the same direction as before.",
     "After a while, I change my direction by making a turn to the right.",
     "After a while, I change my direction to face the opposite way.",
     "After a while, I change my direction by making a turn to the left."],
]


def prompts():
    for t in (6, 7):
        for d in range(4):
            for a in range(4):
                base = STATES[t].format(DIRECTIONS[d]) + " " + ACTIONS[t][a]
                for b in range(4):
                    yield base + " " + ACTIONS[t][b] + " I am now facing", (d+a+b) % 4, 2
                yield base + " I am now facing", (d+a) % 4, 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", type=Path, default=Path("compass.pt"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    opts = dict(revision=REV) if args.model == MODEL else dict(local_files_only=True)
    tok = AutoTokenizer.from_pretrained(args.model, **opts)
    model = AutoModelForCausalLM.from_pretrained(args.model, use_safetensors=True, **opts).eval()
    tok.pad_token = tok.eos_token
    choices = [tok.encode(" " + d, add_special_tokens=False) for d in DIRECTIONS]
    assert all(len(c) == 1 for c in choices)
    words = model.get_output_embeddings().weight.detach()
    tests = list(prompts())
    texts = [s.format(d) for s in STATES for d in DIRECTIONS] + sum(ACTIONS, [])
    data = {"source": MODEL, "revision": REV, "texts": texts}
    # Fixed random projection of next-token logits, across the full vocabulary.
    projection = torch.randn(len(words), 256, generator=torch.Generator().manual_seed(7))
    projected_head = words.T @ projection / len(words)**.5
    with torch.inference_mode():
        def encode(items, capture=False):
            batch = tok(items, return_tensors="pt", padding=True, add_special_tokens=False)
            out = model.model(**batch, use_cache=False, output_hidden_states=capture)
            h = out.last_hidden_state
            if capture:
                data['middle'] = out.hidden_states[15] * batch.attention_mask.unsqueeze(-1)
            mask = batch.attention_mask
            end = h[torch.arange(len(items)), mask.sum(1)-1]
            return end, (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

        last, mean = encode(texts, capture=True)
        ids = tok(texts, add_special_tokens=False).input_ids
        # A token-count control with no pretrained weights.
        vocab = sorted(set(sum(ids, [])))
        counts = torch.tensor([[row.count(v) for v in vocab] for row in ids]).float()
        data.update(last=last, mean=mean, logits=last @ projected_head, counts=counts,
                    lengths=list(map(len, ids)))
        print("Encoded", len(texts), "phrases", flush=True)
        predictions = []
        for i in range(0, len(tests), 8):
            end, _ = encode([row[0] for row in tests[i:i+8]])
            scores = end @ words[[c[0] for c in choices]].T
            predictions.extend(scores.argmax(1).tolist())
        data["direct"] = [[n, y, p] for (_, y, n), p in zip(tests, predictions)]
    torch.save(data, args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
