# Compass pilot

Can a learned vector serve as a reusable unit across different wordings?
The task supplies a known transformation so that we can check the answer
independently. The coordinates of the vectors have no assigned interpretation.
The four directions and the four turns are human choices. This study tests
a prerequisite for the larger hypothesis. It cannot demonstrate spontaneous
discovery of meaningful units.

## Reproduce

Use Python 3.11–3.13 in a virtual environment. The first command after
installation fetches the pinned [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
checkpoint, approximately 269 MB. The cache and weights stay local.

```sh
python -m pip install -r requirements-compass.txt
python compass_cache.py
python compass.py
python -m unittest -v
```

For offline extraction pass --model with a local copy of the exact revision
listed in compass_cache.py. Use only a trusted cache. The default second
command after extraction writes compass.json. See [recorded runs](results/compass.json).
The original ownership experiment remains independent of this pilot.

## Design

For each of four starting headings and four actions, write six training
phrases and two held-out versions, one short and one longer. A training
pair combines a heading with an action. All 16 underlying transitions occur
during training. A compass supplies the correct endpoint. For example,
north followed by a left turn yields west.

1. Extract each phrase independently with the frozen base model. The
   second stage never sees the completed route as input.
2. Learn one shared function mapping a phrase to 8 or 32 numbers. Learn
   a second function forecasting a vector from the start and turn vectors.
   Use cosine similarity times 10 against four learned canonical heading
   vectors. Cross-entropy rewards the correct one. The alternatives supply
   pressure to distinguish headings, with no guarantee of successful learning.
3. At evaluation, use the same held-out wording family for start and actions.
   For two turns, feed the selected canonical heading back into the predictor.
   It receives no intermediate answer. This explicitly programmed loop
   tests repeated application of the learned step.
4. Compare with token counts using the same supervised architecture. Also
   ask the original model directly by ranking four single-token completions
   of "I am now facing". That model received no task-specific training.
   Token counts use a vocabulary enumerated over all phrases, including
   unlabeled test words. No frequency or target is estimated from test data.

## Measures and controls

The JSON contains three initializations (7, 19, 41), 300 AdamW steps each,
with 96 samples per update. Each checkpoint records training accuracy,
short and long [one-turn, two-turn] accuracy, and [state, action] nearest
canonical paraphrase retrieval. Retrieval is measured on the frozen inputs
and at steps 0, 50, 150 and 300. For token-level states the frozen
retrieval reference pools by summation before cosine similarity.
There are 16 one-turn and 64 two-turn cases per test family. Reusing the
same templates across seeds measures optimization variability only.

- **Counts** uses token frequencies without model weights.
- **Last** and **mean** use the final layer at the last position or averaged
  across real tokens.
- **Logits** uses a fixed random projection of 49,152 next-token scores
  down to 256 coordinates, without subtracting a previous context.
- **Middle** learns a weight for each normalized token at layer 15.
  **Centered** additionally removes the mean training-token vector.
  Both pooling variants were added after seeing earlier scores.

Short and long wordings differ in vocabulary as well as length. A difference
between them cannot be attributed to length alone. The direction task also
admits simple lexical shortcuts. Compute and parameter counts vary across
inputs. Use new templates for confirmation before scaling, especially pairs
with the same words but reversed roles. To examine organization, use
noncommuting actions, since compass rotations alone commute.

## Initial results

Mean accuracy across the three seeds, in percent. Chance is 25%.
Each pair gives one turn followed by two turns.

| Input | Width | Short | Longer |
|---|---:|---:|---:|
| Direct base model | — | 18.8 / 28.1 | 25.0 / 23.4 |
| Counts | 8 | 58.3 / 48.4 | 43.8 / 34.9 |
| Counts | 32 | 87.5 / 82.3 | 43.8 / 37.0 |
| Last | 8 | 29.2 / 26.0 | 25.0 / 25.5 |
| Last | 32 | 25.0 / 25.0 | 25.0 / 22.9 |
| Mean | 8 | 41.7 / 37.5 | 31.3 / 27.6 |
| Mean | 32 | 33.3 / 28.1 | 29.2 / 26.6 |
| Logits | 8 | 22.9 / 25.0 | 27.1 / 25.5 |
| Logits | 32 | 27.1 / 27.6 | 22.9 / 25.0 |
| Middle | 8 | 25.0 / 25.0 | 25.0 / 25.0 |
| Middle | 32 | 25.0 / 25.0 | 25.0 / 25.0 |
| Centered | 8 | 35.4 / 33.3 | 33.3 / 33.3 |
| Centered | 32 | 25.0 / 25.0 | 25.0 / 25.0 |

Token counts led on these templates. Several neural features failed to
fit even the training pairs. The pilot gives no reason to increase model
size yet. First test on role reversals and confirm that the optimizer can
fit the training task for each feature family.
