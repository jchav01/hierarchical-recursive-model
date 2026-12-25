# Hierarchical recursive model

[Sentence transformation experiment](ANALOGY.md) tests whether adding
a demonstrated change to a new sentence vector selects the intended result.
No new model is trained.

[Compass pilot](COMPASS.md) explores learned signatures, paraphrases and
repeated prediction with a frozen pretrained model. The original ownership
experiment follows below.

Can a model predict what another model will represent after reading future
text, and does that forecast preserve useful facts?

This CPU experiment trains a tiny token model, freezes it, learns signatures
from its activity and repeats the prediction step at a larger time scale.
It tests whether a linear readout can recover who owns an object even when
the wording changes. **The direct model won the first experiment.**

[Architecture and training procedure](ARCHITECTURE.md) · [Code](experiment.py) · [Tests](test_experiment.py) · [Raw results](results/)

## Run locally

Use Python 3.11–3.13 in a virtual environment. Tested with Python 3.13
and CPU PyTorch 2.16. No dataset downloads, API keys or GPU required.
After activating the environment, run

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

The default writes run.json. For a smoke test use --steps 5.
To repeat the other runs, use

```sh
python experiment.py --mode last --out last.json
python experiment.py --mode residual --out residual.json
python experiment.py --mode ordered --out ordered.json
python experiment.py --mode ordered --seed 19 --out ordered-19.json
```

## First results

After eight reports, the models forecast the next two. Each object recurs
every six reports. Scores below use 512 held-out ownership assignments per
run. Chance owner accuracy is 25%. Lower token loss is better.

| Seed 7 | Owner +1 | Owner +2 | Token loss |
|---|---:|---:|---:|
| Blank | 27.7% | 26.4% | 1.346 |
| Short reader | 27.5% | 22.7% | 1.286 |
| Level 2 learned | 23.2% | 25.2% | 1.119 |
| Level 3 learned | 26.6% | 26.4% | 0.988 |
| Level 3 last | 26.8% | 26.4% | 1.314 |
| Level 3 residual | 24.4% | 26.8% | 0.990 |
| Level 3 ordered | 28.5% | 31.4% | 0.991 |
| Direct, same eight reports | 100% | 100% | 0.529 |

The ordered variant was exploratory, prompted by the first results.
With seed 19 it scored 23.4% and 25.6%, while the direct model again
scored 100% on both. Changing the seed also changes the assignment split.
These runs give no evidence of a reliable ownership advantage.

**Why measure both?** A model can anticipate sentence structure and
which object comes next while losing the owner. Better token scores can
therefore coexist with chance performance on the fact we care about.

This is a fixed-depth, fixed-boundary memory experiment on synthetic
language. Compute budgets differ. It does not establish a general result
about semantic understanding or the viability of other hierarchies.

## Related work

[Temporal-Difference Networks](https://papers.nips.cc/paper_files/paper/2004/hash/9d28de8ff9bb6a3fa41fddfdc28f3bc1-Abstract.html)
connect predictions across time.
[Hierarchical CPC](https://arxiv.org/abs/2206.02211) investigates stacked
predictive representations and segmentation in speech.
[Large Concept Models](https://arxiv.org/abs/2412.08821) predict sentence
representations. This repository explores a related experimental question
without claiming priority.
