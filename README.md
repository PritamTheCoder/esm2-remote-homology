# Reading Past the Spelling

By **Pritam Thapa** · [MIT License](LICENSE)

**Does a protein language model recognize that two proteins do the same
biological job even when their sequences barely resemble each other?**

Six Pfam protein families (300 sequences, sampled across widely different
organisms) are compared two ways — classic sequence identity vs. ESM-2
embedding cosine similarity — to test whether ESM-2 still tracks shared
function once raw sequence identity has dropped too low for plain sequence
comparison to help. For the full write-up (methodology discussion, every
figure, and the reasoning behind each result) see [ARTICLE.md](ARTICLE.md).
This file covers how to reproduce the experiment and a short summary of what
was found.

## Reproducing this

Requires an NVIDIA GPU (tested on an RTX 4090) and Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt
.venv/bin/python3 run_all.py
```

`run_all.py` runs the pipeline end to end: fetches sequences from UniProt,
computes both similarity matrices, evaluates the three metrics, and
generates every figure. Each stage caches its output (`data/proteins.csv`,
the `.npy` matrices) and skips itself on rerun if that output already
exists — delete a specific cached file to force just that stage to redo its
work. A clean run takes about 70 seconds on an RTX 4090; the optional layer
sweep below adds about 12 more.

```bash
.venv/bin/python3 layer_comparison.py   # optional: repeats the two headline
                                         # metrics at 4 different ESM-2 layers
```

## Repository layout

| File | Role |
|---|---|
| `config.py` | Every family, threshold, path, and setting — the single source of truth |
| `fetch_data.py` | Pulls and taxonomically samples sequences from UniProt → `data/proteins.csv` |
| `compute_similarities.py` | BLOSUM62 identity + ESM-2 embeddings/cosine similarity |
| `evaluate.py` | The three metrics → `results/metrics.json` |
| `make_figures.py` | The headline scatter plot, supplementary figures, and `highlights.md` |
| `sequence_view.py` | Renders one example alignment as a coiled sequence figure |
| `layer_comparison.py` | Optional: repeats the metrics across four ESM-2 layers |
| `run_all.py` | Runs the four core stages in order |

## What was found

| Metric | Sequence identity | ESM-2 cosine |
|---|---:|---:|
| Precision@5 (chance ≈ 0.16) | 0.48 | **0.98** |
| Recovery@10 (19 remote pairs, <20% identity) | 0/19 | 0/19 |
| Median cosine below 20% identity, same- vs. different-family | — | 0.949 vs. 0.897 (p ≈ 3.2×10⁻⁸) |

![Identity vs. ESM-2 cosine similarity, colored by shared family](assets/scatter_identity_vs_esm.png)

ESM-2's nearest neighbors are almost always correct on family (0.98 vs. 0.48
for raw identity), and below 20% identity — where sequence comparison has
nothing left to go on — same-family cosine similarity is still
significantly higher than different-family cosine similarity. That part of
the hypothesis held decisively.

The literal recovery@10 test came back 0/19 for *both* methods, which looks
like a null result but isn't one: with 50 proteins per family, each protein
has 49 same-family competitors, and a fixed top-10 cutoff turns out to be
the wrong ruler at that scale. Looking at rank directly, sequence identity
buries every remote pair's true partner near dead last (295th–299th of 299),
while ESM-2 moves the same partner to 16th–248th — a real, large jump that a
fixed top-10 line is just too strict to register for most pairs.

`ARTICLE.md` walks through this in full, including why only one of the six
families (Globin) produced any remote pairs at all, and a traced,
UniProt-confirmed mechanism behind the false positives.

## Known limitations

- Family labels come from a single Pfam domain match, not full structural confirmation.
- 300 sequences across 6 families is a small, illustrative sample, not a comprehensive benchmark.
- Length filtering (80–450 residues) reduces multi-domain proteins but doesn't eliminate them.
- Recall@k with a fixed k is not comparable across differently-sized family samples.
- The remote-pair evidence is concentrated in one family (Globin) — see `ARTICLE.md` for why.

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Pritam Thapa.
