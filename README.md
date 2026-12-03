<p align="center">
  <img src="docs/assets/hero-overview.svg" width="100%" alt="DrugPerturb predicts gene response directions for held-out drugs. On Tahoe-100M v6 responders, residual chemCPA scored 0.8135 vs 0.8125 for the plate mean macro-averaged across the 27 qualifying contexts (0.8226 vs 0.8217 key-weighted across all 1,323 responder keys). The paired 27-context gain was +0.0010 (95% CI −0.0007 to +0.0039)." />
</p>

<p align="center">
  <a href="https://github.com/NingyuSUN/drugperturb/actions/workflows/ci.yml">
    <img alt="CPU tests and synthetic workflow" src="https://img.shields.io/github/actions/workflow/status/NingyuSUN/drugperturb/ci.yml?style=flat-square&amp;label=CPU%20CI&amp;color=197A56&amp;labelColor=03522D" /></a>
  <a href="locks/python-cpu.txt">
    <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="LICENSE">
    <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <br />
  <a href="reports/synthesis.zh-CN.md" lang="zh-CN">中文研究综述</a>
</p>

DrugPerturb sealed predictions before scoring held-out compounds across six prespecified
benchmarks on sci-Plex3, OP3 and Tahoe-100M.
On the final Tahoe-100M test, residual chemCPA beat zero change on response direction,
but its advantage over the **plate-anchored training mean** was uncertain.

## Key Findings

Each row gives the model's score minus the named comparator's score, with a paired
95% interval. Lower RMSE is better in v1–v5. Higher direction accuracy is better in v6.

| Test | Model and comparator | Difference [95% interval] |
|---|---|---:|
| [v1 · sci-Plex3 A549](reports/v1/report.md) | Molecular GNN vs fingerprint Ridge | −0.0286 [−0.0680, +0.0087] |
| [v2 · A549 to MCF7](reports/v2/report.md) | Frozen GNN vs Ridge at 24 h and 1 µM | +0.046539 [+0.002349, +0.104793] |
| [v3 · six new sci-Plex3 contexts](reports/v3/report.md) | chemCPA vs per-context Ridge | +0.057 [+0.038, +0.074] |
| v3 · same six contexts | biolord vs per-context Ridge | +0.052 [+0.031, +0.072] |
| [v4 · OP3 human PBMCs](reports/v4/report.md) | Negative binomial chemCPA vs per-context mean | +0.183 [+0.009, +0.544] |
| [v5 · Tahoe-100M](reports/v5/report.md) | Pseudobulk chemCPA vs vehicle-anchored mean | −0.0047 [−0.0104, +0.0011] |
| [v6 · ten further Tahoe lines](reports/v6/report.md) | Residual chemCPA vs plate-anchored mean | **+0.0010 [−0.0007, +0.0039]** |

The v6 primary endpoint required chemCPA to beat **both** the plate mean and anchored
Ridge. Only the Ridge comparison cleared zero (+0.0280 [+0.0214, +0.0361]).
On the secondary magnitude endpoint, chemCPA had slightly lower restricted RMSE than
the plate mean (−0.0020 [−0.0049, −0.0002]). [v6 results](reports/v6/report.md)

## 30-Second Quickstart

Open the [cross-version synthesis](reports/synthesis.md) to inspect the results
without installing anything. To run the CPU tests from the repository root, start
with Python 3.12.14 and use the pinned environment.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r locks/python-cpu.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pip check
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The tests exercise synthetic fixtures and check reported numbers against committed
results. The workflow guide covers public data acquisition, the Nextflow run and
replaying saved predictions. [Reproduction guide](docs/REPRODUCIBILITY.md)

## Benchmark Design

- **Hold out chemistry.** Standardize molecular parents and keep whole scaffold groups
  together. In v1 the test set contains 26 compounds in 24 structure groups.
- **Fit on training compounds.** Select genes and fit response transforms on training
  data. Score predictions against the measured expression changes.
- **Give baselines the same information.** Alongside fingerprints, a molecular GNN,
  chemCPA and biolord, test zero change, Ridge and means conditioned on the available
  cell, vehicle or plate context. The plate mean uses training compounds on the same plate.
- **Separate gene selection from scoring.** In v6, one half of each compound–context
  pair's cells selects its top 50 genes and determines responder status. The other half
  supplies the measured directions. Zero change scores 0.5000 by construction.

Of 2,417 eligible v6 compound–context pairs, 1,323 were responders. The primary
estimate pools 27 qualifying contexts across nine cell lines and three doses.
The bootstrap resamples chemical scaffold groups. [Denominators and gates](reports/v6/report.md)

Identifying which genes respond remains difficult. The overlap between each method's
predicted top 50 genes and the measured top 50 was at most 0.13 by Jaccard index.
[Gene overlap and responder results](reports/v6/report.md)

## Documentation & Artifacts

| Inspect | Evidence |
|---|---|
| Six protocols and results | [Cross-version synthesis](reports/synthesis.md) · [中文综述](reports/synthesis.zh-CN.md) · [Protocols](configs) |
| Data provenance and exclusions | [sci-Plex3 data card](docs/DATA_CARD.md) · [v3–v6 data card](docs/DATA_CARD_V3_V6.md) · [v1 split manifest](manifests/split_manifest.tsv) |
| Models and training | [Structure models](docs/MODEL_CARD.md) · [Cell-level models](docs/MODEL_CARD_V3_V6.md) |
| OP3 descriptor-scaling issue | [Prespecified result](reports/v4/report.md) · [Post hoc corrected analysis](reports/v4_corrected/report.md) |
| Tahoe evaluation artifacts | [v5 tables](reports/v5/evaluation) · [v6 tables](reports/v6/evaluation) · [v6 run and seal records](receipts/v6/kaggle_runs.md) |
| Reproduction and replay | [v1 execution evidence](docs/EXECUTION_EVIDENCE.md) · [v2 public replay](docs/V2_REPRODUCIBILITY.md) · [Publication provenance](docs/PUBLICATION_PROVENANCE.md) |
| Interpretation | [Limitations, failed checks and scope](docs/LIMITATIONS.md) |
