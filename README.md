<h1 align="center">
  <img src="docs/assets/hero-overview.svg" width="100%"
       alt="DrugPerturb predicts transcriptional response directions for held-out drugs. Across six prespecified benchmarks on sci-Plex3, OP3, and Tahoe-100M, structure models met zero of six primary endpoints against chemistry-free context or plate baselines; on Tahoe-100M v6 responders, residual chemCPA scored 0.8135 vs 0.8125 for the plate-anchored mean (+0.0010, 95% CI -0.0007 to +0.0039)." />
</h1>

<p align="center">
  <a href="https://github.com/NingyuSUN/drugperturb/actions/workflows/ci.yml"><img alt="CPU tests and synthetic workflow" src="https://img.shields.io/github/actions/workflow/status/NingyuSUN/drugperturb/ci.yml?style=flat-square&amp;label=CPU%20CI&amp;color=197A56&amp;labelColor=03522D" /></a>
  <a href="receipts/publication_integrity.json"><img alt="SHA-256 sealed receipts" src="https://img.shields.io/badge/receipts-SHA--256%20sealed-03522D?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="locks/python-cpu.txt"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-197A56?style=flat-square&amp;labelColor=03522D" /></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-197A56?style=flat-square&amp;labelColor=03522D" /></a>
</p>

<p align="center"><a href="reports/synthesis.md"><strong>Cross-Version Synthesis (v1–v6)</strong></a> · <a href="reports/synthesis.zh-CN.md" lang="zh-CN">中文研究综述</a> · <a href="reports/v6/report.md">v6 Tahoe-100M Report</a></p>

**DrugPerturb** is a cryptographically sealed single-cell perturbation benchmark across **sci-Plex3**, **OP3**, and **Tahoe-100M** evaluating whether chemical-structure models (`MolecularGNN`, `chemCPA`, `biolord`) beat chemistry-free context and plate baselines on held-out Bemis–Murcko scaffolds. Across **six prespecified versions, all six primary endpoints returned null**—systematically ruling out neural/graph class (`v1`), cross-line transport (`v2`), model capacity (`v3`), latent drug-term collapse (`v4`), 100M-cell scale (`v5`), and zero-change RMSE bias (`v6`). On the final `v6` split-cell responder test (`27` qualifying contexts across nine new cell lines and `1,323` responder keys), residual `chemCPA` beat chance (`0.8135` vs `0.5000`) and anchored Ridge (`+0.0280 [+0.0214, +0.0361]`), yet matched the **same-plate training mean** (`0.8125`; paired gain **`+0.0010 [−0.0007, +0.0039]`**).

## Headline Findings · Six Prespecified Tests, Six Primary Nulls

Each row gives the structure model minus its prespecified comparator with a paired 95% scaffold-group interval (`↑` higher accuracy better in `v6`; `↓` lower RMSE better in `v1–v5`):

| Benchmark &amp; cohort | Confound / hypothesis ruled out | Primary contrast [95% interval] |
|---|---|---:|
| **[v6 · Tahoe-100M](reports/v6/report.md)** (`10` new lines, `1,323` responder keys, `↑` dir. acc.) | Zero-change RMSE bias (`B0 = 0.5000` by construction) | Residual `chemCPA` vs plate mean: **`+0.0010 [−0.0007, +0.0039]`** |
| **[v5 · Tahoe-100M](reports/v5/report.md)** (`84` drugs / `77` scaffolds, `2,464` pairs, `↓` RMSE) | Dataset scale (`100M` cells + vehicle/plate anchors) | Pseudobulk `chemCPA` vs vehicle mean: **`−0.0047 [−0.0104, +0.0011]`** |
| **[v4 · OP3 PBMCs &amp; sci-Plex3](reports/v4/report.md)** (`35` drugs, `3` donors, `↓` RMSE) | Latent drug-term collapse (NB &amp; counterfactual losses) | NB `chemCPA` vs context mean: **`+0.183 [+0.009, +0.544]`** |
| **[v3 · sci-Plex3](reports/v3/report.md)** (`6` unseen cell-line × dose contexts, `↓` RMSE) | Model capacity (`chemCPA` &amp; `biolord` vs matched Ridge) | `chemCPA` **`+0.057 [+0.038, +0.074]`** · `biolord` **`+0.052 [+0.031, +0.072]`** |
| **[v2 · sci-Plex3 A549 to MCF7](reports/v2/report.md)** (`24 h`, `1 µM` + `4` conditions, `↓` RMSE) | Zero-context cross-line transport (frozen `v1` splits) | Frozen `MolecularGNN` vs Ridge: **`+0.046539 [+0.002349, +0.104793]`** |
| **[v1 · sci-Plex3 A549](reports/v1/report.md)** (`26` drugs in `24` scaffold groups, `↓` RMSE) | Neural/bond-graph model class over fingerprint baselines | `MolecularGNN` vs fingerprint Ridge: **`−0.0286 [−0.0680, +0.0087]`** |

On `v5`, the chemistry-free **plate-anchored training mean** beat the vehicle-anchored mean in all `30` contexts (`−0.0428 [−0.0472, −0.0386]`), making the plate mean `v6`'s primary comparator.
On `v6`'s secondary magnitude endpoint, residual `chemCPA` achieved slightly lower restricted RMSE than the plate mean (`−0.0020 [−0.0049, −0.0002]`), while predicted vs measured top-50 DE gene overlap remained `≤0.13` Jaccard across all methods ([cross-version synthesis](reports/synthesis.md) · [v6 denominators](reports/v6/report.md) · [limitations](docs/LIMITATIONS.md)).

<details>
<summary>View cross-context transfer contrast intervals (v2 MCF7 and secondary conditions)</summary>

![Paired scaffold-group contrast intervals for cross-line and cross-dose transfer on sci-Plex3](reports/v2/figures/contrast_intervals.png)

</details>

## 30-Second Quickstart

Inspect the full six-study arc without installing anything in [reports/synthesis.md](reports/synthesis.md), or run the pinned Python 3.12 CPU test &amp; receipt-verification suite from the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r locks/python-cpu.txt
.venv/bin/python -m pip install -q --no-deps -e .
.venv/bin/python -m pip check
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Expected stdout verification (exercises synthetic `v1–v6` pipelines, tamper rejection, interval-to-receipt bindings, and SHA-256 tree integrity):

```text
No broken requirements found.
493 passed, 10 skipped
```

<details>
<summary>Run the isolated synthetic Nextflow / snapshot software smoke and public replays</summary>

```bash
PYTHONPATH=src .venv/bin/python scripts/smoke_pipeline.py --mode test --source-root . --snapshot work/smoke_snapshot
PYTHONPATH=src .venv/bin/python scripts/smoke_pipeline.py --verify-output work/smoke_snapshot
```

```text
{
  "status": "complete",
  "mode": "test",
  "synthetic": true,
  "scope": "Synthetic software validation only"
}
All output hashes verified
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [docs/V2_REPRODUCIBILITY.md](docs/V2_REPRODUCIBILITY.md) for public data acquisition, Nextflow execution (`nextflow run main.nf -profile test`), and saved-prediction replay.

</details>

## How DrugPerturb Prevents Leakage

| Stage | Module / Artifact | Leak-Free &amp; Matched-Baseline Guarantee |
|---|---|---|
| **1. Murcko Scaffold Lock** | [`src/drugperturb/chemistry.py`](src/drugperturb/chemistry.py) · [`manifests/split_manifest.tsv`](manifests/split_manifest.tsv) | Standardizes parent structures and assigns whole Bemis–Murcko scaffold groups together across train, validation, and test (`24` test groups in `v1`; `77` in `v5`). |
| **2. Same-Plate `B1p` Anchor** | [`src/drugperturb/v6/prepare.py`](src/drugperturb/v6/prepare.py) · [`scripts/v6_baselines.py`](scripts/v6_baselines.py) | Equips non-chemistry baselines with identical cell, vehicle, and plate context (`B1p` leave-one-out training mean on the same plate, with `B1a` fallback on `<5`-compound plates). |
| **3. 50/50 Split-Cell Endpoint** | [`src/drugperturb/v6/endpoint.py`](src/drugperturb/v6/endpoint.py) | Half of each compound–context key's cells selects its top-50 DE genes and responder gate (`1,323/2,417` keys); the disjoint half scores direction so `B0` scores `0.5000` by construction. |
| **4. Pre-Test SHA-256 Seal** | [`scripts/v6_seal.py`](scripts/v6_seal.py) · [`receipts/publication_integrity.json`](receipts/publication_integrity.json) | Averages validation-selected checkpoints and seals test predictions (`test_outcomes_loaded=false`) before [`scripts/v6_evaluate.py`](scripts/v6_evaluate.py) computes scaffold-bootstrap intervals. |

## Documentation &amp; Artifacts

| Resource | Entry point |
|---|---|
| Six-study protocols &amp; synthesis | [Cross-version synthesis](reports/synthesis.md) · [中文研究综述](reports/synthesis.zh-CN.md) · [Prespecified YAML protocols](configs) |
| Per-version reports &amp; audits | [v1](reports/v1/report.md) · [v2](reports/v2/report.md) · [v3](reports/v3/report.md) · [v4](reports/v4/report.md) ([corrected](reports/v4_corrected/report.md)) · [v5](reports/v5/report.md) ([tables](reports/v5/evaluation)) · [v6](reports/v6/report.md) ([tables](reports/v6/evaluation) · [Kaggle seals](receipts/v6/kaggle_runs.md)) |
| Data &amp; model cards | [sci-Plex3 data card](docs/DATA_CARD.md) · [v3–v6 data card](docs/DATA_CARD_V3_V6.md) · [Structure models](docs/MODEL_CARD.md) · [Cell-level models](docs/MODEL_CARD_V3_V6.md) |
| Reproducibility &amp; provenance | [Reproduction guide](docs/REPRODUCIBILITY.md) · [v1 execution evidence](docs/EXECUTION_EVIDENCE.md) · [v2 replay](docs/V2_REPRODUCIBILITY.md) · [Publication provenance](docs/PUBLICATION_PROVENANCE.md) · [Limitations](docs/LIMITATIONS.md) |

## Scope &amp; License

Retrospective computational perturbation benchmark only; negative findings apply to the tested models, representations, and assay designs ([limitations](docs/LIMITATIONS.md)). Code and documentation are released under the [MIT License](LICENSE).
