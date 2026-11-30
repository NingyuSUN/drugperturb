# Limits of the DrugPerturb benchmarks

## What a held-out result measures

Each prediction concerns a compound in a specified experimental context. Cells
measure expression within wells or samples. Matched vehicles, biological replicates
and neural-network seeds each account for a different source of variation.
The paired bootstrap resamples whole chemical structure groups. The intervals
condition on the chosen split and fitted models. Compounds can retain chemical
similarity across scaffolds, and shared controls can induce dependence.
[Data card](DATA_CARD.md) · [Cell-level data card](DATA_CARD_V3_V6.md)

v1/v2 models receive chemical structure alone. The later cell-level models also
receive context and dose. A vehicle-anchored baseline has access to the matched
vehicle measurement. The Tahoe plate-anchored mean additionally uses training
compounds measured on the same plate. Its performance leaves open the prospective
case of a new plate with no training compounds alongside the test compounds.
[Cross-version synthesis](../reports/synthesis.md)

## Where the endpoints apply

| Version | Interpretation and exclusions |
|---|---|
| v1 · sci-Plex3 A549 | 171 standardized parents qualified from 188 treatment labels. On 26 test compounds, replacing the matched vehicle with the mean of two separately normalized vehicles changed the ranking. All five biological sets failed the gene-coverage threshold, precluding pathway-recovery claims. [v1 report](../reports/v1/report.md) |
| v2 · transfer within sci-Plex3 | Zero change had the lowest mean error in all five conditions. The five-set predictor used a separately fitted Ridge head and a different error metric. The MCF7 10 µM cohort fell below the count gate and has descriptive results only. Exact-condition LINCS coverage was 0/26 test compounds. [v2 report](../reports/v2/report.md) |
| v3 · context-aware models | Six previously unscored contexts defined the confirmatory comparison. Per-context models received target-context training compounds. The diagnosis that chemCPA collapsed towards zero change used training and validation data. [v3 report](../reports/v3/report.md) |
| v4 · OP3 | Three donors contributed PBMCs. Of 35 test compounds, 33 qualified in T cells, 28 in B cells and 26 in myeloid cells. NK cells fell below the gate. A descriptor-scaling defect affected the selected arm. Correcting it after test outcomes had been seen changed arm selection. The original and corrected comparisons are both retained. [Prespecified test](../reports/v4/report.md) · [Post hoc correction](../reports/v4_corrected/report.md) |
| v5 · Tahoe-100M | The selected arm beat zero change. Its pooled advantage over the unanchored baselines was concentrated in SW 1088, where vehicle samples were small. The plate-anchored mean had the lowest error in all 30 contexts. [v5 report](../reports/v5/report.md) |
| v6 · further Tahoe lines | v6 reused the v5 compound split on ten different cell lines. Three contexts from CVCL_1577 had no responders after the cell split, leaving 27 of 30 contexts. The responder analysis covered 1,323 of 2,417 eligible compound–context pairs and resampled the 76 scaffold groups with responders. [v6 report](../reports/v6/report.md) |

v6 scores direction on each pair's own top 50 differentially expressed genes.
One half of the cells selects those genes and determines responder status. The
disjoint half supplies the reference directions. This reduces the number of cells
available for each measurement. A predicted zero receives half credit. High
direction accuracy therefore answers a question conditional on the selected
genes. Every method's overlap with those genes was at most 0.13 by Jaccard index.
The split-measurement agreement of 0.8232 was measured on validation data.
[Endpoint design](V6_DESIGN_NOTE.md) · [v6 diagnostics and results](../reports/v6/report.md)

The experiments cover the measured transcriptional responses in sci-Plex3, OP3 and
Tahoe-100M. These public datasets were new to the project at the points identified
in the version reports. The results are specific to the tested implementations,
training budgets, controls and endpoints. Drug efficacy, toxicity, target
engagement and clinical benefit require other evidence. [Model cards for v1](MODEL_CARD.md)
and [v3–v6](MODEL_CARD_V3_V6.md)

## Reproducibility and failed checks

- **v1 retraining.** Two runs in the same fixed container matched all 24 prediction
  arrays. Across the primary CPU and container hosts, 16/24 met the prespecified
  numerical tolerance of 1e-6. All eight GNN arrays failed it. Inference using
  saved primary GNN weights passed all eight comparisons. [Execution evidence](EXECUTION_EVIDENCE.md)
- **v2 replay.** Public prediction archives and verified extracted counts reproduced
  all six scientific output files. This replay starts after count extraction and
  model fitting. [Public replay receipt](../receipts/v2_public_replay.json)
- **Compute and provenance.** v1 training ran on CPU and v3–v6 cell-level fits ran
  on Kaggle T4 GPUs. The AWS configuration is an unexecuted deployment recipe.
  Historical source identifiers refer to pre-publication snapshots. Original and
  public-copy hashes are recorded separately. [GPU run records](../receipts/v6/kaggle_runs.md) · [Publication provenance](PUBLICATION_PROVENANCE.md)
- **Validation scope.** Synthetic fixtures check software behavior. Workflow
  replay checks computational agreement on the same public data. Independent
  biological or clinical validation requires a separate study. [Reproducibility guide](REPRODUCIBILITY.md)
