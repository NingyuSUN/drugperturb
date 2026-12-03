# Corrected OP3 analysis: Kaggle runs

The kernel and the code dataset are private, under `<kaggle-account>`. The code dataset `drugperturb-v4c-code` is new and separate from `drugperturb-v4-code`, so every v4 kernel keeps its code version. The kernel ran on 2026-10-21.

| Kernel | Version | Hardware | Code archive SHA256 (dataset version) | Repository commit | Inputs | Outcome |
|---|---|---|---|---|---|---|
| dp-v4c-fit-op3 | 1 | T4 ×2 | bb9eb191… (v1) | a9950ee | dp-v4-op3-prepare | complete; 12 fits, 1 h 52 min; no non-finite evaluation |

## Commands

The commands ran from a clean checkout with Kaggle CLI 2.2.4. The archive holds the 419 files that git tracks at a9950ee; no data, models or outputs are included.

```
KAGGLE_BUILD_ROOT=<build-root> python kaggle/push.py code --dataset drugperturb-v4c-code
KAGGLE_BUILD_ROOT=<build-root> python kaggle/push.py kernel v4c-fit-op3
```

The first `datasets create`, run from a deep build path, failed before any upload because the Kaggle CLI rejected its upload cache filename length. Passing a short `KAGGLE_BUILD_ROOT` avoids this; the v4 pushes used the same setting.

## Run

- **Timing.** The kernel was pushed at 01:06 UTC and wrote its receipt at 02:58 UTC. It was complete by 03:02 UTC.
- **Code and tests.** The receipt ([k3_v4c_op3.json](op3/k3_v4c_op3.json)) records the code-archive SHA256 bb9eb191…, which equals the archive that was pushed. The in-kernel tests (`tests/test_v4_cellmodels.py`, `test_v4_core.py`, `test_v3_core.py` and `test_descriptor_scaling.py`) passed: 31 tests.
- **Fits.** All 12 fits stopped by patience, between 10 and 24 minutes each and 219 fit-minutes in total. None had a non-finite validation evaluation. Every fit record has `descriptor_columns: 168`, `analysis: v4_corrected_posthoc`, `test_outcomes_loaded: false` and `engineering_smoke: false`.
- **Committed outputs.** The fit records and histories are in [op3/fits](op3/fits), and the seals and the validation-only selection in [op3/sealed](op3/sealed).
- **Not committed.** The prediction archives and logs stay out of Git, under the repository's rule on large outputs. Downloaded kernel outputs (`kaggle kernels output <kaggle-account>/dp-v4c-fit-op3`) stay outside Git (`<local-output>/v4cfit`); the seals hash the archives.
