# rnn-gradient-reach

How dropout and zoneout change how far gradients reach back in time in LSTM and GRU
networks, and whether that reach, measured early in training, predicts which runs learn
long-range dependencies.

Paper: O. Kholodniak and O. Prokhorov, *Gate Initialisation versus Recurrent Dropout and
Zoneout in Learning Long Dependencies: A Controlled Study of LSTM and GRU Networks on
Synthetic Tasks*, [arXiv:2610.29034](https://arxiv.org/abs/2610.29034), 2026.

Networks are trained with [rust-lstm](https://github.com/SyntaxSpirits/rust-lstm)
0.10.0 ([doi:10.5281/zenodo.23200142](https://doi.org/10.5281/zenodo.23200142)), whose
backpropagation through time is checked against finite differences and PyTorch.

## Design

| Factor | Levels |
|---|---|
| Architecture | one-layer LSTM, GRU; 64 hidden units |
| Gate initialisation | conventional (LSTM forget bias 1), chrono (Tallec & Ollivier, 2018) |
| Regulariser | none; per-step and variational dropout on the recurrent input; dropout on the candidate update; zoneout of the cell, hidden or both states (LSTM only for cell) |
| Rate | 0.25 for dropout, 0.15 for zoneout |
| Task | adding problem (T = 100, 200, 400); recall of a symbol after T zero inputs (T = 30, 45, 250) |
| Seeds | 5 |

Training uses Adam (learning rate 1e-3), batches of 32, joint gradient clipping at 1.0
and a budget of 5000 updates; a run counts as solved when the validation mean squared
error drops below 0.01 (adding) or all eight symbols are recalled (recall). At updates
0, 100, 250, 500, 1000 and 2000 the input gradients of a fixed probe batch are recorded
at every lag, in evaluation mode and averaged over eight mask draws in training mode.

## Follow-up runs

Planned on 2026-10-08, after the main grid, before any of these runs:

- `more_seeds` — seeds 5–19 for the 13 conditions of the main grid with mixed outcomes.
  Confirmatory test of an exploratory main-grid observation: within these conditions,
  the evaluation-mode state-gradient log-slope (lags 1..T/2) at update 100 ranks runs
  that reach the validation criterion above runs that do not (concordance above 0.5,
  pooled over conditions, 95% interval from resampling conditions), whereas the log
  validation loss at update 100 does not. Only seeds 5–19 enter the test.
- `long_budget` — the 32 conventionally initialised conditions below 5/5 at 5000
  updates (all lengths but the longest of each task) rerun with 20 000 updates, to
  separate slow learning from failure within the budget. Descriptive.
- `chrono_mismatch` — unregularised networks with chrono horizon T/4 or 4T instead of
  T, to see how much of the advantage of chrono initialisation depends on knowing the
  task length. Descriptive.

## Follow-up runs after submission

Planned on 2026-11-07, after submission to TMLR and before any of these runs or any
reviews. All use the unregularised conditions at the main-grid lengths, seeds 0–4,
budget 5000 updates and otherwise the main-grid settings.

- `fixed_bias` — every unit gets the median chrono timescale T/2 (LSTM forget and input
  biases log(T/2) and −log(T/2), GRU update bias −log(T/2)), to separate a spread of
  timescales from a suitable common bias. Expected: at least as many runs reach the
  criterion as with conventional initialisation in every condition. Reported as solved
  counts and restricted mean updates beside conventional and chrono initialisation.
- `gru_keep` — GRU with update-gate bias −1, the counterpart of the LSTM forget-gate
  bias of 1. Descriptive.
- `lr_3e-4`, `lr_3e-3` — conventional and chrono initialisation at Adam learning rates
  3e-4 and 3e-3. Expected: at each rate, chrono initialisation reaches the criterion in
  at least as many runs as conventional initialisation in every condition. The learning
  rate is not part of the run key; rerun single runs of these plans with
  `run <key> --lr RATE`.

## PyTorch replication

After the main analysis, the unregularised conditions of the main grid (both architectures and initialisations, all
six task lengths, seeds 0–4) were rerun with PyTorch's own `nn.LSTM` and `nn.GRU` (PyTorch 2.9.1, default weight
initialisation, single precision, independently drawn data; same gate biases, tasks, optimiser, batch, clipping,
budget, validation schedule and criteria). `pytorch_replication/replicate.py` writes `results/pytorch/runs.csv`;
`pytorch_replication/compare.py` sets it against the rust-lstm runs:

```bash
python pytorch_replication/replicate.py results/pytorch --workers 7
python pytorch_replication/compare.py results/main/runs.csv results/pytorch/runs.csv
```

## Reproducing

```bash
cargo run --release -- plan calibrate          # lengths, unregularised networks
cargo run --release -- plan calibrate_long
cargo run --release -- plan main               # 720 runs, about four hours on 8 cores
cargo run --release -- plan more_seeds
cargo run --release -- plan long_budget
cargo run --release -- plan chrono_mismatch
cargo run --release -- run lstm,recall,30,chrono,zoneout_cell,0.15,0,64,5000

uv venv .venv && uv pip install -r analysis/requirements.txt
.venv/bin/python -m analysis results
```

Every run is seeded from its key, so any row of `results/*/runs.csv` can be rerun
exactly. Plans resume where they stopped.

## Verification

Rerunning 63 runs drawn from all six plans with this code (commit 46291dd, rustc 1.99, on
the Apple M1 Pro of the original runs) reproduced their `runs.csv` rows (except `seconds`),
validation histories, probes and gradient curves bit for bit. Eight PyTorch runs rerun with
PyTorch 2.9.1 reproduced their rows in `results/pytorch/runs.csv` (except `seconds`).
The follow-up plans ran at commit f8b79a1, which also changed how gate biases are set;
four main-grid runs rerun at b133e26 (both architectures and initialisations, no
regulariser, dropout and zoneout) reproduced their rows, histories, probes and curves
bit for bit.

`python -m analysis results`, run on the archived results with the pinned
`analysis/requirements.txt`, reproduces the tables in `results/analysis/` byte for byte.
Their SHA-256 checksums:

```
bfc5518ccb946c5b2037c5cd058911886a8e70decd58cddc93caeb06b420f978  chrono_mismatch.csv
ed9077542a32c53ff8b370c7ccd3865e8dbcfc43eddc1a239d1e54ccc8edf6bf  confirmatory_per_condition.csv
5039ba6f5f5425c4d334252631cc59c7f2956aec23f3dc7318574405ece5b3a1  confirmatory_within_condition.csv
0dfaa55fb8e70a41c759a5eb9dcb6147ef60987348c681b2268f21bd79bd0895  fit_quality.csv
e4431b33d495665b3feab595f862e03c4de55efed4e7d803b42f4825c5f85286  hazard.csv
223f609be4be9237aa62b2fb8d00ce21fe2675a6b0a37afab2c4ecfb743306e2  long_budget.csv
9ebbbba69757070f77a19a63fc4f82c91e950d8c13cf6988c65fdc9f3c09a224  more_seeds_solved.csv
a1398270ee07f067b309304ac3a1882b4bc75c8153678dbaaae7993318651d52  outcomes.csv
0fddc67d02abaf2fc98a45749dde63464944119a21a249ecbd1f1312bb0f3e21  prediction.csv
87fae0e4a75de7b62dc6dc8ac729447f789a901ec241f02ff7100bf6b2956145  predictions.csv
e7efa7728e23bd948d98c357359ec229764a52ee1689071dc0d101948a22113c  reach.csv
9dc7ac84b6217d7bfcb46e567632f91b6f0b17418917d0c8d1cf0f5d5e66ece4  regulariser_effects.csv
66a1cc8b02ce718822df5d76a2b32c2cf359353cbd370dfb0f1143d61cc3ea49  task_probes.csv
6bb0c8f1376965b8b33452011b4295457dcf880e55ef9307456fec2a06d48751  within_condition.csv
78c3aa011e23e93c76d160967a6385747fb767435d58dfb71aa65efc8eabd4ef  init_baselines.csv
3fa9bd093019dcaef94f64fa9e0d7605789e3ae52bf14dce528bb9d447630e00  learning_rates.csv
```

## Results layout

`results/<plan>/runs.csv`, `history.csv` and `probes.csv` hold one row per run, per
validation and per probe; `PROVENANCE.txt` in the main and follow-up plans records the code revision,
toolchain and machine. The per-run gradient curves (`results/<plan>/curves/`, about
220 MB) of the six original plans are archived with the summaries at
[doi:10.5281/zenodo.23285386](https://doi.org/10.5281/zenodo.23285386); the curves of the
four follow-up plans are not archived, and no reported result uses them. The analysis reads all
plans in `results/` and writes tables and figures to `results/analysis/`.

## Licence

MIT
