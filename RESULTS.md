# Results

Everything FlashGNM measured: what got faster, which experiments we ran, and what they
showed. Each number comes from a committed result file, linked in the tables. All runs used
a single NVIDIA H100 80GB on Modal, with torch 2.8, triton 3.4 and CUDA 12.8.

**Where the files are.** The engineering benchmarks (`results/26-11-21_1*`) and
`results/landscape_griffa_full/` are on `main`. The science runs (H3 to H9) are on the
branch **`worktree-analysis-h3-h7`**, which hasn't been merged yet. Its own summary is
`results/FINDINGS.md`. Paths marked † below are on that branch:
`git show worktree-analysis-h3-h7:<path>`. Per-subject landscape arrays are on the Modal
volume `flashgnm-landscapes`, not in git.

Hypothesis labels (H1 to H9) follow `SPEC.md` §9.

---

## TL;DR

- **Simulation throughput is ~24,900× the GNM toolbox** at 1,000 regions: 2,217 vs 0.089
  sims/s (B = 1,024, T = 10,785). Memory is 3.2 MB per simulation instead of 49 MB.
- **Fitting one subject** (a 51 × 51 grid with 20 repeats, 52,020 networks) at n = 1,000 takes
  **76 s including evaluation**. The toolbox would take ~6.8 days (extrapolated). For the
  70-subject cohort, that's **1.5 h instead of ~1.3 years**, about 7,400× end to end.
- **Science** (70 subjects, 5 resolutions, all with replicated grids):
  - Subjects with identical true parameters reproduce the cross-subject η–γ correlation
    (+0.90 at n = 68). At n ≤ 219, nothing in the fitted optima separates real individuals
    from estimation noise. Only at n = 1,000 do real subjects spread more than that null.
  - At its optimum, the classic homophily model places edges **at chance** in every distance
    bin and at every resolution. Long-range wiring is still predictable: the leave-one-out
    consensus of the other subjects beats chance by 30 to 125× at n = 1,000.
  - Single-run searches pick a lucky simulation. Oldham et al.'s Voronoi search reports fits
    0.02 to 0.14 better than its optimum delivers on fresh networks, and it does worse than
    a replicated grid for 51 to 64 of 70 subjects.
  - Which rule form fits best (additive vs multiplicative) depends on resolution. No rule
    form recovers *which* edges exist.

---

## 1. Performance

### 1.1 Implementations compared (n = 1,000, B = 1,024, T = 10,785)

| Implementation | sims/s | Peak GB | Speedup vs toolbox | Source |
|---|---:|---:|---:|---|
| GNM toolbox (reference) | 0.089 ~ | 50.2 | 1× | `results/26-11-21_14-40-12_sim_baseline` |
| Dense baseline (toolbox maths without checks or host syncs) | 0.94 ~ | 28.7 | 10× | same |
| Row-sampled PyTorch, O(n) per step | 72.4 ~ | 32.8 | 812× | same |
| Triton prototype (P stored, int32 C) | 1,500 | 9.4 | 16,800× | `results/26-11-21_15-10-58_sim_v2` |
| FlashGNM v2 (P recomputed, int16 C) | 1,854 | 3.2 | 20,800× | same |
| **FlashGNM v2 + batched init** | **2,217** | 5.7 | **24,900×** | `results/26-11-21_15-42-39_sim_v2_bigB` |

`~` means extrapolated from 20 timed probe steps. Throughput is B / (setup + run). The
toolbox runs one (η, γ) pair per batch, which favours it.

**What each step bought:**

| Change | Effect |
|---|---|
| Two-stage sampling (row from the row sums R, then a column) and incremental C/R updates | O(n³) per step becomes O(n). ~80× over the dense baseline. Still launch-bound: ~1.3 ms/step at every n and B. |
| One persistent Triton program per simulation, looping over all T steps | ~20× over row-sampled PyTorch. R and degrees stay in registers. A whole (η, γ) sweep is one launch. |
| Drop the stored P, recompute 4 rows per step | Removes two strided column stores per step. n = 2,000, B = 1,024: 172 → 311 sims/s. |
| C as int16 instead of int32 | Brings state from 9 to 3 bytes per pair: 3× less memory and 3× larger batches. |
| Batched initial P, in blocks sized to free memory | Setup at n = 1,000 drops from 156 to 66 ms. End-to-end throughput rises 20% (1,854 → 2,217). |
| One warp per 128 columns (clamped to 2–16) | Best or within 6% of best for every n and B swept. Avoids register spills: 4 warps spill 58 registers at n = 2,000. |

### 1.2 Scaling with n

FlashGNM vs the toolbox at B = 1,024 (toolbox extrapolated):

| n | T | Toolbox sims/s | FlashGNM sims/s | Speedup |
|---:|---:|---:|---:|---:|
| 68 | 610 | 336 | 236,743 | ~700× |
| 219 | 2,639 | 7.3 | 41,165 | ~5,600× |
| 1,000 | 10,785 | 0.089 | 2,217 | ~24,900× |
| 2,000 | 43,162 | OOM | 316 | — |

The speedup grows with n, as expected when going from O(n³) to O(n) per step. At B = 1,
FlashGNM is 371 sims/s at n = 68 and 2.6 sims/s at n = 2,000. Small batches are bound by a
fixed per-step floor (~3 to 9 µs/step), which supports the small-B part of H1.

### 1.3 Batch size and memory (`results/26-11-21_15-42-39_sim_v2_bigB`)

| n | Largest B that fits | sims/s | Peak GB | MB/sim (toolbox MB/sim) |
|---:|---:|---:|---:|---:|
| 68 | 16,384 | 445,258 | 1.2 | — |
| 219 | 16,384 | 47,550 | 5.0 | — |
| 1,000 | 16,384 | 2,304 | 51.9 | 3.2 (49.0) |
| 2,000 | 4,096 (8,192 OOM) | 315 | 51.8 | 12.6 (196.8) |

Throughput saturates by B ≈ 1,024 for n ≥ 1,000. Larger batches add capacity, not speed.

### 1.4 Other kernels and workloads

**Dense targets (H8 cost, n = 1,000, B = 1,024)**
(† `results/26-11-21_2{1-40-27,1-41-22,1-57-27}_sim_dense_*`):

| T (density) | ms/step | sims/s | Peak GB |
|---:|---:|---:|---:|
| 99,900 (20%) | 0.040 | 251 | 5.7 |
| 149,850 (30%) | 0.043 | 157 | 5.7 |
| 249,750 (50%) | 0.052 | 79 | 5.7 |

These land within 15% of the SPEC's extrapolation (220 / 150 / 90 sims/s). A 50 × 50 × 20
grid at 50% density is ~11 min of generation per (resolution, density).

**Rule-form kernel (Oldham et al. additive and multiplicative rules, H9)**
(† `results/26-11-21_23-23-50_sim_rules`), B = 4,096:

| n | Classic kernel sims/s | Rule kernel sims/s | Ratio |
|---:|---:|---:|---:|
| 68 | 345,776 | 48,887 | 7.1× |
| 219 | 44,351 | 4,806 | 9.2× |
| 448 | 12,007 | 1,942 | 6.2× |
| 1,000 | 2,277 | 502 | 4.5× |

The rule kernel has to maintain per-row maxima, which explains the 4.5 to 9× gap. It is
still about 5,600× the toolbox's classic-rule throughput at n = 1,000.

### 1.5 End-to-end fitting cost (H2) (`results/landscape_griffa_full`, `presentation/src/data/talk.json`)

Times are per subject for a full 51 × 51 × 20 landscape (median over 70 subjects):

| scale | n | Generation s | Evaluation s |
|---|---:|---:|---:|
| 033 | 68 | 0.1 | 0.2 |
| 060 | 114 | 0.2 | 0.5 |
| 125 | 219 | 1.1 | 2.3 |
| 250 | 448 | 4.3 | 9.9 |
| 500 | 1,000 | 23.7 | 52.1 |

- **H2 holds.** Once simulation is fast, evaluation (mostly betweenness) takes ~2.2× the
  generation time at every scale.
- Total per subject at n = 1,000 is 75.8 s. The full cohort takes 5,483 s, against an
  extrapolated 4.08 × 10⁷ s for the toolbox (~7,400×).
- The GPU-vs-CPU-library comparison in the second half of H2 has no committed result.

### 1.6 Correctness

- **Kernel tests** (`tests/test_src_kernel.py`) cover teacher forcing (A, C, degrees and R
  match a reference after every step), shared-uniform trajectories, chi-square sampling
  tests, and float64 drift checks over long runs.
- **Distribution tests against the toolbox:** 300 networks each on AAL-90, with KS p > 1e-3
  on every per-network statistic. The n = 1,000 and 2,000 large-network tests also pass.
- **Every benchmark row has `edges ok = True`**, and all 490 new landscape runs pass
  full-run validation.
- A real concurrency bug was found and fixed: a store to A could land before another thread
  had loaded the old value. It shows up only on the GPU, never in the Triton interpreter.
  The fix orders the A stores after a reduction and adds a barrier at the end of each step
  (DRAFT.md, "A word on concurrency").

---

## 2. Experiments

Unless noted otherwise, every experiment uses the Griffa et al. data: 70 subjects at 5
Lausanne scales (n = 68, 114, 219, 448, 1,000), binary targets, Euclidean centroid
distances, and a max-of-4-KS energy.

| Run | What | Where |
|---|---|---|
| `landscape_griffa_full` | 51 × 51 grid, η ∈ [−4, 1], γ ∈ [−1, 4] (step 0.1), 20 repeats, 70 subjects × 5 scales | `results/landscape_griffa_full/` |
| `landscape_griffa_fine250/500` | 31 × 31 fine grid (η step 0.02, γ step 0.05), 20 repeats, n = 448 and 1,000 | † `results/landscape_griffa_fine{250,500}/` |
| `landscape_griffa_null{,_lo,_hi}` | Synthetic-subject null: 70 "subjects" per scale, each one model network at fixed true parameters with the real subject's T, refitted on the same grid | † `results/landscape_griffa_null*/`, `results/analysis_null/compare.md` |
| `analysis_individual` | Bootstrap over repeats, Cochran Q, η–γ correlation, coarse-grid and single-run tests | † `results/analysis_individual/README.md` |
| `noise_floor` | max(KS) between every pair of real subjects | † `results/analysis_individual/README.md` (H6) |
| `recovery` | 100 fresh networks at each subject's optimum and at its distance-only optimum, plus a leave-one-out group consensus; recall per distance bin | † `results/recovery/` |
| `consensus_energy` | Consensus network scored with the model's energy | † `results/FINDINGS.md` |
| `rules` | Additive / multiplicative × exponential / power-law rules (Oldham conventions); wide and zoomed grids at n = 68 and 219; held-out energy; Oldham's Voronoi search | † `results/rules/README.md`, `results/rules/voronoi_vs_grid.md` |

### 2.1 Landscapes (`results/landscape_griffa_full/summary.md`)

| n | η opt [IQR] | γ opt [IQR] | Best energy | Near-optimal cells | Interior optima |
|---:|---|---|---:|---:|---:|
| 68 | −1.80 [−1.80, −1.70] | 2.30 [2.00, 2.50] | 0.229 | 15 | 70/70 |
| 114 | −1.70 [−1.70, −1.70] | 2.00 [1.83, 2.10] | 0.236 | 8 | 70/70 |
| 219 | −1.50 [−1.60, −1.50] | 1.85 [1.60, 2.00] | 0.268 | 8 | 70/70 |
| 448 | −1.40 [−1.40, −1.40] | 1.50 [1.40, 1.60] | 0.303 | 4 | 70/70 |
| 1,000 | −1.30 [−1.30, −1.30] | 1.10 [1.00, 1.20] | 0.330 | 3 | 70/70 |

As resolution rises, the optimum moves toward weaker distance penalties and weaker
homophily, and the best energy gets worse. The fine grids at n = 448 and 1,000 confirm the
coarse optima to within one coarse cell (−1.42 / 1.50 and −1.32 / 1.20).

---

## 3. Findings

### H3: single runs and coarse grids are unreliable

A single-run argmin (one repeat per cell) lands inside the replicated near-optimal set for
only 44 to 64% of subjects on the full grid. On a 0.5-step grid that falls to 0 to 7% at
most scales, with a median γ error of up to 1.2.

### H4/H5: individual parameters vs estimation noise (cf. Akarca et al. 2021)

| n | γ SD real / null | η SD real / null | corr(η, γ) real / null | F p (real γ var > null) |
|---:|---|---|---|---:|
| 68 | 0.38 / 0.71 | 0.059 / 0.133 | +0.79 / +0.90 | 1.0 |
| 114 | 0.22 / 0.48 | 0.034 / 0.086 | +0.79 / +0.85 | 1.0 |
| 219 | 0.22 / 0.26 | 0.049 / 0.065 | +0.81 / +0.66 | 0.90 |
| 448 | 0.13 / 0.11 | 0.017 / 0.031 | +0.21 / +0.22 | 0.06 |
| 1,000 | 0.13 / 0.07 | 0.033 / 0.026 | +0.19 / +0.35 | 8e-7 |

- **The η–γ correlation appears without any individual differences.** At n = 68, the noise
  in one subject's optimum runs along the same direction (+0.88) as the cross-subject
  correlation (+0.79).
- The result doesn't depend on where the null is placed: across three placements at n = 68,
  the correlation is +0.78 to +0.90, and the real spread never exceeds the null's.
- Individual γ is supported only at n = 1,000, where the real SD is ~1.8× the null's.
- The fit overestimates γ at low n (+0.37 mean bias at n = 68). The bias is negligible at
  n ≥ 219.
- **Method caveat:** bootstrapping over repeats underestimates within-subject uncertainty.
  Cochran Q is just as significant on the null, because the target is itself one random
  network. Use the synthetic-subject null instead.
- Our correlation is positive, while Akarca et al. report a negative one. The conventions
  and data differ, so this is a null showing that the correlation *can* arise from fitting,
  not a replication.

### H6: the model is far from the noise ceiling

| n | Empirical floor (median max-KS between subjects) | Model best energy | Ratio |
|---:|---:|---:|---:|
| 68 | 0.162 | 0.229 | 1.5× |
| 219 | 0.110 | 0.268 | 2.6× |
| 1,000 | 0.081 | 0.330 | 4.3× |

The floor falls with resolution while the model's energy rises. Edge length drives the gap:
KS is ~0.04 between subjects but 0.19 to 0.33 for the model.

### H7: connection recovery by distance (cf. Oldham, Fornito & Ball 2025)

| n | Recovery: homophily / distance-only / group consensus | >60 mm top-25% hit rate: homophily vs base / group |
|---:|---|---|
| 68 | 0.33 / 0.46 / 0.83 | 0.20 vs 0.16 / 0.57 |
| 219 | 0.18 / 0.35 / 0.69 | 0.06 vs 0.05 / 0.19 |
| 1,000 | 0.05 / 0.20 / 0.50 | 0.008 vs 0.007 / 0.026 |

- **The homophily model is at chance in every distance bin, at every resolution.** All its
  overlap with the target comes from matching the distance profile.
- **Oldham et al.'s long-range failure holds at 1,000 regions, whole brain.** Their main
  analysis used 200 left-hemisphere regions.
- The long-range edges can be predicted. The group consensus is above chance in every bin
  beyond 60 mm, by 30 to 125× at n = 1,000. The failure is the model's, not noise in the
  targets.
- Hub identity isn't recovered either: the degree Spearman correlation is ≈ −0.1.
- **Energy and wiring measure different things.** The consensus network recovers ~10× more
  edges but scores about the same energy as the model (0.327 vs 0.330 at n = 1,000).

### H9: rule form, and Oldham et al.'s Voronoi search

| | n = 68 | n = 219 |
|---|---|---|
| Held-out energy: additive / mult-exp / mult-power | 0.233 / 0.220 / 0.219 | **0.180** / 0.216 / 0.196 |
| Additive vs best multiplicative | worse for 53/70 (p 7e-7) | better for 62/70 (p 7e-11) |
| Any rule above chance in any distance bin | no | no |

- **The best rule depends on resolution.** The additive rule's lower grid minimum at n = 68
  is selection bias in a flat 3-D landscape. At n = 219 it really does fit better, through
  edge length.
- **Single-run Voronoi search is optimistic.** It reports fits 0.02 to 0.14 better than its
  optimum delivers on 100 fresh networks. It does worse than the replicated grid for 51 to
  64 of 70 subjects in every rule and scale.
  - At the same budget with 5 repeats it is still worse for 49 to 66 of 70.
  - With 20 repeats per point (additive, n = 219) it matches the grid: worse for 33/70,
    p = 0.57.
  - Two outlying searches out of 70 turned a cross-subject η–γ correlation from −0.59 to
    +0.99.
- Coarse searches miss the multiplicative rules' narrow γ ridge (~0.1 wide). Zooming in
  lowered the best energy by 0.05 to 0.09.
- **Conventions matter.** The same multiplicative power law has its optimum at (−4.0, 0.40)
  under Oldham's conventions and at (−1.8, 2.3) under the toolbox's.

---

## 4. Not done / open

- **H2, second half:** no committed comparison of batched GPU Brandes against multi-core
  CPU libraries.
- **H8 science:** dense-target landscapes on MICA-MICs. Only the cost was measured (§1.4).
- **Fine-grid null:** needed to test η at n ≥ 448 (~$3 of compute).
- **Rule kernel at n ≥ 448:** only benchmarked so far. The H9 landscapes cover n = 68 and
  219.
- **Tiled rows for n > 2,000:** whole rows stop fitting in registers beyond that size.

## Reproducing

```bash
uv run modal run bench/modal_bench.py --args "<argv from results/*/meta.json>"   # simulation benchmarks
python src/bench_evaluation.py --scale 500 --B 1024                              # evaluation stage costs
uv run modal run src/modal_landscape.py --run griffa_full                        # 51 x 51 x 20 landscapes
# synthetic-subject null and H7-H9 analyses: see worktree-analysis-h3-h7 (modal_landscape.py --null, results/rules/README.md)
```

The exact command for each benchmark is in its `summary.md` header and `meta.json`.
