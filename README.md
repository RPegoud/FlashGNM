# FlashGNM: fast generative network model fitting on GPU

FlashGNM is a fused Triton kernel that simulates batches of binary generative network models
(GNMs) on the GPU. At 1,000 brain regions it runs **~24,900× faster** than the
[GNM toolbox](https://github.com/EdwardJamesYoung/GenerativeNetworkModels) and uses
**~15× less memory per simulation**. Fitting one subject over a full 51 × 51 parameter grid
with 20 repeats (52,020 networks) takes **76 s instead of ~6.8 days**, evaluation included.

| n = 1,000 regions, B = 1,024 simulations | sims/s | Memory / sim | Per-step cost |
|---|---:|---:|---:|
| GNM toolbox | 0.089 | 49 MB | O(n³) |
| **FlashGNM** | **2,217** | **3.2 MB** | **O(n)** |

All numbers are from a single H100 80GB (torch 2.8, triton 3.4, CUDA 12.8). See
[`RESULTS.md`](RESULTS.md) for every benchmark and its source file.

## The model

A binary GNM grows a network one edge at a time. At each step it adds a missing edge (i, j)
with probability

```
P_ij ∝ D_ij^η · K_ij^γ        K_ij = C_ij / ((deg_i + deg_j)/2 − A_ij)
```

where D is the distance between regions, C = AᵀA counts shared neighbours, and K is the
matching index (homophily). The run stops when the network has as many edges T as the target
connectome. Fitting means simulating a grid of (η, γ) pairs, many times each, and comparing
every network with the target.

The reference implementation recomputes C = AᵀA (O(n³)), K and P (O(n²)) and samples from all
n² pairs at every step. At n = 1,000 and T ≈ 10,800, that adds up to ~11 s per network.

## Algorithmic improvements

### 1. Two-stage sampling: O(n²) → O(n)

Instead of drawing from the flattened n² matrix, split the joint into a marginal and a
conditional, `Pr(i, j) = Pr(i) · Pr(j | i)`:

1. draw a row `i ∝ R_i`, where R holds the row sums of P;
2. draw a column `j ∝ P_i,·`.

Both draws use the inverse CDF on unnormalised weights, so the distribution is exactly the
same, but each draw reads n values instead of n².

### 2. Incremental updates: O(n³) → O(n)

Adding edge (i, j) only changes rows and columns i and j of C:

```
C'_i,· = C_i,· + A_j,· + e_i        C'_j,· = C_j,· + A_i,· + e_j      (and columns, by symmetry)
```

Since P_xy depends only on C_xy, A_xy, deg_x and deg_y, P also changes only in rows and
columns i and j. Because P is symmetric, the whole row-sum vector can be patched from the two
changed rows:

```
R ← R + (P'_i,· − P_i,·) + (P'_j,· − P_j,·),     then R_i, R_j recomputed exactly
```

The matrix multiplication disappears and every step is O(n). In plain PyTorch this alone is
**~800× faster** than the toolbox, but it is launch-bound: ~1.3 ms/step regardless of n or B.

### 3. One persistent kernel per sweep

[`src/kernel.py`](src/kernel.py) fuses the whole simulation into one Triton program **per
simulation, looping over all T steps**:

- **One launch per sweep.** Each program gets its own (η, γ), so a full parameter grid is a
  single launch with B programs.
- **Small state in registers.** R and the degrees are loaded once, updated in registers for
  all T steps and written back at the end.
- **Whole rows per program.** Every operation reads or writes a full row (`BLOCK_N =
  next_pow2(n)`), so loads are contiguous and coalesced. One warp per 128 columns
  (clamped to 2–16) avoids register spills and was best or within 6% of best across every
  n and B tested.
- **Sampling on device.** Inverse-CDF draws (`cumsum` in fp64 + count) with no host round
  trips.

This brings another **~20×** over row-sampled PyTorch.

### 4. Recompute instead of store

| State per (sim, pair) | Prototype | FlashGNM |
|---|---|---|
| A | `bool` (1 B) | `bool` (1 B) |
| C | `int32` (4 B) | `int16` (2 B), since C ≤ max degree < n |
| P | `float32` (4 B) | **not stored** |
| **Total** | **9 B** | **3 B** |

P is only a cache: each step recomputes four rows (old and new rows i and j) from C, A, the
degrees and D. Arithmetic is cheap, while storing P meant two **strided column writes** per
step, the most expensive memory accesses in the kernel. Dropping it cuts memory by 3×
(so batches can be 3× larger) and makes the kernel faster: 172 → 311 sims/s at n = 2,000.

### 5. Batched initialisation

The initial row sums need the full P once. FlashGNM builds it in blocks of simulations sized
to fit in a quarter of free GPU memory, sums the rows and discards it. At n = 1,000 this cuts
setup from 156 ms to 66 ms, for **+20% end-to-end throughput**.

### Numerical and concurrency safety

- R is patched by deltas for tens of thousands of steps, so it is kept in **fp64**, values are
  cast before subtracting, and R_i and R_j are recomputed exactly each step.
- Stores to A are ordered after a reduction over the old rows, and each step ends with a
  barrier. Without that, a thread could set A_ij before another thread had read the old
  value. This race only appears on the GPU, never in the Triton interpreter.

## Speedups and memory

### What each change bought (n = 1,000, B = 1,024, T = 10,785)

| Implementation | sims/s | Peak GB | Speedup |
|---|---:|---:|---:|
| GNM toolbox (reference) | 0.089 ~ | 50.2 | 1× |
| Dense baseline (toolbox maths, no checks or host syncs) | 0.94 ~ | 28.7 | 10× |
| Two-stage sampling + incremental updates (PyTorch) | 72.4 ~ | 32.8 | 812× |
| Persistent Triton kernel (P stored, `int32` C) | 1,500 | 9.4 | 16,800× |
| + P recomputed, `int16` C | 1,854 | **3.2** | 20,800× |
| **+ batched initialisation** | **2,217** | 5.7 | **24,900×** |

`~` means extrapolated from 20 timed steps. The toolbox runs one (η, γ) pair per batch,
which favours it.

### Scaling with n (B = 1,024)

| n | T | Toolbox sims/s | FlashGNM sims/s | Speedup |
|---:|---:|---:|---:|---:|
| 68 | 610 | 336 | 236,743 | ~700× |
| 219 | 2,639 | 7.3 | 41,165 | ~5,600× |
| 1,000 | 10,785 | 0.089 | 2,217 | ~24,900× |
| 2,000 | 43,162 | OOM | 316 | — |

The gap grows with n, as expected going from O(n³) to O(n) per step.

### Memory and batch size

| n | Largest batch | sims/s | Peak GB | MB / sim (toolbox) |
|---:|---:|---:|---:|---:|
| 68 | 16,384 | 445,258 | 1.2 | — |
| 219 | 16,384 | 47,550 | 5.0 | — |
| 1,000 | 16,384 | 2,304 | 51.9 | **3.2** (49.0) |
| 2,000 | 4,096 | 315 | 51.8 | **12.6** (196.8) |

Throughput saturates around B ≈ 1,024 for n ≥ 1,000. Larger batches add capacity, not speed.

### End-to-end fitting

Per subject, for a 51 × 51 × 20 landscape (52,020 networks), median over 70 subjects:

| n | Generation | Evaluation | Total |
|---:|---:|---:|---:|
| 68 | 0.1 s | 0.2 s | 0.3 s |
| 219 | 1.1 s | 2.3 s | 3.4 s |
| 448 | 4.3 s | 9.9 s | 14.2 s |
| 1,000 | 23.7 s | 52.1 s | **75.8 s** |

A 70-subject cohort at n = 1,000 takes **1.5 h instead of ~1.3 years** (~7,400× end to end).
Once simulation is fast, evaluation becomes the bottleneck. [`src/evaluation.py`](src/evaluation.py)
computes the energy (max of degree, clustering, betweenness and edge-length KS) in batches:
it reuses C and the degrees from the kernel, runs batched Brandes betweenness as matmuls,
and can prune networks whose cheap-statistic lower bound already rules them out.

## Correctness

[`tests/test_src_kernel.py`](tests/test_src_kernel.py) checks the kernel with:

- **teacher forcing:** A, C, degrees and R match a reference after every step;
- **shared uniforms:** the kernel and reference pick the same edges;
- **distribution tests:** chi-square tests on sampling, and KS tests of network statistics
  against the GNM toolbox (300 networks on AAL-90, plus n = 1,000 and 2,000);
- **fp64 drift checks** over long runs.

Every landscape batch also validates its first simulations in full (A rebuilt from the edge
list, C = AᵀA, degrees and R against a recompute).

## Usage

```python
import torch
from src.kernel import FlashGNM

D = ...                                  # [n, n] float32 distances on the GPU
D1 = D.clone().fill_diagonal_(1.0)       # kernel contract: diagonal 1 (masked, avoids 0 ** eta)

eta, gamma = torch.meshgrid(torch.linspace(-4, 1, 51), torch.linspace(-1, 4, 51), indexing="xy")
sim = FlashGNM(D1, eta.flatten().cuda(), gamma.flatten().cuda())
edges = sim.run(T)                       # [B, T, 2] int32, one launch for the whole grid
A, C, deg = sim.A, sim.C, sim.deg        # [B, n, n] bool, [B, n, n] int16, [B, n] int16
```

Full per-subject landscapes (generate, validate, evaluate):

```bash
python src/landscape.py --scale 033 --subject 0                 # one subject, local GPU
uv run modal run src/modal_landscape.py --run griffa_full       # many subjects, on Modal
uv run modal run bench/modal_bench.py --args "<argv>"           # simulation benchmarks
```

## Setup

The environment is CUDA 12.8, Python 3.12, torch 2.8 and triton 3.4 (linux/x86_64 only), with
the toolbox pinned to upstream commit `c6eabe1`. Managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -c "import torch, triton, gnm; print(torch.__version__, triton.__version__, torch.cuda.is_available())"
uv run pytest tests -v -rs
```

- **Docker / devcontainer:** `Dockerfile` builds the same environment into `/opt/venv`
  (`docker buildx build --platform linux/amd64 -t flashgnm .`). `.devcontainer/` uses it and
  reads secrets (e.g. Modal tokens) from the git-ignored `.env`.
- **Modal:** `uv run modal run tests/modal_tests.py::run_tests` runs the tests on an H100 (needs
  `modal token new` once).
- **Without a GPU:** `TRITON_INTERPRET=1` runs the kernel in Triton's interpreter. It's slow,
  so use small cases.

The toolbox pins `wandb==0.15.12`, which doesn't build on Python 3.12. `pyproject.toml`
overrides it away, and `import gnm` doesn't need it.

## Repository

| Path | Contents |
|---|---|
| `src/kernel.py` | The FlashGNM Triton kernel and its `FlashGNM` wrapper |
| `src/evaluation.py` | Batched KS energy, Brandes betweenness, pruning |
| `src/landscape.py` | Per-subject (η, γ) landscapes |
| `bench/` | Simulation benchmarks |
| `tests/` | Kernel and evaluation tests |
| `prep/kernel/` | Pre-event prototype kernel and PyTorch baselines (reference only) |
| `data/` | Processed connectome targets (Griffa et al., MICA-MICs), see `data/README.md` |
| `results/` | Benchmark and landscape outputs |
| `SPEC.md`, `PRE_EVENT.md` | Hackathon spec and pre-event work |

Built at the SoTA Scientific Parallelism Hackathon (21–22 Nov 2026, London), on top of the
[GenerativeNetworkModels](https://github.com/EdwardJamesYoung/GenerativeNetworkModels)
toolbox (Young, Mills, Poli; MIT).
