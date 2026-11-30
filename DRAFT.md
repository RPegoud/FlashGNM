## Intro
What are the brain's economics? What rules govern its growth? How do different regions connect, and why do we observe clusters of dense connections? These are the questions that generative network models try to answer. By simulating connectomes (maps of the brain's connections) one connection at a time according to a predefined wiring rule, neuroscientists look for equations and parameters that generate brain-like graphs. Finding the best fit means running many simulations over a grid of hyperparameters, and that quickly becomes expensive.

In this article, I'll walk through how I optimised the generation algorithm to run massively parallel simulations, going from roughly a week of compute per subject to about a minute. Expect some algorithm reshaping, persistent Triton kernels and memory optimisation!

## Algorithm
To simulate a connectome, we add connections to an adjacency matrix one at a time. We start from an empty graph or from a small seed graph (for instance, the 20 connections most commonly observed across subjects).
At each step, we sample a new edge with probability:
$$
\Pr(i,j) \propto D_{ij}^{\eta}\cdot K_{ij}^{\gamma}
$$
Here, $D$ is the Euclidean distance between brain regions $i$ and $j$, and $K$ captures a non-geometric relationship between them. The hyperparameter $\eta$ sets a preference for short ($\eta <0$) or long ($\eta>0$) connections, while $\gamma$ sets how much the non-geometric relationship matters in the wiring probability.

In most work, $K$ is the homophily, a measure of how similar the neighbourhoods of two regions are. It is maximised when two regions share the same connections:
$$
K_{ij} = \frac{C_{ij}}{\frac{1}{2}(\text{deg}_{i} + \text{deg}_{j}) - A_{ij}}
$$
Here, $C_{ij}$ is the number of neighbours that $i$ and $j$ have in common, $A$ is the adjacency matrix and $\text{deg}_{x}$ is the number of connections of node $x$. The denominator is therefore the average degree of $i$ and $j$, minus one if they're already connected. Only missing connections can be sampled, so the probability is zero on existing edges and on the diagonal.

In practice, we keep sampling edges until the generated connectome has as many connections as the human connectome we're comparing it with. I'll leave the details of this evaluation out of this article. In short, we compare the statistics and graph properties of both networks and keep the $(\eta, \gamma)$ pair that fits best.

![presentation/output/maintainer.mp4]

## Reference Implementation
In this section, we'll use the [GNM toolbox](https://github.com/EdwardJamesYoung/GenerativeNetworkModels) implementation as a reference, more precisely its [binary GNM](https://generative-network-models-toolbox.readthedocs.io/en/latest/understanding-gnms/binary-gnms/) variant.

The algorithm goes as follows:
$$
\begin{align}
\text{for T steps}&: \\
&1. \space C \leftarrow A^{T}A \\
&2. \space K_{ij} \leftarrow C_{ij} / \tfrac{1}{2}(\text{deg}_{i} + \text{deg}_{j} - 2A_{ij}) \\
&3. \space P \leftarrow D^{\eta} \odot K^{\gamma} + \epsilon \\
&4. \space (i,j)\sim P / \textstyle\sum_{kl} P_{kl} \text{ over all } n^{2} \text{ pairs} \\
&5. \space A_{ij} = A_{ji} \leftarrow 1 \\
&6. \space \text{deg}_{i} \leftarrow \text{deg}_{i} + 1, \space \text{deg}_{j} \leftarrow \text{deg}_{j} + 1
\end{align}
$$
The runtime of each step scales as $\mathcal{O}(n^{3})$ because of the matrix multiplication in step $1$, while steps $2$, $3$ and $4$ are quadratic, $\mathcal{O}(n^{2})$. With $n=1000$ regions and over 10,000 edges to add, this adds up quickly.

When optimising an algorithm like this one, it helps to go through the following checklist:
- What variables need to be stored? Can they be recomputed instead?
- What is the right data type for each variable?
- Are the steps strictly sequential, or can they be rearranged to our advantage?

The algorithm has two parts: sampling a new edge according to $P$, and updating the matrices $A$, $C$ and $P$. Let's look at each in turn.

## Sampling
At each step, the next edge is sampled from the joint distribution $\Pr(i,j)$. The reference does this by flattening $P$ into an $n^{2}$-dimensional vector and calling `torch.multinomial` on it.
That's $\mathcal{O}(n^{2})$ per step. Can we do better?

Remember that any joint probability can be decomposed into the product of a marginal and a conditional probability:
$$
\Pr(i,j) = \Pr(i)\Pr(j |i)
$$
Intuitively, this means sampling a row $i$ first, then a column $j$ given $i$.
Let $R_{i}$ be the sum of row $i$ of $P$ and $S$ the total sum of $P$. The marginal and conditional are then:
$$
\begin{align}
\Pr(i) &= \frac{\sum_{j}P_{ij}}{\sum_{ij}P_{ij}}  = \frac{R_{i}}{S} \\ \\
\Pr(j|i) = \frac{\Pr(i,j)}{\Pr(i)} &= \frac{P_{ij}/S}{R_{i} / S} = \frac{P_{ij}}{R_{i}}
\end{align}
$$
Each of these draws comes from an $n$-dimensional vector: the row sums $R$, then row $i$ of $P$. In practice, we can even skip the normalisation by using the inverse CDF trick, and draw $i\sim R$, then $j\sim P_{i, \cdot}$ directly. One $\mathcal{O}(n^{2})$ pass becomes two $\mathcal{O}(n)$ ones, and the distribution stays exactly the same.

## Updates
After sampling the new edge, we need to update $A$, $C$, $P$, the row sums $R$ and the degrees.
The reference recomputes $C$, $K$ and $P$ from scratch at every step: one $\mathcal{O}(n^{3})$ operation and two $\mathcal{O}(n^{2})$ ones.
However, we've just seen that sampling only needs the row sums $R$ and a single row of $P$. So instead of rebuilding everything, the question becomes: when we add the edge $(i,j)$, which entries of $C$, $P$ and $R$ actually change?

### Updating $C$
Since $A$ is symmetric, adding the edge $(i,j)$ amounts to adding two entries to $A$:
$$
A' = A + e_{i}e_{j}^{T} + e_{j}e_{i}^{T}
$$
Where $e_{x}$ is the $x$-th basis vector. Plugging this into $C' = A'^{T}A'$ and expanding, most terms vanish ($A_{ii}=0$ and $A_{ij}=0$ before the edge is added) and we're left with:
$$
\begin{align}
C'_{i,\cdot} &= C_{i,\cdot} + A_{j,\cdot} + e_{i} \\
C'_{j,\cdot} &= C_{j,\cdot} + A_{i,\cdot} + e_{j}
\end{align}
$$
plus the same update on columns $i$ and $j$ by symmetry. Every other entry of $C$ stays the same.

Intuitively, $i$ just gained $j$ as a neighbour, so every neighbour of $j$ now shares one more neighbour with $i$ (and vice versa). The $e_{i}$ and $e_{j}$ terms simply increment the diagonal, which holds the degrees. This replaces the $\mathcal{O}(n^{3})$ matrix multiplication with two $\mathcal{O}(n)$ row additions. Incremental updates of the matching index aren't new (the Brain Connectivity Toolbox already does something similar), but they're a necessary first step.

### Updating $P$ and $R$
Looking back at the definition of $K$, $P_{xy}$ only depends on $C_{xy}$, $A_{xy}$, $\text{deg}_{x}$ and $\text{deg}_{y}$. All four only change in rows and columns $i$ and $j$, which means $P$ also only changes in rows and columns $i$ and $j$.

This has a nice consequence for the row sums. For any row $x \neq i, j$, only two entries changed: $P_{xi}$ and $P_{xj}$. Since $P$ is symmetric, these are also entries of rows $i$ and $j$, so we can patch the whole vector $R$ at once:
$$
R \leftarrow R + (P'_{i,\cdot} - P_{i,\cdot}) + (P'_{j,\cdot} - P_{j,\cdot})
$$
And recompute $R_{i}$ and $R_{j}$ exactly by summing the new rows $P'_{i,\cdot}$ and $P'_{j,\cdot}$.

Putting everything together, our new algorithm looks like this:
$$
\begin{align}
\text{for T steps}&: \\
&1. \space i \sim R \\
&2. \space j \sim P_{i,\cdot} \\
&3. \space C_{i,\cdot} \leftarrow C_{i,\cdot} + A_{j,\cdot} + e_{i}, \space C_{j,\cdot} \leftarrow C_{j,\cdot} + A_{i,\cdot} + e_{j} \text{ (and columns)}\\
&4. \space \text{deg}_{i} \leftarrow \text{deg}_{i} + 1, \text{deg}_{j} \leftarrow \text{deg}_{j} + 1 \\
&5. \space \text{recompute } P_{i,\cdot}, P_{j,\cdot} \text{ (and columns)} \\
&6. \space R \leftarrow R + \Delta P_{i,\cdot} + \Delta P_{j,\cdot}, \space R_{i} \leftarrow \sum_{k} P'_{ik}, \space R_{j} \leftarrow \sum_{k} P'_{jk}\\
&7. \space A_{ij} = A_{ji} \leftarrow 1
\end{align}
$$
Every step is now $\mathcal{O}(n)$, down from $\mathcal{O}(n^{3})$. 

So, are we done? Not quite. Implemented in plain PyTorch, this algorithm is already ~800x faster than the reference at $n=1000$ regions, but its time per step barely moves with $n$ or with the batch size: it sits at ~1.3ms whether we simulate 68 or 2000 regions. Each $\mathcal{O}(n)$ operation is so small that the GPU spends most of its time waiting for the next kernel launch rather than computing. To go further, we need to fuse everything.

<!-- Possible figure: ms/step vs n for the toolbox, the dense baseline and row-sampled PyTorch (flat line) -->

## Fusing the step: a persistent Triton kernel
The usual way to fight launch overhead is to fuse several operations into a single kernel. Here, we can push the idea all the way: **one Triton program per simulation, looping over all $T$ steps inside the kernel**. The kernel is launched once, and each program grows its own connectome from start to finish.

This has a few nice properties:
- **Parallelism comes from the batch.** Each program gets its own $(\eta, \gamma)$ pair, so an entire hyperparameter sweep becomes a single launch with $B$ programs, rather than a Python loop over configurations.
- **Small state lives in registers.** The row sums $R$ and the degrees are loaded once at the start of the kernel, updated in registers for all $T$ steps and only written back at the very end.
- **Whole rows fit in a program.** Every operation in our algorithm reads or writes a full row, so each program processes rows of width `BLOCK_N = next_power_of_2(n)` in one go. Loads along a row are contiguous, and therefore coalesced.

Here is a simplified skeleton of the kernel:

```python
@triton.jit
def binary_gnm_kernel(A_ptr, C_ptr, R_ptr, Deg_ptr, Eta_ptr, Gamma_ptr, Dist_ptr, ...):
    pid = tl.program_id(0)                  # one program = one simulation
    cols = tl.arange(0, BLOCK_N)
    Eta, Gamma = tl.load(Eta_ptr + pid), tl.load(Gamma_ptr + pid)
    R = tl.load(R_ptr + cols, ...)          # row sums, kept in registers
    Deg = tl.load(Deg_ptr + cols, ...)      # degrees, kept in registers

    for t in tl.range(T):
        i = _sample_cdf(R, u_row)                           # 1. sample a row
        old_Ai, old_Ci, Dist_i, deg_i = _load_row(..., i)
        old_Pi = _row_P(old_Ci, old_Ai, Dist_i, Deg, ...)
        j = _sample_cdf(old_Pi, u_col)                      # 2. sample a column
        old_Aj, old_Cj, Dist_j, deg_j = _load_row(..., j)
        old_Pj = _row_P(old_Cj, old_Aj, Dist_j, Deg, ...)

        Ci = old_Ci + old_Aj + (cols == i)                  # 3. update C
        Cj = old_Cj + old_Ai + (cols == j)
        ...                                                 # 4-6. degrees, P rows, R
        tl.store(A_ptr + i * N + j, 1)                      # 7. add the edge
        tl.store(A_ptr + j * N + i, 1)
        tl.debug_barrier()

    tl.store(R_ptr + cols, R, ...)
    tl.store(Deg_ptr + cols, Deg, ...)
```

### Sampling inside the kernel
Sampling also has to happen on the GPU, without any round trip to the host. We use the inverse CDF trick mentioned earlier: compute the cumulative sum of the (unnormalised) weights, scale a uniform draw by the total, and count how many entries of the CDF fall below it:

```python
@triton.jit
def _sample_cdf(W, U):
    cdf = tl.cumsum(W.to(tl.float64), axis=-1)
    t = U.to(tl.float64) * tl.max(cdf)
    return tl.sum(cdf <= t, axis=-1)
```

No normalisation, no branching, and the result is an index we can directly use to load the next row. The cumulative sum is computed in `float64` so that rows with very small weights still get sampled with the right probability (more on precision below).

### Tuning the number of warps
Since a program holds full rows in registers, the number of warps per program needs to scale with $n$. Too few warps and each thread holds too many values, which spills registers to (slow) local memory: at $n=2000$, 4 warps spill 58 registers and 2 warps spill 550! After a sweep on an H100, a simple rule of thumb of one warp per 128 columns (clamped between 2 and 16) came out as best or within 6% of the best configuration for every $n$ and batch size we tried.

## Memory: what do we really need to store?
Back to our checklist: *what variables need to be stored? Can they be recomputed instead?*

The first version of the kernel stored three $n \times n$ matrices per simulation: $A$ as booleans (1 byte), $C$ as `int32` (4 bytes) and $P$ as `float32` (4 bytes), for a total of 9 bytes per pair of regions. At $n=1000$ and $B=1024$ simulations, that's already 37GB of state.

**Dropping $P$.** Every row of $P$ can be recomputed from $C$, $A$, the degrees and $D$, so the stored $P$ is really just a cache. Without it, each step has to compute four rows instead of loading two: the old and new versions of rows $i$ and $j$ (we need both to patch $R$). This sounds wasteful, but GPUs are much better at arithmetic than at moving memory around. More importantly, storing $P$ also meant writing columns $i$ and $j$ of $P$ at every step. Because our matrices are row-major, writing a column touches one cache line *per element*, which makes these strided stores the most expensive memory accesses in the kernel. Dropping $P$ removes two row loads, two row stores and two strided column stores per step.

**Shrinking $C$.** $C_{ij}$ counts common neighbours, so it can never exceed the maximum degree, which is itself smaller than $n$. Any realistic parcellation has far fewer than 32,767 regions, so `int16` is more than enough.

| Variable | Prototype | Final kernel |
| --- | --- | --- |
| $A$ | `bool` (1 byte) | `bool` (1 byte) |
| $C$ | `int32` (4 bytes) | `int16` (2 bytes) |
| $P$ | `float32` (4 bytes) | not stored |
| **Total per pair** | **9 bytes** | **3 bytes** |

That's a 3x reduction in memory, meaning 3x more simulations in a single batch. On top of the memory savings, the kernel got faster too: at $n=2000$ and $B=1024$, throughput went from 172 to 311 simulations per second.

**Initialisation counts too.** We still need the full $P$ once, to compute the initial row sums $R$. Building it one simulation at a time means $B$ tiny launches, while building it for the whole batch at once runs out of memory at large $n$ ($B \times n \times n$ temporaries). The compromise is to build $P$ for blocks of simulations sized to fit in a fraction of the free GPU memory, sum the rows, and discard it. At $n=1000$ and $B=1024$, this cut setup time from 156ms to 66ms, a 20% gain in end-to-end throughput.

## Numerical precision
Our row sums are patched by deltas at every step, which is exactly the kind of setup where floating-point errors accumulate. After tens of thousands of steps, a small drift in $R$ would bias the choice of rows, and the simulated networks would no longer follow the model.

Two simple measures keep this under control:
- **$R$ is stored and updated in `float64`**, and every value is cast to `float64` *before* subtracting old from new rows, so that the subtraction itself doesn't lose precision.
- **$R_{i}$ and $R_{j}$ are recomputed exactly** at every step, by summing the new rows rather than patching them.

$R$ is a single vector of size $n$ living in registers, so `float64` costs us very little here. We check that the drift stays negligible over long runs by teacher-forcing the kernel (feeding it the edges chosen by a reference implementation) and comparing the states every 100 steps.

## A word on concurrency
This one cost me some debugging time, so it deserves its own section. Within a Triton program, a row is spread across many threads, each handling a few columns. Source order only guarantees ordering *within* a thread: a store that doesn't depend on values loaded by other threads can land before those threads have performed their loads.

In our case, the stores $A_{ij} = A_{ji} \leftarrow 1$ at the end of the step don't depend on anything the other threads load. Without precautions, a thread could set $A_{ij}=1$ before the thread responsible for column $j$ of row $i$ has read the *old* value, which then corrupts $C$ and $P$. The fix is twofold:
- place the stores to $A$ after a reduction over the old rows (here, the row sums of $P$), which forces every thread to have read its values first;
- add a barrier at the end of each step, so that all writes of step $t$ are visible before step $t+1$ loads anything.

The tricky part is that this kind of bug never shows up in Triton's interpreter (which runs sequentially) and only appears on the GPU under high contention. Hence the importance of validating full runs on the actual hardware.

## Testing
A fast simulator is useless if it's not simulating the right model. The kernel is tested in three ways:
- **Teacher forcing:** feed the kernel the same edges as a reference implementation and check that $A$, $C$, the degrees and $R$ match after every step.
- **Shared randomness:** give both implementations the same uniform draws and check that they sample the same edges.
- **Distribution tests:** with the kernel's own random number generator, check that the sampled edges follow $P$ (chi-square tests) and that the statistics of the generated networks match those of the GNM toolbox (KS tests).

## Results
All benchmarks below were run on a single H100 (80GB) at $n=1000$ regions, simulating $B=1024$ connectomes with $T=10,785$ edges each (the density of the human connectomes we compare against). "Dense baseline" is the reference algorithm with its input validation and host synchronisations stripped out, to make sure the speedup isn't just "we removed some overhead". The reference and baseline timings are extrapolated from a few timed steps.

| Implementation | Simulations/s | Peak memory | Speedup |
| --- | ---: | ---: | ---: |
| GNM toolbox (reference) | 0.089 | 50.2 GB | 1x |
| Dense baseline | 0.94 | 28.7 GB | 10x |
| Row-sampled PyTorch | 72.4 | 32.8 GB | 812x |
| Triton prototype ($P$ stored) | 1,500 | 9.4 GB | 16,800x |
| FlashGNM ($P$ recomputed, `int16` $C$) | 1,854 | 3.2 GB | 20,800x |
| FlashGNM + batched initialisation | **2,217** | 5.7 GB | **24,900x** |

A few observations:
- The algorithmic changes (two-stage sampling and incremental updates) account for the first ~800x, and fusing everything into a persistent kernel brings another ~20x on top of that.
- The gap grows with $n$: the speedup is ~700x at 68 regions, ~5,600x at 219 regions and ~24,900x at 1,000 regions. This is expected since we went from $\mathcal{O}(n^{3})$ to $\mathcal{O}(n)$ per step.
- Thanks to the smaller memory footprint, the batch can grow much further. At $n=1000$, we can run 16,384 simulations in a single launch (52GB) at ~2,300 simulations/s. At $n=68$, throughput reaches ~445,000 simulations per second.

<!-- Possible figure: presentation/output/clip6_bench (speedup per implementation) -->

What does this mean in practice? Fitting a single subject over a $51 \times 51$ grid of $(\eta, \gamma)$ with 20 repeats per grid point requires 52,020 simulations. At 1,000 regions, this would take roughly a week with the reference implementation, and **76 seconds** with FlashGNM (including the evaluation of the networks). For a study of 70 subjects, that's 1.3 years of GPU time turned into an hour and a half.

Note that this comparison is in simulation throughput: the reference processes one $(\eta, \gamma)$ pair per batch, and its time is extrapolated. End to end, including the evaluation of the networks, the speedup on a full cohort is closer to ~7,400x, as computing graph statistics (betweenness centrality in particular) becomes the new bottleneck. But that's a story for another article!

## Conclusion
Looking back at our checklist:
- **What needs to be stored?** Not $P$: recomputing four rows per step is cheaper than storing and writing it, and saves 4 bytes per pair.
- **What data types?** Booleans for $A$, `int16` for $C$, and `float64` where precision actually matters: the row sums.
- **Can the steps be rearranged?** Yes: decomposing the joint distribution into a marginal and a conditional, and updating $C$ and $R$ incrementally, turns an $\mathcal{O}(n^{3})$ step into an $\mathcal{O}(n)$ one, which can then be fused into a single persistent kernel.

None of these tricks are particularly exotic on their own, but combined, they turn a week of compute per subject into about a minute. This makes it possible to map the full parameter landscape for every subject of a cohort, at high resolution and with repeats, rather than sparsely searching it.

There's still room for improvement: beyond $n=2000$, whole rows no longer fit comfortably in registers, and the kernel would benefit from processing rows in tiles. The same design also extends to other wiring rules used in the literature, such as the additive rule of Oldham et al., which requires maintaining per-row maxima on top of the row sums.

The code is available at [FlashGNM](https://github.com/RPegoud/FlashGNM).
