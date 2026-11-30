## Intro
What are the brain's economics? What rules govern its growth? How do different regions connect and why do we observe clusters of dense connections? These are questions that generative network models try to answer. By simulating connectomes (brain connection maps) one connection at a time according to a pre-determined wiring rule, neuroscientists attempt to find equations and parameters able to generate brain-like graphs. This requires running many simulations over a grid of hyperparameters to identify the best fit. 

In this article, I'll walk through how I optimised the generation algorithm to enable massively parallel simulations. Expect algorithm reshaping, persistant Triton kernels and memory optimisation!
## Algorithm
In order to simulate a connectome, we add connections to an adjacency matrix iteratively, starting from an empty graph or a small seed graph (for instance the 20 most common connections observed in subjects).
At each step, we sample a new edge according to:
$$
\Pr(i,j) = D_{ij}^{\eta}\cdot K_{ij}^{\gamma}
$$
Where $D$ is the Euclidian distance between brain regions $i$ and $j$ and $K$ represents a non-geometric relationship between $i$ and $j$. The hyperparameter $\eta$ describes a preference towards the formation of short ($\eta <0$) or long ($\eta>0$) connections while $\gamma$ defines the relative importance of non-geometric relationships in the wiring probability.
In most works, $K$ is the homophily, a measure of how similar the neighbourhoods of two regions are. It is maximised when two regions share the same connections:
$$
K_{ij} = \frac{C_{ij}}{\frac{1}{2}(\text{deg}_{i} + \text{deg}_{j}) - A_{ij}}
$$
Here $C_{ij}$ counts the number of neighbours common to $i$ and $j$, ${} A_{ij}$ is the adjacency matrix and $\text{deg}_{x}$ is the number of connections of node $x$. The denominator is thus the  average degree of nodes $i$ and $j$ minus one if they're already connected.

In practice, we sample edges until our generated connectome has as many connections as the human connectome we are comparing it with. I'll leave the details of this evaluation out for this article, just know that we compare the statistics and graph properties of both networks and select the $(\eta, \gamma)$ pair with the best fit.

![presentation/output/maintainer.mp4]

## Reference Implementation
In this section, we'll use the [GNM toolbox](https://github.com/EdwardJamesYoung/GenerativeNetworkModels) implementation as a reference, more precisely the [binary GNM](https://generative-network-models-toolbox.readthedocs.io/en/latest/understanding-gnms/binary-gnms/) variant.

The algorithm goes as follows:
$$
\begin{align}
\text{for T steps}&: \\
&1. \space C \leftarrow A^{T}A \\
&2. \space K_{ij} \leftarrow C_{ij} / \frac{1}{2}(\text{deg}_{i} + \text{deg}_{j} - 2A_{ij}) \\
&3. \space P \leftarrow D^{\eta} \odot K^{\gamma} + \epsilon \\
&4. \space (i,j)\sim P / \sum_{kl} P_{kl} \text{ over all }
 n^{2} \\
&5. \space A_{ij} = A_{ji} \leftarrow 1 \\
&6. \space \text{deg}_{i} \leftarrow \text{deg}_{i} + 1, \text{deg}_{j} \leftarrow \text{deg}_{j} + 1, 
\end{align}
$$
The runtime of this algorithm scales with $\mathcal{O}(n^{3})$ because of the matrix multiplication in step $1$ while steps $2, 3, 4$ have quadratic complexity $\mathcal{O}(n^{2})$.

When attempting to optimise an algorithm like, it helps to reason through the following checklist:
- What variables need to be stored? Can they be recomputed instead?
- What is the adequate data type for each variable?
- Are the steps strictly sequential or can they be rearranged advantageously?

This algorithm has two parts, sampling a new edge according to $P$ and updating matrices $A$, $C$ and $P$.

## Sampling
At each step, the next edge is sampled from the joint distribution $\Pr(i,j)$. The reference implements this by flattening the $P$ matrix into an $n^{2}$-dimensional vector and calling `torch.multinomial` on it.
This step is $\mathcal{O}(n^{2})$, is there a more efficient way to proceed?
You might remember that every joint probability can be decomposed into the product of a marginal and a conditional probability:
$$
\Pr(i,j) = \Pr(i)\Pr(j |i)
$$
Intuitively, this is equivalent to sampling a row $i$, then a column $j$ conditioned on $i$. 
Let $R_{i}$ be the sum of row $i$ in $P$ and $S$ be the total sum of $P$, we can develop the marginal and conditional as follows:
$$
\begin{align}
\Pr(i) &= \frac{\sum_{j}P_{ij}}{\sum_{ij}P_{ij}}  = \frac{R_{i}}{S} \\ \\
\Pr(j|i) = \frac{\Pr(i,j)}{\Pr(i)} &= \frac{P_{ij}/S}{R_{i} / S} = \frac{P_{ij}}{R_{i}}
\end{align}
$$
Each of these steps involves normalising and sampling from an $n$-dimensional vector (a row and a column of $P$). In practice, we can skip the normalisation step by using the inverse CDF trick and draw $i\sim R$ and $j\sim P_{i, \cdot}$. This replaces one $\mathcal{O}(n^{2})$ pass by two $\mathcal{O}(n)$ steps.

## Updates
After sampling the new edge, we need to update $A$, $C$, $P$, the row sums $R$ and the node degrees $deg$.
The reference recomputes $C$, $K$, and $P$ at every time step, which amounts to one $\mathcal{O}(n^{3})$ operation and two $\mathcal{O}(n^{2})$ ones.
However, we have seen in the previous section that to sample $i$ and $j$, we only need $P_{ij}$