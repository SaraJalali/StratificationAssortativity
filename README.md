# Stratification Assortativity (StA)

Code and data for:

> Z. S. Jalali, J. Introne, S. Soundarajan. *Social stratification in networks: insights from co-authorship networks.* J. R. Soc. Interface 20: 20220555 (2023). https://doi.org/10.1098/rsif.2022.0555

- `Code/StA.py` — `stratificationAssortativity(G, class_num)` computes StA for given classes; `maxStrat(G, numberOfClasses)` finds class boundaries and returns the resulting StA. Node attributes: `att` (integer score, e.g. h-index) and `groups` (class label).
- `Dataset/` — co-authorship snapshots per field and year (`*_edges.csv`, `*_hindex.csv`).

## Errata

The following corrections apply to the formulas in the paper (main text §3.2.2) and its supplementary appendix. The code in this repository implements the corrected versions below. We thank Andrew Perez and Theodora Moldovan for identifying these issues.

### 1. Observed stratification score $S_{\mathrm{strat}}$

The sums over edges belong inside the numerator and denominator of each class term, not around the ratio. For each class $c_i$, an edge contributes similarity only if **both** endpoints are in $c_i$, and dissimilarity only if **exactly one** endpoint is in $c_i$ (edges with neither endpoint in $c_i$ are ignored):

$$
\mathrm{sim}_i(u,v)=\begin{cases} w(u,v) & u,v\in c_i\\ 0 & \text{otherwise}\end{cases}
\qquad
\mathrm{dissim}_i(u,v)=\begin{cases} 1-w(u,v) & \text{exactly one of } u,v\in c_i\\ 0 & \text{otherwise}\end{cases}
$$

$$
S_{\mathrm{strat}}(G)=\sum_{i=1}^{k}\frac{\sum_{(u,v)\in E}\mathrm{sim}_i(u,v)}{\sum_{(u,v)\in E}\mathrm{sim}_i(u,v)+\sum_{(u,v)\in E}\mathrm{dissim}_i(u,v)}
$$

where $w(u,v)=1-\frac{|s(u)-s(v)|}{\max(S)-\min(S)}$. A class whose denominator is zero contributes 0. Each class term lies in $[0,1]$, so $\mathrm{Max}(S_{\mathrm{strat}})=k$ and

$$
\mathrm{StA}(G)=\frac{S_{\mathrm{strat}}(G)-E[S_{\mathrm{strat}}]}{k-E[S_{\mathrm{strat}}]}.
$$

### 2. Expected score $E[S_{\mathrm{strat}}]$ as implemented

- $sw_u=\sum_{v\in N(u)} w(u,v)$ is the similarity-weighted degree of $u$, and $W=\sum_{x\in V} sw_x = 2\sum_{(u,v)\in E} w(u,v)$.
- The expected weight is $w'(u,v)=\dfrac{sw_u\, sw_v}{W}$ (the denominator is **not** squared; the squared denominator in the appendix is a typo).
- The expected score sums over **all unordered node pairs** $u\le v$ (including $u=v$), not only over observed edges. For pair $(u,v)$, $w'(u,v)$ is added to the numerator and denominator of the class term if $u,v$ are in the same class; otherwise $1-w'(u,v)$ is added to the denominators of both classes.

This term is a plug-in approximation rather than the exact expectation of the ratio. Following the same approach as the discrete and scalar assortativity coefficients that StA builds on, the expected configuration-model weights $w'(u,v)$ are substituted into the $S_{\mathrm{strat}}$ formula in place of the observed weights. Computing the exact expectation of a sum of ratios over all random graphs with a given weighted degree distribution is not tractable, so this plug-in reference is used instead. Within that construction, intra-class pairs contribute $w'(u,v)$, and inter-class pairs contribute $1-w'(u,v)$ as the counterpart of the observed dissimilarity term.

### 3. MaxStrat

Step 1 (dynamic programming over score intervals) maximizes the observed $S_{\mathrm{strat}}$ only, not $S_{\mathrm{strat}}-E[S_{\mathrm{strat}}]$ as stated in the appendix. Step 2 (moving boundary scores between adjacent classes) maximizes the full StA.

### 4. Code fix

In `stratificationAssortativity`, the class of node `v` was read before `v` was updated in the all-pairs loop for the expected score, so it used the class of the previously visited node. This is fixed. The change affects StA by at most about $10^{-4}$ on the co-authorship snapshots we re-ran.
