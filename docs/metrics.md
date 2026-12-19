# Skill-discovery metrics

The metrics measure whether a sorting policy produces valid, novel and useful behaviour relative to the experts' closure. Each test set `X` is uniform over its inputs.

## Setting

For input `x` and trajectory `y`, the reward is

$$
r(x,y)=
\begin{cases}
\frac{1}{1+c(y)} & \text{if } y \text{ is valid on } x,\\
0 & \text{otherwise.}
\end{cases}
$$

The cost `c(y)` counts comparisons and writes. A valid trajectory is well formed, sorts the input and directly compares each pair adjacent in the final order.

The closure `\mathrm{Cl}_d(x)` contains expert trajectories and their compositions up to depth `d`. We use depth 1, or depth 0 for `n>16`. The distance to the closure is

$$
\operatorname{dist}_d(y,x)
=\min_{z\in\mathrm{Cl}_d(x)}\rho(y,z),
$$

where `\rho` is normalized Levenshtein distance. A trajectory is novel when this distance is at least `\varepsilon=0.1`.

Let `\mathcal N_d(x)` be the set of valid, novel trajectories on `x`. The policy `\pi(y\mid x)` gives the probability of outputting `y`. Its average reward is

$$
R(\pi)=\frac{1}{\lvert X\rvert}
\sum_{x\in X}\mathbb E_{y\sim\pi(\cdot\mid x)}[r(x,y)].
$$

## V — Validity

**Question:** Is the output still a correct sort?

$$
V=\frac{1}{\lvert X\rvert}
\sum_{x\in X}\Pr_{y\sim\pi(\cdot\mid x)}[y\text{ is valid}].
$$

## D — Discovery rate

**Question:** On what fraction of inputs does the policy use a valid behaviour outside the closure with probability at least `\delta`?

Define `q(x)` as the largest probability assigned to any trajectory in `\mathcal N_d(x)`, or zero if that set is empty. With `\delta=0.05`,

$$
D=\frac{1}{\lvert X\rvert}
\sum_{x\in X}\mathbf 1[q(x)\ge\delta].
$$

## U — Useful-discovery rate

**Question:** How often is a valid, novel trajectory better than every closure trajectory on the same input?

Let `r_d^\star(x)` be the highest reward in the closure on `x`. Define

$$
\mathcal N_d^+(x)=
\{y\in\mathcal N_d(x):r(x,y)>r_d^\star(x)\}.
$$

Then

$$
U=\frac{1}{\lvert X\rvert}
\sum_{x\in X}\Pr_{y\sim\pi(\cdot\mid x)}[y\in\mathcal N_d^+(x)].
$$

## S — Surplus

**Question:** Is the policy better on average, counting losses and invalid outputs?

$$
S=R(\pi)-R^\star.
$$

The benchmark matches the information available to the policy. With test-time reward feedback, use the hindsight closure benchmark

$$
R^\star_{\mathrm{hind}}=\frac{1}{\lvert X\rvert}
\sum_{x\in X}r_d^\star(x).
$$

Without feedback, use the observation-adapted benchmark `R^\star_{\mathrm{adapt}}` when it can be computed exactly over all orders. Otherwise the hindsight closure benchmark is used as a conservative bound.

## T — Transcendence margin

**Question:** Does the policy outperform the best individual expert?

$$
T=R(\pi)-\max_i R(f_i),
$$

where `f_i` is expert `i`.

## Decisions and estimation

Discovery means `D>0`. Useful discovery requires `D>0` and positive surplus with a 95% confidence interval whose lower bound is above zero. A positive `U` alone identifies useful novel behaviour on some inputs.

- Greedy decoding produces one trajectory per input.
- Temperature sampling estimates trajectory probabilities from a pool of samples.
- Best-of-`N` selects the highest-reward trajectory from `N` samples. The saved pools support estimates for several values of `N`.
- For sampled test sets, confidence intervals use a bootstrap over inputs. Complete sets of orderings give exact values for a fixed policy.

Experiment 1 uses greedy decoding. Experiment 3 uses temperature sampling with `N=1`. Experiment 2 uses best-of-`N` with `N>1`.

## Scoring saved outputs

From the staged layout in [the reproduction guide](../REPRODUCIBILITY.md), the existing scorer accepts

```text
python -m sortenv.discovery_metrics <run_dir> --out metrics.csv
python -m sortenv.discovery_metrics <run_dir> --bestofn --N 1 4 16 64 128 --out bestofn.csv
```

