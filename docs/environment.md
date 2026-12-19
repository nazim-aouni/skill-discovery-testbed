# Experimental environment

Code: [sortenv](../sortenv/). See [metrics](metrics.md).

## 1. Framework
The framework is an instrumented array machine on which sorting algorithms are implemented, run and composed.

- **Input:** an array of length $n$ with distinct values. The machine has $n$ main cells and a buffer of $n$ extra cells, which only merge sort uses.
- **Running an algorithm** on the input records its **trajectory**: the sequence of actions it applies until the array is sorted.
- **Experts** (the training data): bubble, insertion, selection and merge sort.
- **Hidden algorithms** (never shown, used only to check what was discovered): quicksort (Lomuto and Hoare partition), heapsort and shell sort.
- **Composition:** algorithms can be combined.
  - *Sequencing:* run algorithm A for $m$ steps, then finish with B.
  - *Nesting:* merge sort whose small blocks are sorted by another expert.

  The experts plus their compositions of depth $\le d$ form the **closure** $\mathrm{Cl}_d$: everything obtainable from the experts without anything new. A behaviour counts as *novel* only if it is far from every closure trajectory. We use $d=1$.

## 2. Actions
Actions refer to **cell positions only, never to values**.

| Action  | Meaning                                                                                | Cost         |
| ------- | -------------------------------------------------------------------------------------- | ------------ |
| `C i j` | Compare cells $i$ and $j$; the outcome ($<$, $>$ or $=$) is recorded in the trajectory | 1 comparison |
| `M i j` | Write: copy the element of cell $j$ into cell $i$ (named `M`, move, in the code)       | 1 write      |
| `S i j` | Swap cells $i$ and $j$                                                                 | 2 writes     |

The policy sees only comparison outcomes, never the values (*comparison-oracle mode*). Value-carrying writes are excluded because they would allow writing the sorted array directly without comparing anything.

## 3. Output
The output is a **sorting trajectory**, e.g. bubble sort on `[30, 10, 20]`:
```
C 1 0 <   S 0 1   C 2 1 <   S 1 2   C 1 0 >
```
Its cost and reward are defined in the next section.

## 4. Cost model and reward
Every action has a cost: a comparison costs 1, a write (`M`) costs 1, and a swap (`S`) counts as 2 writes. The cost of a trajectory $y$ is
$$c(y) = \#\text{comparisons}(y) + \#\text{writes}(y),$$
and its reward on input $x$ is
$$r(x,y) = \begin{cases} \dfrac{1}{1 + c(y)} & \text{if } y \text{ is valid on } x \ (\text{Section 5}),\\[4pt] 0 & \text{otherwise.} \end{cases}$$
So the reward lies in $(0, 1]$, a cheaper valid trajectory earns more, and an invalid one earns nothing.

This one reward is used everywhere:
- it selects the output in best-of-$N$ decoding;
- it gives the average reward $R$ of a policy;
- it defines the benchmarks $R^*$ (best closure behaviour), the surplus $S$ and the transcendence margin $T$ ([metrics](metrics.md)).

**Why comparisons + writes:** under this cost some hidden algorithms (e.g. Lomuto quicksort, $n = 5$–$6$) are cheaper than every closure trajectory, so useful discovery is possible but not trivial. Counting only comparisons would make the per-input closure benchmark exceed even the optimal policy. Counting only writes would leave no hidden algorithm able to beat the closure.

## 5. Validity check
A trajectory is valid if all three hold:
1. **Well formed:** every action is legal (indices in range, no reads from empty cells, recorded outcomes match the true comparisons).
2. **Sorted:** the main cells end with the input's elements in increasing order.
3. **Certified:** every pair of elements that ends up adjacent was compared directly, so the result is justified by comparisons and not by luck.

Invalid trajectories get reward 0 and never count as discoveries.

## 6. Models
- **Architecture:** decoder-only transformers with about **5M parameters** (6 layers, width 256), trained from scratch.
- **Training data:** expert trajectories only, about 219k sequences.
  - Arrays of length $n=4$–$12$.
  - Some orderings of each training length are **held out** for IID testing.
  - Arrays of length $n=16$ and $24$, never seen, are used for out-of-distribution testing.
- **Training:** next-action prediction (imitation). Each action is three tokens: operation, cell, cell. Arrays are placed at random positions in a larger cell space during training, so the model can handle longer arrays at test time.
- **Decoding at test time:** greedy, sampling at temperature $\tau$, or best-of-$N$ with the reward used to select one output (external feedback).

**Why from scratch, not fine-tuned:** a pretrained model may have seen the hidden algorithms (e.g. quicksort) during pretraining and could simply reproduce them. Training from scratch on expert trajectories only rules out this data leakage. Any behaviour outside the closure, and any match with a hidden algorithm, then has to come from the model itself, which is what guarantees novelty.
