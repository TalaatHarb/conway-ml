# conway-ml

Learn a reverse Conway's Game of Life solver on toroidal (wraparound) boards by
combining a **2-step lookback multi-scale neural guesser**, a **neural-guided
exact uint64 bitset toroidal row-transfer solver**, and an **exact O(HW)
local-flip-aware neural reconciler**.

Why single-pass CNNs fail to produce valid predecessors:
Life is many-to-one, so a feed-forward CNN averages across multiple valid
predecessors and cannot inspect or repair discrete forward mismatches.

How the upgraded `ReverseLifeReconciler` + `BitsetToroidalSolver` solves this:
1. **2-Step lookback secondary input (`lookback_blocks`):** A circular
   multi-scale subnetwork first predicts a rough estimate of `S_{t-2}` from
   `S_t`, evolves it through differentiable soft Life (`life_probabilities`),
   and feeds `[S_t, density, P(S_{t-2}), soft_Life(P(S_{t-2}))]` into the main
   1-step guesser. Training on mixed trajectories (`--dataset mixed`) with
   dihedral `D4` symmetry augmentation steers predictions away from Garden-of-Eden
   dead ends and improves multi-step backward survival.
2. **Neural-guided exact bitset toroidal row-transfer (`BitsetToroidalSolver`):**
   For grids with `min(H, W) <= 12`, precomputes an L1-cache-friendly
   `(W, 24, ceil(2^W/64))` uint64 mask table so finding all exact valid next
   rows reduces to `W` bitwise ANDs. The neural guesser selects the lowest-entropy
   anchor rows/columns, orders candidate anchor bitstrings by neural likelihood,
   and scores the transfer beam — giving >3x higher validity and >2.5x faster
   solving than blind search.
3. **Exact local 1-pixel flip evaluation & reconciliation (`reconcile`):**
   Any board not solved by bitset transfer (or grids larger than width 12)
   seamlessly falls back to `local_flip_deltas` (`O(HW)` exact global Hamming
   error deltas), conflict-free circular 5x5 NMS (`reconcile_useful_flips`),
   and the local-flip-aware neural reconciler with targeted 5x5 LNS.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --epochs 30 --checkpoint reverse_life.pt
```

### GPU / CUDA Performance
`main.py` automatically uses CUDA when available, enabling `cudnn.benchmark`,
`pin_memory`, `non_blocking` transfers, and CUDA automatic mixed precision
(AMP, with `life_probabilities` and BCE losses kept in `float32` for stability;
pass `--no-amp` to disable or `--device cpu` to force CPU).

> **Note:** PyPI's default Windows `torch` wheel is CPU-only. If you have an
> NVIDIA GPU (and ~7 GB free disk space), install CUDA-enabled PyTorch with:
> ```powershell
> .\.venv\Scripts\python.exe -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu126 torch
> ```

### Saving, Resuming, and Evaluating Checkpoints
- `--checkpoint PATH`: Save the best validation model weights and architecture
  metadata atomically to `PATH`.
- `--load-checkpoint PATH`: Load a saved `ReverseLifeReconciler` checkpoint to
  continue training (preserving the checkpoint's baseline validation score so
  fine-tuning will not regress it) or run evaluation. Architecture dimensions
  (`channels`, `guess_blocks`, `reconcile_blocks`, `lookback_blocks`) are
  restored automatically.
- `--eval-only`: Skip training and evaluate/predict directly from
  `--load-checkpoint`.
- `--solver {hybrid,reconcile,bitset}`: Choose hybrid neural-guided bitset +
  reconcile fallback (default), pure local-flip reconcile, or bitset only.
- `--dataset {mixed,random,patterns}`: Choose training distribution (default:
  `mixed`, combining random soups and 15 classic Game of Life motifs).

Train from scratch and save a checkpoint (run this first if an older legacy
`reverse_life.pt` from before `ReverseLifeReconciler` exists):
```powershell
.\.venv\Scripts\python.exe main.py --epochs 30 --checkpoint reverse_life.pt
```

Resume training from a checkpoint and overwrite that same checkpoint when done:
```powershell
.\.venv\Scripts\python.exe main.py --load-checkpoint reverse_life.pt --checkpoint reverse_life.pt --epochs 15 --lr 0.001
```

Inference / evaluate a saved checkpoint without retraining (add `--plot` to
visualize the predicted board, or `--solver reconcile` / `--solver bitset` to
compare solvers; `hybrid` is default):
```powershell
.\.venv\Scripts\python.exe main.py --load-checkpoint reverse_life.pt --eval-only
```

### Realistic Pattern Dataset & Benchmarks
In addition to dense 30%-alive random soups (`Random 30%-alive`), `main.py`
evaluates on realistic Game of Life constructions built from 15 classic motifs
(still lifes: block, beehive, loaf, boat, tub; oscillators: blinker, toad,
beacon; spaceships: glider, LWSS; methuselahs: R-pentomino, diehard, acorn,
B-heptomino, Pi-heptomino) placed with random rotations/reflections and 0–3
warmup steps, plus a **5-step exact backward rollback** test (`t -> t-5`).

Reported metrics:

| Metric | Meaning |
| --- | --- |
| `predecessor_accuracy` | Cell agreement with the sampled original board |
| `mse` | Mean squared error of initial guesser probabilities |
| `forward_accuracy` | Cell agreement after evolving the predicted binary predecessor |
| `valid_predecessor_rate` | Fraction of predicted boards that reproduce the entire input exactly |
| `avg_forward_errors` | Average mismatched cells per board after evolving forward |

CPU benchmark comparison on 200 held-out 10x10 boards per suite (seed 42):

| Model / Solver | Random 30%-Alive Valid | Realistic Patterns (2–4 motifs) Valid | Dense Patterns (5–8 motifs) Valid | Avg Errors (Random) |
| --- | --- | --- | --- | --- |
| Original 3-layer CNN | 0.0% | — | — | 29.36 |
| Single-pass Residual CNN | 0.0% | — | — | 23.96 |
| Previous `ReverseLifeReconciler` (`reconcile`, 96 steps / 8 restarts) | 35.5% | 94.5% | 72.0% | 1.29 |
| Previous `ReverseLifeReconciler` (`reconcile`, 120 steps / 16 restarts) | 50.0% | — | — | 0.94 |
| Blind Bitset Row-Transfer (no neural guidance, `r0=32, B=1024`) | 26.5% | — | — | 19.49 |
| **New `ReverseLifeReconciler` (`lookback=3`, mixed, 10 epochs) + `hybrid` solver** | **97.0%** (99.92% fwd) | **100.0%** (93.74% cell acc) | **99.5%** (99.99% fwd) | **0.09** |

5-step exact backward chain rollback on 100 realistic pattern trajectories (`S_t -> S_{t-k}` replaying forward to `S_t` with zero errors):

| Model | `t-1` | `t-2` | `t-3` | `t-4` | `t-5` |
| --- | --- | --- | --- | --- | --- |
| Random-only baseline + Bitset | 100.0% | 98.0% | 92.0% | 82.0% | 64.0% |
| **New mixed 2-step lookback + `hybrid`** | **100.0%** | **100.0%** | **95.0%** | **85.0%** | **78.0%** |

Run unit tests with:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
