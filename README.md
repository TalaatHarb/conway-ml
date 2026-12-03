# conway-ml

Learn a one-step inverse of Conway's Game of Life on toroidal (wraparound)
boards by combining a **multi-scale neural guesser**, an **exact O(HW) local
1-pixel flip analyzer**, and a **local-flip-aware neural reconciler**.

Why single-pass CNNs fail to produce valid predecessors:
Life is many-to-one, so a feed-forward CNN averages across multiple valid
predecessors and cannot inspect or repair discrete forward mismatches.

How `ReverseLifeReconciler` solves this:
1. **Wider-than-3x3 multi-scale context:** Circular residual blocks fuse 3x3
   (dilation 1) and dilated (dilation 2) wraparound convolutions so each module
   sees across the board without artificial dead boundaries.
2. **Exact local 1-pixel flip evaluation (`local_flip_deltas`):** Flipping cell
   `(r, c)` only affects its 3x3 forward footprint. Exploiting that locality,
   exact global Hamming error deltas (`delta_e`) for all `H x W` single-pixel
   flips are computed simultaneously in `O(HW)` circular operations.
3. **Conflict-free useful flip accumulation (`reconcile_useful_flips`):** Two
   flips at Chebyshev distance `>= 3` have disjoint 3x3 forward footprints.
   Circular 5x5 non-maximum suppression accumulates a maximal non-conflicting
   batch of strictly useful flips (`delta_e < 0`) each round, prioritized by the
   neural reconciler.
4. **Neural guess & local-minimum reconciliation (`reconcile`):** A trained
   neural flip reconciler—supervised on localized 5x5 patch-corrupted local
   minima with error-zone loss weighting—inspects signed forward errors,
   `delta_e`, useful and neutral flip masks, 3x3/5x5 error density, and Conway
   neighbor-count regimes (`n = 1, 2, 3, >= 4`). When single-pixel useful flips
   stall, it proposes coordinated flips in active 3x3/5x5 error zones, locks
   escape flips during the following useful-flip cascade, and applies targeted
   5x5 neural patch ruin-and-recreate around stubborn residual errors without
   disturbing already-valid regions.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --epochs 30 --checkpoint reverse_life.pt
```

Saving, resuming, and evaluating checkpoints:
- `--checkpoint PATH`: Save the best validation model weights and architecture
  metadata atomically to `PATH`.
- `--load-checkpoint PATH`: Load a saved `ReverseLifeReconciler` checkpoint to
  continue training (preserving the checkpoint's baseline validation score so
  fine-tuning will not regress it) or run evaluation. Architecture dimensions
  (`channels`, `guess_blocks`, `reconcile_blocks`) are restored automatically.
- `--eval-only`: Skip training and evaluate/predict directly from
  `--load-checkpoint`.

Resume training from a checkpoint and overwrite that same checkpoint when done:
```powershell
.\.venv\Scripts\python.exe main.py --load-checkpoint reverse_life.pt --checkpoint reverse_life.pt --epochs 15 --lr 0.001
```

Evaluate a saved checkpoint without retraining:
```powershell
.\.venv\Scripts\python.exe main.py --load-checkpoint reverse_life.pt --eval-only --reconcile-steps 120 --restarts 16
```

Defaults: 5,000 random 10x10 boards (30% alive), an 80/10/10 train/validation/test
split, 64 channels, 3 guesser blocks, 2 reconciler blocks, 96 reconciliation
steps, and 8 parallel restarts. The best validation checkpoint (by valid board
rate, then forward accuracy) is restored before evaluating the test split.
CUDA is selected automatically when available; use `--device cpu` to override,
`--plot` to view example boards, or `--help` for all options.

Reported metrics:

| Metric | Meaning |
| --- | --- |
| `predecessor_accuracy` | Cell agreement with the sampled original board |
| `mse` | Mean squared error of initial guesser probabilities |
| `forward_accuracy` | Cell agreement after evolving the predicted binary predecessor |
| `valid_predecessor_rate` | Fraction of predicted boards that reproduce the entire input exactly |
| `avg_forward_errors` | Average mismatched cells per board after evolving forward |

Short CPU comparison (seed 42, 2,000 samples, 15 epochs, 200 held-out 10x10
test boards, 48 channels):

| Model / Mode | Forward Accuracy | Valid Boards | Avg Errors / 100 |
| --- | --- | --- | --- |
| Original 3-layer CNN | 70.64% | 0.0% | 29.36 |
| Single-pass Residual CNN | 76.04% | 0.0% | 23.96 |
| `ReverseLifeReconciler` (initial guess only) | 75.87% | 0.0% | 24.13 |
| `ReverseLifeReconciler` (96 steps, 8 restarts) | 98.71% | 35.5% | 1.29 |
| `ReverseLifeReconciler` (120 steps, 16 restarts) | 99.07% | 50.0% | 0.94 |

Run focused unit tests with:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
