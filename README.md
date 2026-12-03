# conway-ml

Learn a one-step inverse of Conway's Game of Life on toroidal (wraparound)
boards. A residual CNN with circular padding uses a larger receptive field than
the original three-layer CNN, without introducing artificial dead boundaries.
It outputs logits and trains with stable binary cross-entropy plus a
differentiable forward-Life consistency loss. The forward loss computes exact
next-cell probabilities under an independent-cell approximation; thresholded
predictions are evaluated with the actual binary rules.

Life is not invertible: several predecessors can produce the same next board.
Recovering the original board is therefore not always possible. This model
predicts one candidate, not a guaranteed valid inverse. The soft consistency
loss encourages validity but cannot guarantee it after thresholding.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --epochs 50 --checkpoint reverse_life.pt
```

Defaults: 5,000 random 10x10 boards (30% alive), an 80/10/10 train/validation/test
split, 64 feature channels, and three residual blocks. The best validation
forward-accuracy model is restored before evaluating the untouched test split.
CUDA is selected automatically when available; use `--device cpu` to override.
Use `--plot` for an interactive view of the example boards, or `--help` for
training options. Importing `main` does not launch training or plotting.

Reported metrics:

| Metric | Meaning |
| --- | --- |
| `predecessor_accuracy` | Cell agreement with the sampled original board |
| `mse` | Mean squared error of predecessor probabilities |
| `forward_accuracy` | Cell agreement after evolving the predicted binary predecessor |
| `valid_predecessor_rate` | Fraction of predicted boards that reproduce the entire input exactly |

In a short CPU comparison (seed 42, 2,000 samples, 15 epochs, 200 held-out test
boards), forward cell accuracy increased from 70.64% for the original CNN to
76.04% for the default residual model. Both models were selected by validation
forward accuracy; the original used its Adam/BCE training recipe and the new
model used the recipe above. Neither produced an entirely valid test predecessor
in that run. This is one short comparison, not a convergence or multi-seed study;
results apply to the random-board distribution used for training.

Run focused checks with
`.\.venv\Scripts\python.exe -m unittest discover -s tests`.
