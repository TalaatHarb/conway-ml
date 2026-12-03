import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def generate_grid(size, prob_alive=0.3):
    """Generate a random binary board."""
    return (np.random.rand(size, size) < prob_alive).astype(np.int64)


def next_state(grid):
    """Apply Conway's rules with toroidal (wraparound) boundaries."""
    neighbors = sum(
        np.roll(grid, (row, col), axis=(0, 1))
        for row in (-1, 0, 1)
        for col in (-1, 0, 1)
        if (row, col) != (0, 0)
    )
    return ((neighbors == 3) | ((grid == 1) & (neighbors == 2))).astype(
        grid.dtype
    )


def generate_dataset(num_samples, grid_size):
    if num_samples <= 0 or grid_size < 3:
        raise ValueError("Use a positive sample count and a grid size of at least 3.")
    dataset = []
    for _ in range(num_samples):
        grid = generate_grid(grid_size)
        dataset.append((next_state(grid), grid))
    return dataset


class GameOfLifeDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        next_grid, current_grid = self.dataset[idx]
        return (
            torch.tensor(next_grid, dtype=torch.float32),
            torch.tensor(current_grid, dtype=torch.float32),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="circular"),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="circular"),
            nn.GroupNorm(1, channels),
        )

    def forward(self, x):
        return F.gelu(x + self.layers(x))


class ReverseCNN(nn.Module):
    """Fully convolutional residual inverse model; returns predecessor logits."""

    def __init__(self, channels=64, blocks=3):
        super().__init__()
        if channels <= 0 or blocks < 1:
            raise ValueError("channels and blocks must be positive.")
        self.layers = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
            *(ResidualBlock(channels) for _ in range(blocks)),
            nn.Conv2d(channels, 1, 1),
        )

    def forward(self, x):
        return self.layers(x)


def life_probabilities(probabilities):
    """Exact next-cell probabilities assuming independent predecessor cells.

    Binary inputs reproduce Conway's rules exactly. For soft inputs, compute
    the probability of exactly two or three living neighbors without rounding,
    so gradients can flow back into the inverse model.
    """
    counts = [torch.ones_like(probabilities)] + [
        torch.zeros_like(probabilities) for _ in range(3)
    ]
    for row in (-1, 0, 1):
        for col in (-1, 0, 1):
            if (row, col) == (0, 0):
                continue
            neighbor = torch.roll(probabilities, (row, col), dims=(-2, -1))
            counts = [
                counts[0] * (1 - neighbor),
                *(
                    counts[k] * (1 - neighbor) + counts[k - 1] * neighbor
                    for k in range(1, 4)
                ),
            ]
    return counts[3] + probabilities * counts[2]


def reverse_loss(logits, current_grid, next_grid, consistency_weight=0.2):
    reconstruction = F.binary_cross_entropy_with_logits(logits, current_grid)
    next_probabilities = life_probabilities(logits.sigmoid())
    consistency = F.binary_cross_entropy(
        next_probabilities.clamp(1e-6, 1 - 1e-6), next_grid
    )
    return reconstruction + consistency_weight * consistency


def evaluate_model(model, dataloader):
    """Measure recovery and validity of thresholded predecessors on unseen data."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    totals = {
        "predecessor_accuracy": 0.0,
        "mse": 0.0,
        "forward_accuracy": 0.0,
        "valid_predecessor_rate": 0.0,
    }
    total_samples = 0
    with torch.no_grad():
        for next_grid, current_grid in dataloader:
            next_grid = next_grid.unsqueeze(1).to(device)
            current_grid = current_grid.unsqueeze(1).to(device)
            probabilities = model(next_grid).sigmoid()
            predicted = (probabilities > 0.5).float()
            evolved = life_probabilities(predicted)
            batch_size = next_grid.size(0)
            totals["predecessor_accuracy"] += (
                (predicted == current_grid).float().mean().item() * batch_size
            )
            totals["mse"] += (
                F.mse_loss(probabilities, current_grid).item() * batch_size
            )
            matches = evolved == next_grid
            totals["forward_accuracy"] += (
                matches.float().mean().item() * batch_size
            )
            totals["valid_predecessor_rate"] += (
                matches.flatten(1).all(dim=1).sum().item()
            )
            total_samples += batch_size
    model.train(was_training)
    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty dataloader.")
    return {name: value / total_samples for name, value in totals.items()}


def train_model(
    model,
    dataloader,
    epochs=10,
    lr=0.001,
    validation_dataloader=None,
    consistency_weight=0.2,
):
    if epochs <= 0 or lr <= 0 or consistency_weight < 0:
        raise ValueError("epochs/lr must be positive; consistency_weight nonnegative.")
    if len(dataloader) == 0:
        raise ValueError("Cannot train with an empty dataloader.")
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_score = -1.0
    best_state = None
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for next_grid, current_grid in dataloader:
            next_grid = next_grid.unsqueeze(1).to(device)
            current_grid = current_grid.unsqueeze(1).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = reverse_loss(
                model(next_grid), current_grid, next_grid, consistency_weight
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * next_grid.size(0)
            total_samples += next_grid.size(0)
        scheduler.step()
        metrics = {"loss": total_loss / total_samples}
        message = f"Epoch {epoch + 1}/{epochs}, loss: {metrics['loss']:.4f}"
        if validation_dataloader is not None:
            metrics.update(evaluate_model(model, validation_dataloader))
            score = metrics["forward_accuracy"]
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
            message += (
                f", validation forward accuracy: {score:.4f}"
                f", valid boards: {metrics['valid_predecessor_rate']:.4f}"
            )
        history.append(metrics)
        print(message)
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def visualize_sequence(sequence):
    """Visualize boards and navigate using arrow keys."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    idx = [0]

    def update_plot(event):
        if event.key == "right":
            idx[0] = (idx[0] + 1) % len(sequence)
        elif event.key == "left":
            idx[0] = (idx[0] - 1) % len(sequence)
        ax.clear()
        ax.imshow(sequence[idx[0]], cmap="binary", vmin=0, vmax=1)
        ax.set_title(f"Board {idx[0]}")
        plt.draw()

    fig.canvas.mpl_connect("key_press_event", update_plot)
    ax.imshow(sequence[0], cmap="binary", vmin=0, vmax=1)
    ax.set_title("Board 0")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Learn a one-step inverse of Life.")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--consistency-weight", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", help="Optional path to save trained weights.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.samples < 10 or args.grid_size < 3 or args.batch_size < 1:
        parser.error("Need at least 10 samples, grid size >= 3, and batch size >= 1.")
    if args.epochs < 1 or args.lr <= 0 or args.consistency_weight < 0:
        parser.error("epochs/lr must be positive; consistency-weight nonnegative.")
    if args.channels < 1 or args.blocks < 1:
        parser.error("channels and blocks must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    print(f"Generating {args.samples} samples; device: {device}")
    dataset = generate_dataset(args.samples, args.grid_size)
    train_end = int(args.samples * 0.8)
    validation_end = int(args.samples * 0.9)
    train_loader = DataLoader(
        GameOfLifeDataset(dataset[:train_end]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        GameOfLifeDataset(dataset[train_end:validation_end]),
        batch_size=args.batch_size,
    )
    test_loader = DataLoader(
        GameOfLifeDataset(dataset[validation_end:]), batch_size=args.batch_size
    )
    model = ReverseCNN(args.channels, args.blocks).to(device)
    train_model(
        model,
        train_loader,
        epochs=args.epochs,
        lr=args.lr,
        validation_dataloader=validation_loader,
        consistency_weight=args.consistency_weight,
    )
    print("\nHeld-out test metrics (best validation model):")
    for name, value in evaluate_model(model, test_loader).items():
        print(f"{name}: {value:.4f}")
    if args.checkpoint:
        torch.save(
            {"model_state_dict": model.state_dict(), "config": vars(args)},
            args.checkpoint,
        )
        print(f"Saved model to {args.checkpoint}")

    test_next_grid, test_current_grid = dataset[validation_end]
    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor(
            test_next_grid, dtype=torch.float32, device=device
        )[None, None]
        predicted = (model(input_tensor).sigmoid() > 0.5)[0, 0].cpu().numpy()
    print("\nNext board (input):\n", test_next_grid)
    print("Original predecessor:\n", test_current_grid)
    print("Predicted predecessor:\n", predicted.astype(int))
    print("Predicted predecessor evolved forward:\n", next_state(predicted).astype(int))
    if args.plot:
        visualize_sequence(
            [test_current_grid, test_next_grid, predicted, next_state(predicted)]
        )


if __name__ == "__main__":
    main()
