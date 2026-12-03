import argparse
import copy
import os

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


def neighbor_counts(grid):
    """Count the 8 wraparound neighbors for each cell in a (B, 1, H, W) tensor."""
    total = torch.zeros_like(grid)
    for row in (-1, 0, 1):
        for col in (-1, 0, 1):
            if (row, col) == (0, 0):
                continue
            total = total + torch.roll(grid, shifts=(row, col), dims=(-2, -1))
    return total


def local_flip_deltas(candidate, target):
    """Compute exact global Hamming error delta for every 1-pixel flip in O(HW).

    Flipping cell (r, c) only changes the 3x3 forward footprint around (r, c):
    cell (r, c) flips its own value while keeping its neighbor count, and its 8
    neighbors keep their values while shifting neighbor count by +1 or -1.
    """
    x_bin = (candidate > 0.5).float()
    neighbors = neighbor_counts(x_bin)
    forward = ((neighbors == 3) | ((x_bin > 0.5) & (neighbors == 2))).float()
    err_cur = (forward - target).abs()

    f_self = ((neighbors == 3) | ((x_bin < 0.5) & (neighbors == 2))).float()
    d_self = (f_self - target).abs() - err_cur

    n_plus = neighbors + 1
    f_plus = ((n_plus == 3) | ((x_bin > 0.5) & (n_plus == 2))).float()
    d_plus = (f_plus - target).abs() - err_cur

    n_minus = neighbors - 1
    f_minus = ((n_minus == 3) | ((x_bin > 0.5) & (n_minus == 2))).float()
    d_minus = (f_minus - target).abs() - err_cur

    sum_plus = neighbor_counts(d_plus)
    sum_minus = neighbor_counts(d_minus)
    delta_e = d_self + torch.where(x_bin < 0.5, sum_plus, sum_minus)
    return forward, err_cur, delta_e, neighbors


def sample_local_patch_corruption(board, num_patches=2, flip_prob=0.40):
    """Corrupt 5x5 circular patches to synthesize realistic local-error clusters."""
    batch_size, _, height, width = board.shape
    device = board.device
    corrupted = board.clone()
    batch_indices = torch.arange(batch_size, device=device)
    for _ in range(num_patches):
        centers = torch.zeros_like(board)
        rows = torch.randint(0, height, (batch_size,), device=device)
        cols = torch.randint(0, width, (batch_size,), device=device)
        centers[batch_indices, 0, rows, cols] = 1.0
        patch = F.max_pool2d(
            F.pad(centers, (2, 2, 2, 2), mode="circular"), kernel_size=5, stride=1
        )
        flip = (patch > 0.5) & (torch.rand_like(board) < flip_prob)
        corrupted = torch.where(flip, 1.0 - corrupted, corrupted)
    return corrupted


def reconcile_useful_flips(
    candidate, target, flip_priority=None, locked_mask=None, max_rounds=16
):
    """Accumulate useful 1-pixel flips (delta_e < 0) without 3x3 footprint conflicts.

    Two flips at Chebyshev distance >= 3 affect disjoint 3x3 forward footprints.
    Circular 5x5 non-maximum suppression with deterministic tie-breaking picks
    a non-conflicting batch each round, strictly reducing total forward error.
    """
    x = (candidate > 0.5).float()
    height, width = x.shape[-2], x.shape[-1]
    idx = torch.arange(height * width, device=x.device, dtype=x.dtype).view(
        1, 1, height, width
    )
    tie_break = (idx + 1.0) / (height * width + 1.0) * 1e-4

    for _ in range(max_rounds):
        _, _, delta_e, _ = local_flip_deltas(x, target)
        useful = delta_e < -0.5
        if locked_mask is not None:
            useful = useful & (~locked_mask)
        if not useful.any():
            break
        priority = (
            torch.zeros_like(delta_e)
            if flip_priority is None
            else flip_priority.clamp(0.0, 1.0) * 0.5
        )
        score = torch.where(
            useful, -delta_e + priority + tie_break, torch.full_like(delta_e, -1e9)
        )
        local_max = F.max_pool2d(
            F.pad(score, (2, 2, 2, 2), mode="circular"), kernel_size=5, stride=1
        )
        selected = useful & (score == local_max)
        if not selected.any():
            break
        x = torch.where(selected, 1.0 - x, x)
    return x


class MultiScaleResBlock(nn.Module):
    """Circular residual block combining 3x3 local and wider dilated context."""

    def __init__(self, channels, dilation=2):
        super().__init__()
        self.local_conv = nn.Conv2d(
            channels, channels, 3, padding=1, padding_mode="circular"
        )
        self.wide_conv = nn.Conv2d(
            channels,
            channels,
            3,
            padding=dilation,
            dilation=dilation,
            padding_mode="circular",
        )
        self.norm1 = nn.GroupNorm(1, channels)
        self.conv2 = nn.Conv2d(
            channels, channels, 3, padding=1, padding_mode="circular"
        )
        self.norm2 = nn.GroupNorm(1, channels)

    def forward(self, x):
        h = F.gelu(self.norm1(self.local_conv(x) + self.wide_conv(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class ReverseLifeReconciler(nn.Module):
    """Multi-scale guesser paired with a local-flip-aware neural reconciler."""

    def __init__(self, channels=64, guess_blocks=3, reconcile_blocks=2):
        super().__init__()
        if channels <= 0 or guess_blocks < 1 or reconcile_blocks < 1:
            raise ValueError(
                "channels, guess_blocks, and reconcile_blocks must be positive."
            )
        self.channels = channels
        self.guess_blocks = guess_blocks
        self.reconcile_blocks = reconcile_blocks

        self.guess_in = nn.Conv2d(2, channels, 3, padding=1, padding_mode="circular")
        self.guess_body = nn.Sequential(
            *(MultiScaleResBlock(channels, dilation=2) for _ in range(guess_blocks))
        )
        self.guess_head = nn.Conv2d(channels, 1, 1)

        # Diagnostics: target, candidate, forward, signed error, delta_e/9,
        # useful/neutral masks, 3x3/5x5 error density, neighbor regimes (1,2,3,>=4).
        self.reconcile_in = nn.Conv2d(
            13, channels, 3, padding=1, padding_mode="circular"
        )
        self.reconcile_body = nn.Sequential(
            *(
                MultiScaleResBlock(channels, dilation=2)
                for _ in range(reconcile_blocks)
            )
        )
        self.reconcile_head = nn.Conv2d(channels, 1, 1)

    def guess_logits(self, target):
        density = target.mean(dim=(-2, -1), keepdim=True).expand_as(target)
        h = self.guess_body(
            F.gelu(self.guess_in(torch.cat([target, density], dim=1)))
        )
        return self.guess_head(h)

    def flip_logits(self, candidate, target):
        x_bin = (candidate > 0.5).float()
        forward, err_cur, delta_e, neighbors = local_flip_deltas(x_bin, target)
        signed_err = forward - target
        useful = (delta_e < -0.5).float()
        neutral = (delta_e.abs() < 0.5).float()
        err_3x3 = (err_cur + neighbor_counts(err_cur)) / 9.0
        err_5x5 = F.avg_pool2d(
            F.pad(err_cur, (2, 2, 2, 2), mode="circular"), kernel_size=5, stride=1
        )
        features = torch.cat(
            [
                target,
                x_bin,
                forward,
                signed_err,
                delta_e / 9.0,
                useful,
                neutral,
                err_3x3,
                err_5x5,
                (neighbors == 1).float(),
                (neighbors == 2).float(),
                (neighbors == 3).float(),
                (neighbors >= 4).float(),
            ],
            dim=1,
        )
        h = self.reconcile_body(F.gelu(self.reconcile_in(features)))
        return self.reconcile_head(h), err_cur, delta_e

    def forward(self, target):
        return self.guess_logits(target)

    @torch.no_grad()
    def reconcile(
        self, target, reconcile_steps=96, num_restarts=8, use_neural=True
    ):
        """Predict initial guesses and reconcile local flip conflicts to satisfy Life."""
        if reconcile_steps < 0 or num_restarts < 1:
            raise ValueError(
                "reconcile_steps must be nonnegative and num_restarts >= 1."
            )
        batch_size, _, height, width = target.shape
        device = target.device
        y_exp = target.repeat_interleave(num_restarts, dim=0)

        if use_neural:
            init_probs = self.guess_logits(target).sigmoid().repeat_interleave(
                num_restarts, dim=0
            )
            x_det = (init_probs > 0.5).float()
            if num_restarts == 1:
                x = x_det
            else:
                x_samp = torch.bernoulli(init_probs.clamp(0.05, 0.95))
                is_first = (
                    torch.arange(batch_size * num_restarts, device=device)
                    % num_restarts
                    == 0
                ).view(-1, 1, 1, 1)
                x = torch.where(is_first, x_det, x_samp)
            cached_priority = self.flip_logits(x, y_exp)[0].sigmoid()
        else:
            init_probs = torch.full_like(y_exp, 0.3)
            x = (torch.rand_like(y_exp) < 0.3).float()
            cached_priority = torch.full_like(x, 0.5)

        x = reconcile_useful_flips(
            x,
            y_exp,
            flip_priority=cached_priority if use_neural else None,
            max_rounds=16,
        )

        best_x = x.clone()
        _, err, _, _ = local_flip_deltas(best_x, y_exp)
        best_err = err.flatten(1).sum(dim=1)

        idx = torch.arange(height * width, device=device, dtype=target.dtype).view(
            1, 1, height, width
        )
        tie_break = (idx + 1.0) / (height * width + 1.0) * 1e-4
        tabu = torch.zeros_like(x)
        stagnation = torch.zeros(
            batch_size * num_restarts, device=device, dtype=torch.long
        )

        for step in range(reconcile_steps):
            board_solved = (best_err.view(batch_size, num_restarts) == 0).any(dim=1)
            if board_solved.all():
                break

            active_mask = (~board_solved).repeat_interleave(num_restarts)
            act_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            x_act = x[act_idx]
            y_act = y_exp[act_idx]
            p0_act = init_probs[act_idx]
            tabu_act = tabu[act_idx]
            stag_act = stagnation[act_idx]
            best_err_act = best_err[act_idx]
            best_x_act = best_x[act_idx]

            _, err_cur, delta_e, _ = local_flip_deltas(x_act, y_act)
            err_sum = err_cur.flatten(1).sum(dim=1)

            if use_neural and (step % 5 == 0):
                f_logits, _, _ = self.flip_logits(x_act, y_act)
                cached_priority[act_idx] = f_logits.sigmoid()
            f_act = cached_priority[act_idx]

            # Coordinated multi-pixel neural patch proposals inside 5x5 error zones.
            if use_neural and (step % 10 == 0):
                near_5x5 = (
                    F.max_pool2d(
                        F.pad(err_cur, (2, 2, 2, 2), mode="circular"),
                        kernel_size=5,
                        stride=1,
                    )
                    > 0.5
                )
                neural_flips = near_5x5 & (f_act > 0.45)
                if neural_flips.any():
                    x_try = torch.where(neural_flips, 1.0 - x_act, x_act)
                    x_try = reconcile_useful_flips(
                        x_try, y_act, flip_priority=f_act, max_rounds=10
                    )
                    _, e_try, _, _ = local_flip_deltas(x_try, y_act)
                    e_try_sum = e_try.flatten(1).sum(dim=1)
                    improved = e_try_sum < err_sum
                    if improved.any():
                        x_act = torch.where(
                            improved.view(-1, 1, 1, 1), x_try, x_act
                        )
                        err_sum = torch.where(improved, e_try_sum, err_sum)
                        better = err_sum < best_err_act
                        best_x_act = torch.where(
                            better.view(-1, 1, 1, 1), x_act, best_x_act
                        )
                        best_err_act = torch.where(better, err_sum, best_err_act)
                        stag_act = torch.where(
                            better, torch.zeros_like(stag_act), stag_act
                        )
                        _, err_cur, delta_e, _ = local_flip_deltas(x_act, y_act)

            # Active-zone escape flip without hard delta_e cutoffs that stall +3 traps.
            near_3x3 = (err_cur + neighbor_counts(err_cur)) > 0.5
            near_5x5 = (
                F.max_pool2d(
                    F.pad(err_cur, (2, 2, 2, 2), mode="circular"),
                    kernel_size=5,
                    stride=1,
                )
                > 0.5
            )
            eligible = torch.where(
                (stag_act > 4).view(-1, 1, 1, 1), near_5x5, near_3x3
            )

            noise = torch.rand_like(x_act) * 0.65
            move_score = (
                f_act * 2.2 - delta_e * 0.65 - tabu_act * 1.5 + noise + tie_break
            )
            masked = torch.where(
                eligible, move_score, torch.full_like(move_score, -1e9)
            )
            local_max = F.max_pool2d(
                F.pad(masked, (2, 2, 2, 2), mode="circular"),
                kernel_size=5,
                stride=1,
            )
            chosen = eligible & (masked == local_max)

            x_next = torch.where(chosen, 1.0 - x_act, x_act)
            # Keep escape flips locked during the cascade so neighbors reconcile.
            x_next = reconcile_useful_flips(
                x_next,
                y_act,
                flip_priority=f_act if use_neural else None,
                locked_mask=chosen,
                max_rounds=8,
            )

            _, e_next, _, _ = local_flip_deltas(x_next, y_act)
            e_next_sum = e_next.flatten(1).sum(dim=1)

            accept = (e_next_sum <= err_sum + 2) | (stag_act > 4)
            x_act = torch.where(accept.view(-1, 1, 1, 1), x_next, x_act)
            new_err_sum = torch.where(accept, e_next_sum, err_sum)

            better = new_err_sum < best_err_act
            best_x_act = torch.where(better.view(-1, 1, 1, 1), x_act, best_x_act)
            best_err_act = torch.where(better, new_err_sum, best_err_act)
            stag_act = torch.where(
                better, torch.zeros_like(stag_act), stag_act + 1
            )
            tabu_act = torch.clamp(tabu_act * 0.65 + chosen.float(), 0.0, 3.0)

            # Targeted 5x5 local patch ruin-and-recreate around stubborn errors.
            needs_lns = (new_err_sum > best_err_act + 5) | (stag_act >= 10)
            if needs_lns.any():
                lns_idx = needs_lns.nonzero(as_tuple=False).squeeze(-1)
                bx_lns = best_x_act[lns_idx]
                y_lns = y_act[lns_idx]
                _, best_e_map, _, _ = local_flip_deltas(bx_lns, y_lns)
                patch_5x5 = (
                    F.max_pool2d(
                        F.pad(best_e_map, (2, 2, 2, 2), mode="circular"),
                        kernel_size=5,
                        stride=1,
                    )
                    > 0.5
                )
                if use_neural:
                    f_best, _, _ = self.flip_logits(bx_lns, y_lns)
                    p_flip_best = f_best.sigmoid()
                    resample_mask = patch_5x5 & (
                        torch.rand_like(bx_lns) < (0.25 + 0.55 * p_flip_best)
                    )
                    sampled_vals = torch.bernoulli(p0_act[lns_idx].clamp(0.1, 0.9))
                    direct_flip = torch.rand_like(bx_lns) < 0.5
                    perturbed = torch.where(
                        resample_mask,
                        torch.where(direct_flip, 1.0 - bx_lns, sampled_vals),
                        bx_lns,
                    )
                else:
                    resample_mask = patch_5x5 & (torch.rand_like(bx_lns) < 0.35)
                    perturbed = torch.where(resample_mask, 1.0 - bx_lns, bx_lns)

                rebuilt = reconcile_useful_flips(
                    perturbed,
                    y_lns,
                    flip_priority=f_act[lns_idx] if use_neural else None,
                    max_rounds=12,
                )
                x_act[lns_idx] = rebuilt
                _, e_reb, _, _ = local_flip_deltas(rebuilt, y_lns)
                e_reb_sum = e_reb.flatten(1).sum(dim=1)
                imp = e_reb_sum < best_err_act[lns_idx]
                if imp.any():
                    imp_idx = lns_idx[imp]
                    best_x_act[imp_idx] = x_act[imp_idx]
                    best_err_act[imp_idx] = e_reb_sum[imp]
                stag_act[lns_idx] = 0
                tabu_act[lns_idx] = 0.0

            x[act_idx] = x_act
            best_x[act_idx] = best_x_act
            best_err[act_idx] = best_err_act
            stagnation[act_idx] = stag_act
            tabu[act_idx] = tabu_act

        best_x = best_x.view(batch_size, num_restarts, 1, height, width)
        best_err = best_err.view(batch_size, num_restarts)
        winners = best_err.argmin(dim=1)
        return best_x[torch.arange(batch_size, device=device), winners]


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


def evaluate_model(
    model, dataloader, reconcile_steps=96, num_restarts=8, use_reconcile=True
):
    """Measure predecessor recovery and forward validity on unseen boards."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    totals = {
        "predecessor_accuracy": 0.0,
        "mse": 0.0,
        "forward_accuracy": 0.0,
        "valid_predecessor_rate": 0.0,
        "avg_forward_errors": 0.0,
    }
    total_samples = 0
    with torch.no_grad():
        for next_grid, current_grid in dataloader:
            next_grid = next_grid.unsqueeze(1).to(device)
            current_grid = current_grid.unsqueeze(1).to(device)
            probabilities = model(next_grid).sigmoid()
            if use_reconcile and hasattr(model, "reconcile"):
                predicted = model.reconcile(
                    next_grid,
                    reconcile_steps=reconcile_steps,
                    num_restarts=num_restarts,
                )
            else:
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
            totals["avg_forward_errors"] += (
                (~matches).float().flatten(1).sum(dim=1).sum().item()
            )
            total_samples += batch_size
    model.train(was_training)
    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty dataloader.")
    return {name: value / total_samples for name, value in totals.items()}


def save_checkpoint(model, path, config=None):
    """Save model weights and architecture config atomically."""
    merged_config = dict(config) if config is not None else {}
    merged_config.update(
        {
            "channels": model.channels,
            "guess_blocks": model.guess_blocks,
            "reconcile_blocks": model.reconcile_blocks,
        }
    )
    tmp_path = f"{path}.tmp"
    torch.save(
        {"model_state_dict": model.state_dict(), "config": merged_config},
        tmp_path,
    )
    os.replace(tmp_path, path)


def load_checkpoint(path, device="cpu"):
    """Load a saved ReverseLifeReconciler checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint at '{path}' is missing 'model_state_dict'.")
    config = checkpoint.get("config") or {}
    required_keys = ("channels", "guess_blocks", "reconcile_blocks")
    if not all(key in config for key in required_keys):
        raise ValueError(
            f"Checkpoint at '{path}' is incompatible with ReverseLifeReconciler "
            "(missing architecture metadata); train a new checkpoint first."
        )
    model = ReverseLifeReconciler(
        config["channels"], config["guess_blocks"], config["reconcile_blocks"]
    ).to(device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as exc:
        raise ValueError(
            f"Checkpoint weights at '{path}' do not match ReverseLifeReconciler: {exc}"
        ) from exc
    return model, config


def train_model(
    model,
    dataloader,
    epochs=30,
    lr=0.002,
    validation_dataloader=None,
    consistency_weight=0.3,
    val_reconcile_steps=16,
    preserve_initial_best=False,
):
    if epochs <= 0 or lr <= 0 or consistency_weight < 0:
        raise ValueError("epochs/lr must be positive; consistency_weight nonnegative.")
    if len(dataloader) == 0:
        raise ValueError("Cannot train with an empty dataloader.")
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_score = (-1.0, -1.0)
    best_state = None
    if preserve_initial_best and validation_dataloader is not None:
        init_metrics = evaluate_model(
            model,
            validation_dataloader,
            reconcile_steps=val_reconcile_steps,
            num_restarts=1,
        )
        best_score = (
            init_metrics["valid_predecessor_rate"],
            init_metrics["forward_accuracy"],
        )
        best_state = copy.deepcopy(model.state_dict())
        print(
            f"Baseline checkpoint val forward acc: {init_metrics['forward_accuracy']:.4f}, "
            f"valid boards: {init_metrics['valid_predecessor_rate']:.4f}"
        )
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for next_grid, current_grid in dataloader:
            next_grid = next_grid.unsqueeze(1).to(device)
            current_grid = current_grid.unsqueeze(1).to(device)
            optimizer.zero_grad(set_to_none=True)

            guess_logits = model.guess_logits(next_grid)
            loss_guess = reverse_loss(
                guess_logits, current_grid, next_grid, consistency_weight
            )

            with torch.no_grad():
                patch_corrupt = sample_local_patch_corruption(current_grid)
                patch_minima = reconcile_useful_flips(
                    patch_corrupt, next_grid, max_rounds=8
                )
                post_flip = reconcile_useful_flips(
                    (guess_logits.detach().sigmoid() > 0.5).float(),
                    next_grid,
                    max_rounds=8,
                )

            flip_patch, err_patch, _ = model.flip_logits(patch_minima, next_grid)
            near_patch = F.max_pool2d(
                F.pad(err_patch, (2, 2, 2, 2), mode="circular"),
                kernel_size=5,
                stride=1,
            )
            loss_patch = (
                F.binary_cross_entropy_with_logits(
                    flip_patch,
                    (patch_minima != current_grid).float(),
                    reduction="none",
                )
                * (1.0 + 4.0 * near_patch)
            ).mean()

            flip_guess, err_guess, _ = model.flip_logits(post_flip, next_grid)
            near_guess = F.max_pool2d(
                F.pad(err_guess, (2, 2, 2, 2), mode="circular"),
                kernel_size=5,
                stride=1,
            )
            p_flip = flip_guess.sigmoid()
            soft_repaired = post_flip * (1.0 - p_flip) + (1.0 - post_flip) * p_flip
            loss_repair = 0.5 * (
                F.binary_cross_entropy_with_logits(
                    flip_guess,
                    (post_flip != current_grid).float(),
                    reduction="none",
                )
                * (1.0 + 4.0 * near_guess)
            ).mean() + F.binary_cross_entropy(
                life_probabilities(soft_repaired).clamp(1e-6, 1 - 1e-6),
                next_grid,
            )

            loss = loss_guess + loss_patch + loss_repair
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * next_grid.size(0)
            total_samples += next_grid.size(0)
        scheduler.step()
        metrics = {"loss": total_loss / total_samples}
        message = f"Epoch {epoch + 1}/{epochs}, loss: {metrics['loss']:.4f}"
        if validation_dataloader is not None:
            metrics.update(
                evaluate_model(
                    model,
                    validation_dataloader,
                    reconcile_steps=val_reconcile_steps,
                    num_restarts=1,
                )
            )
            score = (
                metrics["valid_predecessor_rate"],
                metrics["forward_accuracy"],
            )
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
            message += (
                f", val forward acc: {metrics['forward_accuracy']:.4f}"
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
    parser = argparse.ArgumentParser(
        description="Learn a one-step inverse of Life via neural guess and local flip reconciliation."
    )
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--guess-blocks", type=int, default=3)
    parser.add_argument("--reconcile-blocks", type=int, default=2)
    parser.add_argument("--reconcile-steps", type=int, default=96)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--consistency-weight", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", help="Optional path to save trained weights.")
    parser.add_argument(
        "--load-checkpoint",
        help="Optional path to load a saved checkpoint to resume training or evaluate.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and only evaluate/predict (requires --load-checkpoint).",
    )
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.samples < 10 or args.grid_size < 3 or args.batch_size < 1:
        parser.error("Need at least 10 samples, grid size >= 3, and batch size >= 1.")
    if args.eval_only and not args.load_checkpoint:
        parser.error("--eval-only requires --load-checkpoint.")
    if (not args.eval_only and args.epochs < 1) or args.lr <= 0 or args.consistency_weight < 0:
        parser.error("epochs/lr must be positive; consistency-weight nonnegative.")
    if args.channels < 1 or args.guess_blocks < 1 or args.reconcile_blocks < 1:
        parser.error("channels, guess-blocks, and reconcile-blocks must be positive.")
    if args.reconcile_steps < 0 or args.restarts < 1:
        parser.error("reconcile-steps must be nonnegative and restarts >= 1.")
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
    if args.load_checkpoint:
        try:
            model, loaded_config = load_checkpoint(
                args.load_checkpoint, device=device
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.channels = model.channels
        args.guess_blocks = model.guess_blocks
        args.reconcile_blocks = model.reconcile_blocks
        print(
            f"Loaded checkpoint from {args.load_checkpoint} "
            f"(channels={model.channels}, guess_blocks={model.guess_blocks}, "
            f"reconcile_blocks={model.reconcile_blocks})"
        )
    else:
        model = ReverseLifeReconciler(
            args.channels, args.guess_blocks, args.reconcile_blocks
        ).to(device)

    if not args.eval_only:
        train_model(
            model,
            train_loader,
            epochs=args.epochs,
            lr=args.lr,
            validation_dataloader=validation_loader,
            consistency_weight=args.consistency_weight,
            preserve_initial_best=bool(args.load_checkpoint),
        )
    print("\nHeld-out test metrics (initial neural guess only):")
    for name, value in evaluate_model(
        model, test_loader, use_reconcile=False
    ).items():
        print(f"{name}: {value:.4f}")
    print("\nHeld-out test metrics (neural guess + local flip reconciliation):")
    for name, value in evaluate_model(
        model,
        test_loader,
        reconcile_steps=args.reconcile_steps,
        num_restarts=args.restarts,
        use_reconcile=True,
    ).items():
        print(f"{name}: {value:.4f}")
    if args.checkpoint:
        save_checkpoint(model, args.checkpoint, config=vars(args))
        print(f"Saved model to {args.checkpoint}")

    test_next_grid, test_current_grid = dataset[validation_end]
    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor(
            test_next_grid, dtype=torch.float32, device=device
        )[None, None]
        predicted = (
            model.reconcile(
                input_tensor,
                reconcile_steps=args.reconcile_steps,
                num_restarts=args.restarts,
            )[0, 0]
            .cpu()
            .numpy()
        )
    print("\nNext board (input):\n", test_next_grid)
    print("Original predecessor:\n", test_current_grid)
    print("Predicted predecessor:\n", predicted.astype(int))
    print(
        "Predicted predecessor evolved forward:\n",
        next_state(predicted).astype(int),
    )
    if args.plot:
        visualize_sequence(
            [test_current_grid, test_next_grid, predicted, next_state(predicted)]
        )


if __name__ == "__main__":
    main()
