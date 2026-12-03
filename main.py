import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


CLASSIC_PATTERNS = {
    "block": [[1, 1], [1, 1]],
    "beehive": [[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0]],
    "loaf": [[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 0]],
    "boat": [[1, 1, 0], [1, 0, 1], [0, 1, 0]],
    "tub": [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
    "blinker": [[1, 1, 1]],
    "toad": [[0, 1, 1, 1], [1, 1, 1, 0]],
    "beacon": [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
    "glider": [[0, 1, 0], [0, 0, 1], [1, 1, 1]],
    "lwss": [
        [0, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [1, 0, 0, 1, 0],
    ],
    "r_pentomino": [[0, 1, 1], [1, 1, 0], [0, 1, 0]],
    "diehard": [
        [0, 0, 0, 0, 0, 0, 1, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 1, 1, 1],
    ],
    "acorn": [
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 1, 1],
    ],
    "b_heptomino": [[1, 0, 1, 1], [1, 1, 1, 0], [0, 1, 0, 0]],
    "pi_heptomino": [[1, 1, 1], [1, 0, 1], [1, 0, 1]],
}
_CLASSIC_PATTERN_ARRAYS = [
    np.array(pattern, dtype=np.int64) for pattern in CLASSIC_PATTERNS.values()
]


def generate_grid(size, prob_alive=0.3, rng=None):
    """Generate a random binary board."""
    rand = np.random.rand(size, size) if rng is None else rng.random((size, size))
    return (rand < prob_alive).astype(np.int64)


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


def generate_pattern_grid(
    size, min_motifs=2, max_motifs=4, max_warmup=3, rng=None
):
    """Build a realistic Game of Life board from classic motifs and optional warmup."""
    if size < 3:
        raise ValueError("Grid size must be at least 3.")
    if rng is None:
        rng = np.random.default_rng()
    board = np.zeros((size, size), dtype=np.int64)
    eligible = [
        pat
        for pat in _CLASSIC_PATTERN_ARRAYS
        if pat.shape[0] <= size and pat.shape[1] <= size
    ]
    if not eligible:
        eligible = [_CLASSIC_PATTERN_ARRAYS[0]]
    num_motifs = int(rng.integers(min_motifs, max_motifs + 1))
    for _ in range(num_motifs):
        pat = eligible[int(rng.integers(0, len(eligible)))]
        pat = np.rot90(pat, int(rng.integers(0, 4)))
        if rng.random() < 0.5:
            pat = np.fliplr(pat)
        r0 = int(rng.integers(0, size))
        c0 = int(rng.integers(0, size))
        ph, pw = pat.shape
        for dr in range(ph):
            for dc in range(pw):
                if pat[dr, dc]:
                    board[(r0 + dr) % size, (c0 + dc) % size] = 1
    warmup = int(rng.integers(0, max_warmup + 1)) if max_warmup > 0 else 0
    for _ in range(warmup):
        board = next_state(board)
    return board


def generate_dataset(num_samples, grid_size):
    if num_samples <= 0 or grid_size < 3:
        raise ValueError("Use a positive sample count and a grid size of at least 3.")
    dataset = []
    for _ in range(num_samples):
        grid = generate_grid(grid_size)
        dataset.append((next_state(grid), grid))
    return dataset


def generate_pattern_dataset(
    num_samples,
    grid_size,
    min_motifs=2,
    max_motifs=4,
    max_warmup=3,
    seed=None,
):
    """Generate (next_grid, current_grid) pairs from realistic Game of Life constructions."""
    if num_samples <= 0 or grid_size < 3:
        raise ValueError("Use a positive sample count and a grid size of at least 3.")
    rng = np.random.default_rng(seed)
    dataset = []
    for _ in range(num_samples):
        grid = generate_pattern_grid(
            grid_size,
            min_motifs=min_motifs,
            max_motifs=max_motifs,
            max_warmup=max_warmup,
            rng=rng,
        )
        dataset.append((next_state(grid), grid))
    return dataset


def generate_trajectory_dataset(
    num_samples, grid_size, dataset_type="mixed", seed=None
):
    """Generate (s_t, s_tm1, s_tm2, has_tm2) tuples for 1-step and 2-step lookback training."""
    if num_samples <= 0 or grid_size < 3:
        raise ValueError("Use a positive sample count and a grid size of at least 3.")
    if dataset_type not in ("random", "patterns", "mixed"):
        raise ValueError("dataset_type must be 'random', 'patterns', or 'mixed'.")
    rng = np.random.default_rng(seed)
    dataset = []
    for _ in range(num_samples):
        if dataset_type == "random":
            b1 = generate_grid(grid_size, prob_alive=0.3, rng=rng)
            b2 = next_state(b1)
            dataset.append((b2, b1, b1, 0.0))
            continue

        if dataset_type == "patterns":
            b0 = generate_pattern_grid(
                grid_size, min_motifs=2, max_motifs=5, max_warmup=2, rng=rng
            )
            b1 = next_state(b0)
            b2 = next_state(b1)
            dataset.append((b2, b1, b0, 1.0))
            continue

        # Mixed distribution: 30% pure random 1-step, 15% warmed random 2-step,
        # 33% realistic sparse patterns, 22% dense pattern interactions.
        u = rng.random()
        if u < 0.30:
            b1 = generate_grid(grid_size, prob_alive=0.3, rng=rng)
            b2 = next_state(b1)
            dataset.append((b2, b1, b1, 0.0))
        elif u < 0.45:
            p_alive = float(rng.uniform(0.2, 0.45))
            b0 = generate_grid(grid_size, prob_alive=p_alive, rng=rng)
            for _ in range(int(rng.integers(0, 3))):
                b0 = next_state(b0)
            b1 = next_state(b0)
            b2 = next_state(b1)
            dataset.append((b2, b1, b0, 1.0))
        else:
            min_m, max_m = (2, 4) if u < 0.78 else (5, 8)
            b0 = generate_pattern_grid(
                grid_size,
                min_motifs=min_m,
                max_motifs=max_m,
                max_warmup=2,
                rng=rng,
            )
            b1 = next_state(b0)
            b2 = next_state(b1)
            dataset.append((b2, b1, b0, 1.0))
    return dataset


def apply_d4_augmentation(*tensors):
    """Apply a random dihedral (D4) rotation/reflection consistently across 4D board tensors."""
    k = int(torch.randint(0, 4, (1,)).item())
    flip = bool(torch.randint(0, 2, (1,)).item())
    out = []
    for tensor in tensors:
        t = torch.rot90(tensor, k, dims=(-2, -1)) if k else tensor
        if flip:
            t = torch.flip(t, dims=(-1,))
        out.append(t)
    return tuple(out)


class GameOfLifeDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        if len(item) == 2:
            next_grid, current_grid = item
            return (
                torch.tensor(next_grid, dtype=torch.float32),
                torch.tensor(current_grid, dtype=torch.float32),
            )
        s_t, s_tm1, s_tm2, has_tm2 = item
        return (
            torch.tensor(s_t, dtype=torch.float32),
            torch.tensor(s_tm1, dtype=torch.float32),
            torch.tensor(s_tm2, dtype=torch.float32),
            torch.tensor(has_tm2, dtype=torch.float32),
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


class BitsetToroidalSolver:
    """Neural-guided exact toroidal row-transfer solver using uint64 bitmasks.

    Precomputes an L1-cache-friendly (W, 24, ceil(2^W/64)) lookup table so finding
    all exact valid next rows for B states simultaneously reduces to W bitwise ANDs.
    Supports any toroidal strip width 3 <= W <= 12.
    """

    DEFAULT_SCHEDULE = (
        (0, 0, 8, 512),
        (1, 0, 16, 768),
        (0, 8, 28, 768),
        (2, 0, 24, 1024),
        (3, 0, 24, 1024),
        (0, 28, 64, 1536),
        (1, 16, 48, 1536),
    )

    def __init__(self, width):
        if width < 3 or width > 12:
            raise ValueError("BitsetToroidalSolver supports widths from 3 to 12.")
        self.width = width
        self.num_rows = 1 << width
        self.n_words = max(1, (self.num_rows + 63) // 64)

        rows = np.arange(self.num_rows, dtype=np.int32)
        bits = (
            (rows[:, None] >> np.arange(width, dtype=np.int32)[None, :]) & 1
        ).astype(np.uint8)
        self.bits = bits
        self.bits_f = bits.astype(np.float32)
        self.sum3 = (
            np.roll(bits, 1, axis=1) + bits + np.roll(bits, -1, axis=1)
        ).astype(np.uint8)
        self.sum2 = (
            np.roll(bits, 1, axis=1) + np.roll(bits, -1, axis=1)
        ).astype(np.uint8)

        col_mask = np.zeros((width, 24, self.n_words), dtype=np.uint64)
        word_idx = rows >> 6
        bit_pos = np.uint64(1) << (rows & 63).astype(np.uint64)
        for j in range(width):
            s_bot = self.sum3[:, j]
            for n5 in range(6):
                for center in range(2):
                    for tgt in range(2):
                        sid = n5 * 4 + center * 2 + tgt
                        tot = n5 + s_bot
                        if tgt == 1:
                            ok = (tot == 3) | ((center == 1) & (tot == 2))
                        else:
                            ok = (tot != 3) & ~((center == 1) & (tot == 2))
                        ok_rows = np.flatnonzero(ok)
                        if len(ok_rows) > 0:
                            np.bitwise_or.at(
                                col_mask[j, sid],
                                word_idx[ok_rows],
                                bit_pos[ok_rows],
                            )
        self.col_mask = col_mask
        self._bit_shifts8 = np.arange(8, dtype=np.uint8)[None, :]

    def _valid_next_bitmasks(self, r_prev, r_curr, tgt_row):
        n5 = self.sum3[r_prev] + self.sum2[r_curr]
        center = self.bits[r_curr]
        sid = n5 * 4 + center * 2 + tgt_row[None, :]
        mask = self.col_mask[0, sid[:, 0]].copy()
        for j in range(1, self.width):
            mask &= self.col_mask[j, sid[:, j]]
        return mask

    def _extract_pairs(self, mask):
        bytes_view = mask.view(np.uint8).reshape(mask.shape[0], -1)
        nz_b, nz_byte = np.nonzero(bytes_view)
        if len(nz_b) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        vals = bytes_view[nz_b, nz_byte]
        p_idx, bit_off = np.nonzero((vals[:, None] >> self._bit_shifts8) & 1)
        return (
            nz_b[p_idx].astype(np.int32),
            (nz_byte[p_idx] * 8 + bit_off).astype(np.int32),
        )

    def _try_r0_range(
        self, target_u8, probs, start_row, r0_start, r0_end, beam=1024
    ):
        height = target_u8.shape[0]
        tgt = np.roll(target_u8, -start_row, axis=0)
        p_roll = np.roll(probs, -start_row, axis=0)
        log_p1 = np.log(p_roll)
        log_p0 = np.log(1.0 - p_roll)
        row_scores = (
            self.bits_f @ (log_p1 - log_p0).T
            + log_p0.sum(axis=1)[None, :]
        ).T

        k_start = min(r0_start, self.num_rows)
        k_end = min(r0_end, self.num_rows)
        if k_start >= k_end:
            return None, False
        order = np.argsort(-row_scores[0])
        cand_r0 = order[k_start:k_end]
        all_r = np.arange(self.num_rows, dtype=np.int32)

        for r0 in cand_r0:
            r0 = int(r0)
            r0_arr = np.full(self.num_rows, r0, dtype=np.int32)
            # Life(r_{H-1}, r0, r1) is symmetric in r_{H-1} and r1.
            mask_r_last = self._valid_next_bitmasks(all_r, r0_arr, tgt[0])
            valid_r1 = all_r[np.any(mask_r_last != 0, axis=1)]
            if len(valid_r1) == 0:
                continue

            r0_v = np.full(len(valid_r1), r0, dtype=np.int32)
            mask_r2 = self._valid_next_bitmasks(r0_v, valid_r1, tgt[1])
            p_idx, r2 = self._extract_pairs(mask_r2)
            if len(p_idx) == 0:
                continue

            cur_r1 = valid_r1[p_idx]
            cur_prev = cur_r1
            cur_curr = r2
            hist = [cur_r1, r2]
            scores = row_scores[1, cur_r1] + row_scores[2, r2]

            if len(cur_curr) > beam:
                top = np.argpartition(-scores, beam)[:beam]
                cur_r1, cur_prev, cur_curr = (
                    cur_r1[top],
                    cur_prev[top],
                    cur_curr[top],
                )
                hist = [h[top] for h in hist]
                scores = scores[top]

            dead = False
            for k in range(2, height - 1):
                mask_next = self._valid_next_bitmasks(
                    cur_prev, cur_curr, tgt[k]
                )
                p_idx, r_next = self._extract_pairs(mask_next)
                if len(p_idx) == 0:
                    dead = True
                    break
                cur_r1 = cur_r1[p_idx]
                cur_prev = cur_curr[p_idx]
                cur_curr = r_next
                scores = scores[p_idx] + row_scores[k + 1, r_next]
                hist = [h[p_idx] for h in hist]
                hist.append(r_next)

                if len(cur_curr) > beam:
                    top = np.argpartition(-scores, beam)[:beam]
                    cur_r1, cur_prev, cur_curr = (
                        cur_r1[top],
                        cur_prev[top],
                        cur_curr[top],
                    )
                    hist = [h[top] for h in hist]
                    scores = scores[top]

            if dead:
                continue

            mask_wrap = self._valid_next_bitmasks(
                cur_prev, cur_curr, tgt[height - 1]
            )
            w_r0 = r0 >> 6
            b_r0 = np.uint64(1) << np.uint64(r0 & 63)
            ok_last = (mask_wrap[:, w_r0] & b_r0) != 0
            if not np.any(ok_last):
                continue

            cand_idx = np.flatnonzero(ok_last)
            r1_c = cur_r1[cand_idx]
            r_end_c = cur_curr[cand_idx]
            w_end = r_end_c >> 6
            b_end = np.uint64(1) << (r_end_c & 63).astype(np.uint64)
            ok_first = (mask_r_last[r1_c, w_end] & b_end) != 0
            if not np.any(ok_first):
                continue

            sol_local = cand_idx[np.flatnonzero(ok_first)]
            best_i = sol_local[int(np.argmax(scores[sol_local]))]
            rows_sol = [r0] + [int(h[best_i]) for h in hist]
            board_rolled = self.bits[rows_sol].astype(np.float32)
            return np.roll(board_rolled, start_row, axis=0), True
        return None, False

    def solve_orientation(self, target_u8, probs, row_order, anc_idx, r_lo, r_hi, beam):
        if anc_idx >= len(row_order):
            return None, False
        return self._try_r0_range(
            target_u8, probs, int(row_order[anc_idx]), r_lo, r_hi, beam=beam
        )


_BITSET_SOLVER_CACHE = {}


def get_bitset_solver(width):
    solver = _BITSET_SOLVER_CACHE.get(width)
    if solver is None:
        solver = BitsetToroidalSolver(width)
        _BITSET_SOLVER_CACHE[width] = solver
    return solver


def solve_board_bitset(target_np, probs_np, schedule=None):
    """Solve a single (H, W) board using neural-guided bitset toroidal row/col transfer."""
    height, width = target_np.shape
    can_rows = 3 <= width <= 12
    can_cols = 3 <= height <= 12
    if not (can_rows or can_cols):
        return None, False

    tgt = (target_np > 0.5).astype(np.uint8)
    p = np.clip(probs_np.astype(np.float32), 1e-4, 1.0 - 1e-4)
    ent_r = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)).sum(axis=1)
    ent_c = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)).sum(axis=0)
    rows_order = np.argsort(ent_r)
    cols_order = np.argsort(ent_c)

    row_solver = get_bitset_solver(width) if can_rows else None
    col_solver = get_bitset_solver(height) if can_cols else None
    stages = BitsetToroidalSolver.DEFAULT_SCHEDULE if schedule is None else schedule

    for anc_idx, r_lo, r_hi, beam in stages:
        if row_solver is not None:
            sol, ok = row_solver.solve_orientation(
                tgt, p, rows_order, anc_idx, r_lo, r_hi, beam
            )
            if ok:
                return sol, True
        if col_solver is not None:
            sol_t, ok = col_solver.solve_orientation(
                tgt.T, p.T, cols_order, anc_idx, r_lo, r_hi, beam
            )
            if ok:
                return sol_t.T, True
    return None, False


class ReverseLifeReconciler(nn.Module):
    """Multi-scale guesser (with optional 2-step lookback) + local-flip reconciler."""

    def __init__(
        self,
        channels=64,
        guess_blocks=3,
        reconcile_blocks=2,
        lookback_blocks=0,
    ):
        super().__init__()
        if (
            channels <= 0
            or guess_blocks < 1
            or reconcile_blocks < 1
            or lookback_blocks < 0
        ):
            raise ValueError(
                "channels, guess_blocks, and reconcile_blocks must be positive; "
                "lookback_blocks must be nonnegative."
            )
        self.channels = channels
        self.guess_blocks = guess_blocks
        self.reconcile_blocks = reconcile_blocks
        self.lookback_blocks = lookback_blocks

        if lookback_blocks > 0:
            self.lookback_in = nn.Conv2d(
                2, channels, 3, padding=1, padding_mode="circular"
            )
            self.lookback_body = nn.Sequential(
                *(
                    MultiScaleResBlock(channels, dilation=2)
                    for _ in range(lookback_blocks)
                )
            )
            self.lookback_head = nn.Conv2d(channels, 1, 1)
            guess_in_channels = 4  # [target, density, p_tm2, life_prob(p_tm2)]
        else:
            self.lookback_in = None
            self.lookback_body = None
            self.lookback_head = None
            guess_in_channels = 2  # [target, density]

        self.guess_in = nn.Conv2d(
            guess_in_channels, channels, 3, padding=1, padding_mode="circular"
        )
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

    def forward_with_lookback(self, target):
        density = target.mean(dim=(-2, -1), keepdim=True).expand_as(target)
        base = torch.cat([target, density], dim=1)
        if self.lookback_blocks > 0:
            lb_h = self.lookback_body(F.gelu(self.lookback_in(base)))
            logits_tm2 = self.lookback_head(lb_h)
            with torch.amp.autocast(
                device_type=target.device.type, enabled=False
            ):
                p_tm2 = logits_tm2.float().sigmoid()
                soft_tm1_hint = life_probabilities(p_tm2)
            guess_in = torch.cat(
                [base, p_tm2.to(base.dtype), soft_tm1_hint.to(base.dtype)],
                dim=1,
            )
        else:
            logits_tm2 = None
            guess_in = base
        h = self.guess_body(F.gelu(self.guess_in(guess_in)))
        return self.guess_head(h), logits_tm2

    def guess_logits(self, target):
        return self.forward_with_lookback(target)[0]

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

    @torch.no_grad()
    def solve(
        self,
        target,
        solver="hybrid",
        reconcile_steps=96,
        num_restarts=8,
        use_neural=True,
        bitset_schedule=None,
    ):
        """Find a valid predecessor via hybrid neural-guided bitset + local reconciliation."""
        if solver not in ("hybrid", "reconcile", "bitset"):
            raise ValueError("solver must be 'hybrid', 'reconcile', or 'bitset'.")
        if solver == "reconcile":
            return self.reconcile(
                target,
                reconcile_steps=reconcile_steps,
                num_restarts=num_restarts,
                use_neural=use_neural,
            )

        batch_size, _, height, width = target.shape
        device = target.device
        can_bitset = (3 <= width <= 12) or (3 <= height <= 12)
        if not can_bitset:
            if solver == "hybrid":
                return self.reconcile(
                    target,
                    reconcile_steps=reconcile_steps,
                    num_restarts=num_restarts,
                    use_neural=use_neural,
                )
            probs = (
                self.guess_logits(target).sigmoid()
                if use_neural
                else torch.full_like(target, 0.3)
            )
            return (probs > 0.5).float()

        if use_neural:
            probs = self.guess_logits(target).sigmoid()
        else:
            probs = torch.full_like(target, 0.3)

        probs_np = probs[:, 0].detach().cpu().numpy()
        tgt_np = target[:, 0].detach().cpu().numpy()
        out = (probs > 0.5).float().clone()
        unsolved = []
        for idx in range(batch_size):
            sol, ok = solve_board_bitset(
                tgt_np[idx], probs_np[idx], schedule=bitset_schedule
            )
            if ok:
                out[idx, 0] = torch.from_numpy(sol).to(
                    device=device, dtype=target.dtype
                )
            else:
                unsolved.append(idx)

        if unsolved and solver == "hybrid" and reconcile_steps > 0:
            sub_idx = torch.tensor(unsolved, device=device, dtype=torch.long)
            fallback = self.reconcile(
                target[sub_idx],
                reconcile_steps=reconcile_steps,
                num_restarts=num_restarts,
                use_neural=use_neural,
            )
            out[sub_idx] = fallback
        return out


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
    logits_f = logits.float()
    current_f = current_grid.float()
    next_f = next_grid.float()
    reconstruction = F.binary_cross_entropy_with_logits(logits_f, current_f)
    next_probabilities = life_probabilities(logits_f.sigmoid())
    consistency = F.binary_cross_entropy(
        next_probabilities.clamp(1e-6, 1 - 1e-6), next_f
    )
    return reconstruction + consistency_weight * consistency


def evaluate_model(
    model,
    dataloader,
    reconcile_steps=96,
    num_restarts=8,
    use_reconcile=True,
    solver="hybrid",
):
    """Measure predecessor recovery and forward validity on unseen boards."""
    device = next(model.parameters()).device
    non_blocking = device.type == "cuda"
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
        for batch in dataloader:
            next_grid, current_grid = batch[0], batch[1]
            next_grid = next_grid.unsqueeze(1).to(device, non_blocking=non_blocking)
            current_grid = current_grid.unsqueeze(1).to(
                device, non_blocking=non_blocking
            )
            probabilities = model(next_grid).sigmoid()
            if use_reconcile and hasattr(model, "solve"):
                predicted = model.solve(
                    next_grid,
                    solver=solver,
                    reconcile_steps=reconcile_steps,
                    num_restarts=num_restarts,
                )
            elif use_reconcile and hasattr(model, "reconcile"):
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


def evaluate_multistep_rollback(
    model,
    start_boards,
    steps_back=5,
    solver="hybrid",
    reconcile_steps=48,
    num_restarts=4,
):
    """Roll boards backward K steps and report exact forward replay rates at each depth."""
    if steps_back < 1:
        raise ValueError("steps_back must be >= 1.")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    targets = torch.tensor(
        np.asarray(start_boards), dtype=torch.float32, device=device
    ).unsqueeze(1)
    current = targets.clone()
    alive = torch.ones(targets.size(0), dtype=torch.bool, device=device)
    rates = []
    with torch.no_grad():
        for depth in range(1, steps_back + 1):
            if alive.any():
                active_idx = alive.nonzero(as_tuple=False).squeeze(-1)
                if hasattr(model, "solve"):
                    pred = model.solve(
                        current[active_idx],
                        solver=solver,
                        reconcile_steps=reconcile_steps,
                        num_restarts=num_restarts,
                    )
                else:
                    pred = (model(current[active_idx]).sigmoid() > 0.5).float()
                step_ok = (
                    (life_probabilities(pred) == current[active_idx])
                    .flatten(1)
                    .all(dim=1)
                )
                current[active_idx] = pred
                alive[active_idx] = step_ok
            replayed = current.clone()
            for _ in range(depth):
                replayed = life_probabilities(replayed)
            exact = (
                alive
                & (replayed == targets).flatten(1).all(dim=1)
            ).float().mean().item()
            rates.append(exact)
    model.train(was_training)
    return rates


def save_checkpoint(model, path, config=None):
    """Save model weights and architecture config atomically."""
    merged_config = dict(config) if config is not None else {}
    merged_config.update(
        {
            "channels": model.channels,
            "guess_blocks": model.guess_blocks,
            "reconcile_blocks": model.reconcile_blocks,
            "lookback_blocks": getattr(model, "lookback_blocks", 0),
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
        config["channels"],
        config["guess_blocks"],
        config["reconcile_blocks"],
        lookback_blocks=config.get("lookback_blocks", 0),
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
    use_amp=True,
    d4_augment=True,
    lookback_weight=0.35,
):
    if epochs <= 0 or lr <= 0 or consistency_weight < 0:
        raise ValueError("epochs/lr must be positive; consistency_weight nonnegative.")
    if len(dataloader) == 0:
        raise ValueError("Cannot train with an empty dataloader.")
    device = next(model.parameters()).device
    non_blocking = device.type == "cuda"
    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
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
            solver="reconcile",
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
        for batch in dataloader:
            if len(batch) == 2:
                next_grid, current_grid = batch
                prev2_grid = None
                has_tm2 = None
            else:
                next_grid, current_grid, prev2_grid, has_tm2 = batch
                prev2_grid = prev2_grid.unsqueeze(1).to(
                    device, non_blocking=non_blocking
                )
                has_tm2 = has_tm2.to(device, non_blocking=non_blocking)

            next_grid = next_grid.unsqueeze(1).to(
                device, non_blocking=non_blocking
            )
            current_grid = current_grid.unsqueeze(1).to(
                device, non_blocking=non_blocking
            )
            if d4_augment:
                if prev2_grid is not None:
                    next_grid, current_grid, prev2_grid = apply_d4_augmentation(
                        next_grid, current_grid, prev2_grid
                    )
                else:
                    next_grid, current_grid = apply_d4_augmentation(
                        next_grid, current_grid
                    )

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type, enabled=amp_enabled
            ):
                guess_logits, logits_tm2 = model.forward_with_lookback(next_grid)

            with torch.amp.autocast(device_type=device.type, enabled=False):
                loss_guess = reverse_loss(
                    guess_logits, current_grid, next_grid, consistency_weight
                )
                if (
                    logits_tm2 is not None
                    and prev2_grid is not None
                    and has_tm2 is not None
                    and float(has_tm2.sum().item()) > 0
                ):
                    m = has_tm2.view(-1, 1, 1, 1)
                    denom = m.sum() * (next_grid.size(-2) * next_grid.size(-1)) + 1e-6
                    bce_2 = (
                        F.binary_cross_entropy_with_logits(
                            logits_tm2.float(),
                            prev2_grid.float(),
                            reduction="none",
                        )
                        * m
                    ).sum() / denom
                    soft_tm1 = life_probabilities(
                        logits_tm2.float().sigmoid()
                    ).clamp(1e-6, 1 - 1e-6)
                    cons_2 = (
                        F.binary_cross_entropy(
                            soft_tm1, current_grid.float(), reduction="none"
                        )
                        * m
                    ).sum() / denom
                    loss_guess = loss_guess + lookback_weight * (bce_2 + 0.4 * cons_2)

            with torch.no_grad():
                patch_corrupt = sample_local_patch_corruption(current_grid)
                patch_minima = reconcile_useful_flips(
                    patch_corrupt, next_grid, max_rounds=8
                )
                post_flip = reconcile_useful_flips(
                    (guess_logits.detach().float().sigmoid() > 0.5).float(),
                    next_grid,
                    max_rounds=8,
                )

            with torch.amp.autocast(
                device_type=device.type, enabled=amp_enabled
            ):
                flip_patch, err_patch, _ = model.flip_logits(
                    patch_minima, next_grid
                )
                flip_guess, err_guess, _ = model.flip_logits(
                    post_flip, next_grid
                )

            with torch.amp.autocast(device_type=device.type, enabled=False):
                near_patch = F.max_pool2d(
                    F.pad(err_patch.float(), (2, 2, 2, 2), mode="circular"),
                    kernel_size=5,
                    stride=1,
                )
                loss_patch = (
                    F.binary_cross_entropy_with_logits(
                        flip_patch.float(),
                        (patch_minima != current_grid).float(),
                        reduction="none",
                    )
                    * (1.0 + 4.0 * near_patch)
                ).mean()

                near_guess = F.max_pool2d(
                    F.pad(err_guess.float(), (2, 2, 2, 2), mode="circular"),
                    kernel_size=5,
                    stride=1,
                )
                p_flip = flip_guess.float().sigmoid()
                soft_repaired = post_flip * (1.0 - p_flip) + (1.0 - post_flip) * p_flip
                loss_repair = 0.5 * (
                    F.binary_cross_entropy_with_logits(
                        flip_guess.float(),
                        (post_flip != current_grid).float(),
                        reduction="none",
                    )
                    * (1.0 + 4.0 * near_guess)
                ).mean() + F.binary_cross_entropy(
                    life_probabilities(soft_repaired).clamp(1e-6, 1 - 1e-6),
                    next_grid.float(),
                )

                loss = loss_guess + loss_patch + loss_repair

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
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
                    solver="reconcile",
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
        description=(
            "Learn a reverse Conway's Game of Life solver combining a multi-scale "
            "2-step lookback neural guesser, exact neural-guided bitset toroidal "
            "row-transfer, and local flip reconciliation."
        )
    )
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument(
        "--dataset",
        choices=("mixed", "random", "patterns"),
        default="mixed",
        help="Training data distribution (default: mixed random + realistic patterns).",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--guess-blocks", type=int, default=6)
    parser.add_argument("--reconcile-blocks", type=int, default=2)
    parser.add_argument(
        "--lookback-blocks",
        type=int,
        default=3,
        help="Residual blocks for rough 2-step lookback secondary input (0 disables).",
    )
    parser.add_argument(
        "--solver",
        choices=("hybrid", "reconcile", "bitset"),
        default="hybrid",
        help="Inference solver: hybrid (bitset + reconcile fallback), reconcile, or bitset.",
    )
    parser.add_argument("--reconcile-steps", type=int, default=96)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--consistency-weight", type=float, default=0.3)
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=200,
        help="Number of boards in each benchmark test suite (random, pattern, dense).",
    )
    parser.add_argument(
        "--multistep-eval",
        type=int,
        default=5,
        help="Steps backward to test exact chain rollback on realistic boards (0 disables).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision.",
    )
    parser.add_argument(
        "--no-d4-augment",
        action="store_true",
        help="Disable dihedral D4 rotation/reflection training augmentation.",
    )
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
    if (
        (not args.eval_only and args.epochs < 1)
        or args.lr <= 0
        or args.consistency_weight < 0
    ):
        parser.error("epochs/lr must be positive; consistency-weight nonnegative.")
    if (
        args.channels < 1
        or args.guess_blocks < 1
        or args.reconcile_blocks < 1
        or args.lookback_blocks < 0
    ):
        parser.error(
            "channels, guess-blocks, and reconcile-blocks must be positive; "
            "lookback-blocks must be nonnegative."
        )
    if args.reconcile_steps < 0 or args.restarts < 1 or args.eval_samples < 1:
        parser.error(
            "reconcile-steps must be nonnegative, restarts >= 1, eval-samples >= 1."
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Using CUDA GPU: {gpu_name} (AMP={'off' if args.no_amp else 'on'})")
    else:
        print(f"Using device: {device}")

    pin_memory = device.type == "cuda"
    train_loader = None
    validation_loader = None
    if not args.eval_only:
        print(
            f"Generating {args.samples} '{args.dataset}' samples "
            f"(grid={args.grid_size}x{args.grid_size})"
        )
        dataset = generate_trajectory_dataset(
            args.samples,
            args.grid_size,
            dataset_type=args.dataset,
            seed=args.seed,
        )
        train_end = int(args.samples * 0.8)
        validation_end = int(args.samples * 0.9)
        train_loader = DataLoader(
            GameOfLifeDataset(dataset[:train_end]),
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=pin_memory,
        )
        validation_loader = DataLoader(
            GameOfLifeDataset(dataset[train_end:validation_end]),
            batch_size=args.batch_size,
            pin_memory=pin_memory,
        )

    if args.load_checkpoint:
        try:
            model, _ = load_checkpoint(args.load_checkpoint, device=device)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.channels = model.channels
        args.guess_blocks = model.guess_blocks
        args.reconcile_blocks = model.reconcile_blocks
        args.lookback_blocks = model.lookback_blocks
        print(
            f"Loaded checkpoint from {args.load_checkpoint} "
            f"(channels={model.channels}, guess_blocks={model.guess_blocks}, "
            f"reconcile_blocks={model.reconcile_blocks}, "
            f"lookback_blocks={model.lookback_blocks})"
        )
    else:
        model = ReverseLifeReconciler(
            args.channels,
            args.guess_blocks,
            args.reconcile_blocks,
            lookback_blocks=args.lookback_blocks,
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
            use_amp=not args.no_amp,
            d4_augment=not args.no_d4_augment,
        )

    # Evaluate on held-out random, realistic pattern, and dense pattern benchmarks
    rng_eval = np.random.default_rng(args.seed + 1000)
    random_eval = [
        (next_state(g), g)
        for g in (
            generate_grid(args.grid_size, prob_alive=0.3, rng=rng_eval)
            for _ in range(args.eval_samples)
        )
    ]
    pattern_eval = generate_pattern_dataset(
        args.eval_samples,
        args.grid_size,
        min_motifs=2,
        max_motifs=4,
        max_warmup=3,
        seed=args.seed + 2000,
    )
    dense_pattern_eval = generate_pattern_dataset(
        args.eval_samples,
        args.grid_size,
        min_motifs=5,
        max_motifs=8,
        max_warmup=3,
        seed=args.seed + 3000,
    )

    suites = [
        ("Random 30%-alive", random_eval),
        ("Realistic Patterns (2-4 motifs)", pattern_eval),
        ("Dense Patterns (5-8 motifs)", dense_pattern_eval),
    ]
    for suite_name, suite_data in suites:
        loader = DataLoader(
            GameOfLifeDataset(suite_data),
            batch_size=args.batch_size,
            pin_memory=pin_memory,
        )
        guess_metrics = evaluate_model(model, loader, use_reconcile=False)
        t0 = time.perf_counter()
        solved_metrics = evaluate_model(
            model,
            loader,
            reconcile_steps=args.reconcile_steps,
            num_restarts=args.restarts,
            use_reconcile=True,
            solver=args.solver,
        )
        elapsed = time.perf_counter() - t0
        print(f"\n=== Benchmark: {suite_name} ({len(suite_data)} boards) ===")
        print(
            f"  Neural guess only:  pred_acc={guess_metrics['predecessor_accuracy']:.4f}, "
            f"fwd_acc={guess_metrics['forward_accuracy']:.4f}, "
            f"valid={guess_metrics['valid_predecessor_rate']:.4f}"
        )
        print(
            f"  Solver ({args.solver}):   pred_acc={solved_metrics['predecessor_accuracy']:.4f}, "
            f"fwd_acc={solved_metrics['forward_accuracy']:.4f}, "
            f"valid={solved_metrics['valid_predecessor_rate']:.4f}, "
            f"avg_errs={solved_metrics['avg_forward_errors']:.2f} ({elapsed:.1f}s)"
        )

    if args.multistep_eval > 0:
        n_chain = min(100, args.eval_samples)
        rng_ch = np.random.default_rng(args.seed + 4000)
        start_boards = []
        for _ in range(n_chain):
            b = generate_pattern_grid(
                args.grid_size, min_motifs=2, max_motifs=4, max_warmup=0, rng=rng_ch
            )
            for _ in range(args.multistep_eval):
                b = next_state(b)
            start_boards.append(b)
        t0 = time.perf_counter()
        rates = evaluate_multistep_rollback(
            model,
            start_boards,
            steps_back=args.multistep_eval,
            solver=args.solver,
            reconcile_steps=min(48, args.reconcile_steps),
            num_restarts=min(4, args.restarts),
        )
        elapsed = time.perf_counter() - t0
        summary = ", ".join(
            f"t-{k}: {r * 100:.1f}%" for k, r in enumerate(rates, start=1)
        )
        print(
            f"\n=== Multi-step exact rollback ({n_chain} pattern trajectories, {elapsed:.1f}s) ==="
        )
        print(f"  {summary}")

    if args.checkpoint:
        save_checkpoint(model, args.checkpoint, config=vars(args))
        print(f"\nSaved model to {args.checkpoint}")
        print(
            f"Resume training and overwrite the same checkpoint with:\n"
            f"  python main.py --load-checkpoint {args.checkpoint} "
            f"--checkpoint {args.checkpoint} --epochs {args.epochs}"
        )

    test_next_grid, test_current_grid = pattern_eval[0]
    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor(
            test_next_grid, dtype=torch.float32, device=device
        )[None, None]
        predicted = (
            model.solve(
                input_tensor,
                solver=args.solver,
                reconcile_steps=args.reconcile_steps,
                num_restarts=args.restarts,
            )[0, 0]
            .cpu()
            .numpy()
        )
    print("\nSample realistic pattern - Next board (input):\n", test_next_grid)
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
