import os
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from main import (
    BitsetToroidalSolver,
    GameOfLifeDataset,
    ReverseLifeReconciler,
    apply_d4_augmentation,
    evaluate_model,
    evaluate_multistep_rollback,
    generate_pattern_dataset,
    generate_trajectory_dataset,
    life_probabilities,
    load_checkpoint,
    local_flip_deltas,
    next_state,
    reconcile_useful_flips,
    reverse_loss,
    sample_local_patch_corruption,
    save_checkpoint,
    solve_board_bitset,
    train_model,
)


class ReverseLifeTests(unittest.TestCase):
    def test_binary_forward_matches_reference_with_wrapping(self):
        rng = np.random.default_rng(7)
        for size in (3, 5, 10):
            board = rng.integers(0, 2, (size, size))
            expected = np.zeros_like(board)
            for row in range(size):
                for col in range(size):
                    neighbors = sum(
                        board[(row + dr) % size, (col + dc) % size]
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr, dc) != (0, 0)
                    )
                    expected[row, col] = neighbors == 3 or (
                        board[row, col] == 1 and neighbors == 2
                    )
            np.testing.assert_array_equal(next_state(board), expected)
            tensor = torch.tensor(board, dtype=torch.float32)[None, None]
            np.testing.assert_array_equal(
                life_probabilities(tensor)[0, 0].numpy(), expected
            )

    def test_soft_forward_matches_binomial_probability(self):
        p = 0.3
        probabilities = torch.full((2, 1, 5, 5), p, requires_grad=True)
        evolved = life_probabilities(probabilities)
        expected = 56 * p**3 * (1 - p)**5 + p * 28 * p**2 * (1 - p)**6
        torch.testing.assert_close(evolved, torch.full_like(evolved, expected))
        evolved.sum().backward()
        self.assertTrue(torch.isfinite(probabilities.grad).all())
        self.assertGreater(probabilities.grad.abs().sum().item(), 0)

    def test_local_flip_deltas_matches_brute_force(self):
        torch.manual_seed(7)
        for size in (3, 5, 10):
            candidate = (torch.rand(2, 1, size, size) < 0.35).float()
            target = (torch.rand(2, 1, size, size) < 0.35).float()
            _, err_cur, delta_e, _ = local_flip_deltas(candidate, target)
            base_err = err_cur.sum(dim=(-2, -1))
            for row in range(size):
                for col in range(size):
                    flipped = candidate.clone()
                    flipped[:, :, row, col] = 1.0 - flipped[:, :, row, col]
                    new_err = (life_probabilities(flipped) - target).abs().sum(
                        dim=(-2, -1)
                    )
                    torch.testing.assert_close(
                        delta_e[:, :, row, col], new_err - base_err
                    )

    def test_reconcile_useful_flips_reduces_error_monotonically(self):
        torch.manual_seed(7)
        candidate = (torch.rand(4, 1, 10, 10) < 0.3).float()
        target = (torch.rand(4, 1, 10, 10) < 0.3).float()
        _, before_err, _, _ = local_flip_deltas(candidate, target)
        resolved = reconcile_useful_flips(candidate, target, max_rounds=1)
        _, after_err, _, _ = local_flip_deltas(resolved, target)
        # Every single-round parallel batch must strictly reduce or preserve error.
        self.assertTrue(
            (after_err.flatten(1).sum(dim=1) <= before_err.flatten(1).sum(dim=1)).all()
        )
        # Verify selected flips in a single round are mutually non-conflicting (distance >= 3).
        flips = (resolved != candidate)
        for batch in range(4):
            coords = flips[batch, 0].nonzero(as_tuple=False).tolist()
            for i, (r1, c1) in enumerate(coords):
                for r2, c2 in coords[i + 1 :]:
                    dr = min(abs(r1 - r2), 10 - abs(r1 - r2))
                    dc = min(abs(c1 - c2), 10 - abs(c1 - c2))
                    self.assertGreaterEqual(max(dr, dc), 3)

    def test_model_preserves_shape_and_wraparound_translation(self):
        torch.manual_seed(7)
        model = ReverseLifeReconciler(
            channels=8, guess_blocks=2, reconcile_blocks=1
        ).eval()
        for size in (3, 5, 10):
            target = (torch.rand(2, 1, size, size) < 0.3).float()
            candidate = (torch.rand(2, 1, size, size) < 0.3).float()
            shift = (2 % size, -1 % size)
            with torch.no_grad():
                guess = model(target)
                guess_shifted = model(torch.roll(target, shift, dims=(-2, -1)))
                flips, _, _ = model.flip_logits(candidate, target)
                flips_shifted, _, _ = model.flip_logits(
                    torch.roll(candidate, shift, dims=(-2, -1)),
                    torch.roll(target, shift, dims=(-2, -1)),
                )
            self.assertEqual(guess.shape, target.shape)
            self.assertEqual(flips.shape, target.shape)
            torch.testing.assert_close(
                guess_shifted,
                torch.roll(guess, shift, dims=(-2, -1)),
                atol=2e-6,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                flips_shifted,
                torch.roll(flips, shift, dims=(-2, -1)),
                atol=2e-6,
                rtol=1e-5,
            )

    def test_sample_local_patch_corruption_is_binary_and_localized(self):
        torch.manual_seed(7)
        board = torch.zeros((4, 1, 10, 10))
        corrupted = sample_local_patch_corruption(board, num_patches=1, flip_prob=1.0)
        self.assertEqual(corrupted.shape, board.shape)
        self.assertTrue(((corrupted == 0) | (corrupted == 1)).all())
        # One 5x5 patch on a 10x10 board flips exactly 25 cells.
        self.assertTrue((corrupted.flatten(1).sum(dim=1) == 25).all())

    def test_reconcile_finds_exact_predecessor_for_blinker(self):
        torch.manual_seed(7)
        board = np.zeros((5, 5), dtype=int)
        board[2, 1:4] = 1
        target = torch.tensor(next_state(board), dtype=torch.float32)[None, None]
        model = ReverseLifeReconciler(
            channels=8, guess_blocks=1, reconcile_blocks=1
        ).eval()
        pred = model.reconcile(target, reconcile_steps=32, num_restarts=4)
        self.assertEqual(pred.shape, target.shape)
        torch.testing.assert_close(life_probabilities(pred), target)

    def test_valid_predecessor_need_not_match_original(self):
        class EmptyPredictor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logit = torch.nn.Parameter(torch.tensor(-20.0))

            def forward(self, x):
                return self.logit.expand_as(x)

        original = np.zeros((5, 5), dtype=int)
        original[0, 0] = 1
        loader = DataLoader(
            GameOfLifeDataset([(next_state(original), original)]), batch_size=1
        )
        model = EmptyPredictor()
        metrics = evaluate_model(model, loader)
        self.assertTrue(model.training)
        self.assertLess(metrics["predecessor_accuracy"], 1)
        self.assertEqual(metrics["forward_accuracy"], 1)
        self.assertEqual(metrics["valid_predecessor_rate"], 1)

    def test_training_updates_both_guesser_and_reconciler(self):
        torch.manual_seed(7)
        board = np.zeros((5, 5), dtype=int)
        board[2, 1:4] = 1
        loader = DataLoader(
            GameOfLifeDataset([(next_state(board), board)]), batch_size=1
        )
        model = ReverseLifeReconciler(
            channels=8, guess_blocks=1, reconcile_blocks=1
        )
        before_guess = model.guess_in.weight.detach().clone()
        before_rec = model.reconcile_in.weight.detach().clone()
        history = train_model(
            model,
            loader,
            epochs=2,
            validation_dataloader=loader,
            val_reconcile_steps=4,
        )
        self.assertEqual(len(history), 2)
        self.assertTrue(np.isfinite(history[0]["loss"]))
        self.assertFalse(torch.equal(before_guess, model.guess_in.weight))
        self.assertFalse(torch.equal(before_rec, model.reconcile_in.weight))
        self.assertIn("forward_accuracy", history[0])
        self.assertIn("valid_predecessor_rate", history[0])

    def test_checkpoint_roundtrip_and_incompatible_rejection(self):
        torch.manual_seed(7)
        model = ReverseLifeReconciler(
            channels=8, guess_blocks=2, reconcile_blocks=1
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "model.pt")
            save_checkpoint(model, ckpt_path, config={"epochs": 5})
            loaded, cfg = load_checkpoint(ckpt_path)
            self.assertEqual(loaded.channels, 8)
            self.assertEqual(loaded.guess_blocks, 2)
            self.assertEqual(loaded.reconcile_blocks, 1)
            self.assertEqual(cfg["epochs"], 5)
            for key, tensor in model.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[key], tensor)

            # Overwriting the same checkpoint file succeeds atomically.
            save_checkpoint(loaded, ckpt_path, config={"epochs": 10})
            _, cfg2 = load_checkpoint(ckpt_path)
            self.assertEqual(cfg2["epochs"], 10)

            # Incompatible legacy checkpoint raises a clear ValueError.
            legacy_path = os.path.join(tmpdir, "legacy.pt")
            torch.save(
                {"model_state_dict": {}, "config": {"channels": 64, "blocks": 3}},
                legacy_path,
            )
            with self.assertRaises(ValueError):
                load_checkpoint(legacy_path)

    def test_loss_has_finite_gradients_for_extreme_logits(self):
        logits = torch.full((2, 1, 5, 5), -100.0, requires_grad=True)
        current = torch.ones_like(logits)
        target = torch.ones_like(logits)
        loss = reverse_loss(logits, current, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_pattern_and_trajectory_datasets_satisfy_forward_life(self):
        patterns = generate_pattern_dataset(8, 10, min_motifs=2, max_motifs=4, seed=11)
        self.assertEqual(len(patterns), 8)
        for nxt, cur in patterns:
            self.assertEqual(nxt.shape, (10, 10))
            np.testing.assert_array_equal(next_state(cur), nxt)

        trajs = generate_trajectory_dataset(12, 10, dataset_type="mixed", seed=12)
        self.assertEqual(len(trajs), 12)
        for s_t, s_tm1, s_tm2, has_tm2 in trajs:
            np.testing.assert_array_equal(next_state(s_tm1), s_t)
            if has_tm2 > 0.5:
                np.testing.assert_array_equal(next_state(s_tm2), s_tm1)

    def test_bitset_toroidal_solver_finds_exact_predecessor_across_sizes(self):
        rng = np.random.default_rng(19)
        for size in (3, 5, 10):
            board = (
                generate_pattern_dataset(1, size, min_motifs=2, max_motifs=3, seed=size)[0][1]
                if size >= 5
                else rng.integers(0, 2, (size, size))
            )
            target = next_state(board)
            probs = np.where(board == 1, 0.85, 0.15).astype(np.float32)
            sol, ok = solve_board_bitset(target, probs)
            self.assertTrue(ok)
            np.testing.assert_array_equal(next_state(sol.astype(np.int64)), target)

        with self.assertRaises(ValueError):
            BitsetToroidalSolver(13)

    def test_two_step_lookback_model_equivariance_training_and_checkpoint(self):
        torch.manual_seed(7)
        model = ReverseLifeReconciler(
            channels=8, guess_blocks=2, reconcile_blocks=1, lookback_blocks=1
        ).eval()
        target = (torch.rand(2, 1, 6, 6) < 0.3).float()
        shift = (2, -1)
        with torch.no_grad():
            g1, lb1 = model.forward_with_lookback(target)
            g2, lb2 = model.forward_with_lookback(
                torch.roll(target, shift, dims=(-2, -1))
            )
        torch.testing.assert_close(
            g2, torch.roll(g1, shift, dims=(-2, -1)), atol=2e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            lb2, torch.roll(lb1, shift, dims=(-2, -1)), atol=2e-6, rtol=1e-5
        )

        trajs = generate_trajectory_dataset(4, 6, dataset_type="patterns", seed=5)
        loader = DataLoader(GameOfLifeDataset(trajs), batch_size=2)
        before_lb = model.lookback_in.weight.detach().clone()
        before_g = model.guess_in.weight.detach().clone()
        train_model(model, loader, epochs=1, d4_augment=True)
        self.assertFalse(torch.equal(before_lb, model.lookback_in.weight))
        self.assertFalse(torch.equal(before_g, model.guess_in.weight))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "lb.pt")
            save_checkpoint(model, ckpt_path)
            loaded, cfg = load_checkpoint(ckpt_path)
            self.assertEqual(loaded.lookback_blocks, 1)
            self.assertEqual(cfg["lookback_blocks"], 1)

    def test_hybrid_solve_fallback_large_grid_and_multistep_rollback(self):
        torch.manual_seed(7)
        model = ReverseLifeReconciler(
            channels=8, guess_blocks=1, reconcile_blocks=1, lookback_blocks=1
        ).eval()
        # 14x14 exceeds bitset width limit (12) -> seamlessly falls back to reconcile.
        large_target = torch.zeros((1, 1, 14, 14))
        large_target[0, 0, 5, 5:8] = 1.0
        large_pred = model.solve(
            large_target, solver="hybrid", reconcile_steps=4, num_restarts=1
        )
        self.assertEqual(large_pred.shape, large_target.shape)

        # Blinker oscillator replays forward cleanly across 3 backward steps.
        blinker = np.zeros((5, 5), dtype=np.int64)
        blinker[2, 1:4] = 1
        rates = evaluate_multistep_rollback(
            model, [blinker], steps_back=3, solver="hybrid"
        )
        self.assertEqual(rates, [1.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
