import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from main import (
    GameOfLifeDataset,
    ReverseCNN,
    evaluate_model,
    life_probabilities,
    next_state,
    reverse_loss,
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

    def test_model_preserves_shape_and_wraparound_translation(self):
        torch.manual_seed(7)
        model = ReverseCNN(channels=8, blocks=2).eval()
        for size in (5, 10):
            board = torch.randn(2, 1, size, size)
            with torch.no_grad():
                output = model(board)
                shifted = model(torch.roll(board, (2, -1), dims=(-2, -1)))
            self.assertEqual(output.shape, board.shape)
            torch.testing.assert_close(
                shifted, torch.roll(output, (2, -1), dims=(-2, -1)),
                atol=2e-6, rtol=1e-5,
            )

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

    def test_training_updates_weights_and_handles_validation(self):
        torch.manual_seed(7)
        board = np.zeros((5, 5), dtype=int)
        board[2, 1:4] = 1
        loader = DataLoader(
            GameOfLifeDataset([(next_state(board), board)]), batch_size=1
        )
        model = ReverseCNN(channels=8, blocks=1)
        before = model.layers[0].weight.detach().clone()
        history = train_model(
            model, loader, epochs=2, validation_dataloader=loader
        )
        self.assertEqual(len(history), 2)
        self.assertTrue(np.isfinite(history[0]["loss"]))
        self.assertFalse(torch.equal(before, model.layers[0].weight))
        self.assertIn("forward_accuracy", history[0])

    def test_loss_has_finite_gradients_for_extreme_logits(self):
        logits = torch.full((2, 1, 5, 5), -100.0, requires_grad=True)
        current = torch.ones_like(logits)
        target = torch.ones_like(logits)
        loss = reverse_loss(logits, current, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
