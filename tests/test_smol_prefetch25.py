"""Exercise the D3D11 prefetch ABI on host buffers without loading a DLL."""

import ctypes as c
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import smol_d3d11 as dx


def ids(*tokens):
    return np.array([tokens], dtype=np.int64)


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        self.dll = Mock()
        self.dll.aim_create.return_value = 57
        self.dll.aim_adapter.return_value = b"GPU 0"
        self.dll.aim_project_next.side_effect = self.combined
        self.dll.aim_lookup.side_effect = self.lookup
        self.dll.aim_project.side_effect = self.project
        vocab = patch.object(dx, "VOCAB", 6)
        vocab.start()
        self.addCleanup(vocab.stop)
        with patch.object(dx, "_load", return_value=self.dll):
            self.head = dx.PrefetchHead(np.zeros((dx.WIDTH, dx.VOCAB), "u2"), 0, "test.dll", "f"*64)
        self.hidden = np.arange(dx.WIDTH, dtype="f4").reshape(1, 1, -1)
        self.vector = -self.hidden
        # A tie between negative and positive zero selects the lower index.
        self.scores = np.array([[[-3, -1, -0.0, +0.0, -2, -4]]], dtype="f4")
        self.token = 2

    def combined(self, handle, x, scores, token, embedding):
        self.assertEqual(handle, 57)
        self.assertEqual(c.string_at(x, self.hidden.nbytes), self.hidden.tobytes())
        c.memmove(scores, self.scores.ctypes.data, self.scores.nbytes)
        c.cast(token, c.POINTER(c.c_int32))[0] = self.token
        c.memmove(embedding, self.vector.ctypes.data, self.vector.nbytes)
        return 0

    def lookup(self, handle, x, rows, out):
        tokens = np.frombuffer(c.string_at(x, rows * 4), dtype="i4")
        result = np.repeat(tokens.astype("f4"), dx.WIDTH)
        c.memmove(out, result.ctypes.data, result.nbytes)
        return 0

    def project(self, handle, x, rows, out):
        result = np.repeat(self.scores, rows, axis=1)
        c.memmove(out, result.ctypes.data, result.nbytes)
        return 0

    def test_signed_zero_scores_and_embedding_preserved_for_one_lookup(self):
        self.assertTrue(self.head.info["prefetch"])
        scores = self.head.project(self.hidden)
        np.testing.assert_array_equal(scores.view("u4"), self.scores.view("u4"))
        hit = self.head.lookup(ids(2))
        np.testing.assert_array_equal(hit.view("u4"), self.vector.view("u4"))
        self.dll.aim_lookup.assert_not_called()
        self.dll.aim_project.assert_not_called()
        np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
        self.dll.aim_lookup.assert_called_once()
        self.assertEqual(self.head.calls, dict(lookup=2, project=1))
        self.assertEqual(self.head.stats, dict(combined=1, hits=1, misses=1, mismatches=0))

    def test_nonfinite_score_disables_reuse_even_when_the_selected_token_matches(self):
        self.scores[0, 0, self.token] = np.nan
        self.head.project(self.hidden)
        np.testing.assert_array_equal(self.head.lookup(ids(self.token)), self.token)
        self.assertEqual(self.head.stats, dict(combined=1, hits=0, misses=1, mismatches=1))

    def test_wrong_tie_winner_is_discarded_even_when_requested(self):
        self.token = 3
        self.head.project(self.hidden)
        np.testing.assert_array_equal(self.head.lookup(ids(3)), 3)
        self.dll.aim_lookup.assert_called_once()
        self.assertEqual(self.head.stats, dict(combined=1, hits=0, misses=1, mismatches=1))

    def test_correct_argmax_does_not_allow_a_nonfinite_vector(self):
        self.vector[0, 0, -1] = np.inf
        self.head.project(self.hidden)
        np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
        self.dll.aim_lookup.assert_called_once()
        self.assertEqual(self.head.stats, dict(combined=1, hits=0, misses=1, mismatches=1))
        with self.assertRaisesRegex(ValueError, "prefetch"):
            self.head.check_greedy(1, 1)

    def test_forced_token_discards_even_a_later_matching_id(self):
        self.head.project(self.hidden)
        np.testing.assert_array_equal(self.head.lookup(ids(4)), 4)
        np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
        self.assertEqual(self.head.stats, dict(combined=1, hits=0, misses=2, mismatches=0))

    def test_sequence_reset_and_greedy_accounting(self):
        for _ in range(2):
            self.head.reset_sequence()
            np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
            for step in range(3):
                if step:
                    np.testing.assert_array_equal(self.head.lookup(ids(2)), self.vector)
                self.head.project(self.hidden)
        self.head.check_greedy(2, 3)
        self.assertEqual(self.dll.aim_lookup.call_count, 2)
        self.assertEqual(self.dll.aim_project_next.call_count, 6)
        for runs, steps in ((1, 6), (2, 4)):
            with self.assertRaisesRegex(ValueError, "prefetch"):
                self.head.check_greedy(runs, steps)
        self.head.lookup(ids(2))
        with self.assertRaisesRegex(ValueError, "prefetch"):
            self.head.check_greedy(2, 3)

    def test_multirow_lookup_and_projection_invalidate_the_pending_vector(self):
        self.head.project(self.hidden)
        result = self.head.lookup(ids(2, 5))
        self.assertEqual(result.shape, (1, 2, dx.WIDTH))
        np.testing.assert_array_equal(result[0, :, 0], [2, 5])
        np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
        self.head.project(self.hidden)
        batch = self.head.project(np.repeat(self.hidden, 2, axis=1))
        np.testing.assert_array_equal(batch, np.repeat(self.scores, 2, axis=1))
        np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
        self.dll.aim_project.assert_called_once()
        self.assertEqual(self.head.calls, dict(lookup=3, project=3))
        self.assertEqual(self.head.stats, dict(combined=2, hits=0, misses=3, mismatches=0))

    def test_projection_error_clears_previous_result_and_does_not_count(self):
        self.head.project(self.hidden)
        self.dll.aim_project_next.side_effect = [1]
        self.dll.aim_error.return_value = b"Map failed"
        with self.assertRaisesRegex(RuntimeError, "Map failed"):
            self.head.project(self.hidden)
        np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
        self.assertEqual(self.head.calls, dict(lookup=1, project=1))
        self.assertEqual(self.head.stats, dict(combined=1, hits=0, misses=1, mismatches=0))

    def test_invalid_inputs_cannot_reuse_a_cached_result(self):
        self.head.project(self.hidden)
        with self.assertRaises(ValueError):
            self.head.lookup(ids(2).astype("i4"))
        np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
        self.head.project(self.hidden)
        with self.assertRaises(ValueError):
            self.head.project(self.hidden.astype("f8"))
        np.testing.assert_array_equal(self.head.lookup(ids(2)), 2)
        self.assertEqual(self.head.stats, dict(combined=2, hits=0, misses=2, mismatches=0))
