"""Run with the patched vLLM package on PYTHONPATH."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from vllm.hq_controls import PhaseTemperatures, rescale, routed_count
from vllm.hq_loop import CoreLoop, physical_buffers, syndrome


class Controls(unittest.TestCase):
    def test_mixed_phases(self):
        phases = PhaseTemperatures(3, 1.2, 0)
        phases.enabled = [True, True, False]
        phases.reset(0, [phases.START, 10])
        phases.reset(1, [phases.START, phases.END])
        temp = SimpleNamespace(np=np.array([0.7, 0.7, 0.0]), copy_to_uva=Mock())
        phases.apply(
            temp,
            [1, 0, 2],
            torch.tensor([phases.START, 10, 1]),
            torch.tensor([0, 1, 0]),
            [2, 2, 1],
        )
        np.testing.assert_allclose(temp.np, [1.2, 0, 0])
        phases.apply(temp, [0], torch.tensor([phases.END]), torch.tensor([2]), [2])
        np.testing.assert_allclose(temp.np, 0)
        phases.reset(0, [phases.END, phases.START])
        self.assertTrue(phases.thinking[0])
        phases.reset(0, [42])
        self.assertFalse(phases.thinking[0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            PhaseTemperatures(1, float("nan"), 0)
        with patch.dict("os.environ", HQ_EXPERTS="0"), self.assertRaises(ValueError):
            routed_count(SimpleNamespace(num_experts_per_tok=8, num_experts=256))

    def test_mass(self):
        logits = torch.randn(32, 256) + 1000
        probs = logits.softmax(-1)
        for k in (4, 8, 10):
            selected = probs.topk(k).values
            normalized = selected / selected.sum(-1, True)
            target = selected / probs.topk(8).values.sum(-1, True)
            torch.testing.assert_close(rescale(logits, normalized, k), target)

    def test_overlapping_views(self):
        page = torch.arange(32, dtype=torch.int32)
        views = [page[4:12], page[7::2], page.view(torch.uint8), torch.empty(0)]
        buffers = list(physical_buffers(views))
        self.assertEqual(len(buffers), 1)
        torch.testing.assert_close(buffers[0], page.view(torch.uint8))
        buffers[0].zero_()
        self.assertEqual(page.count_nonzero(), 0)

    def test_failure_restores_first_pass(self):
        state = torch.tensor([0])
        loop = CoreLoop("2", {})
        loop.enter = lambda a, prev, step: prev

        def run(layers, h, positions, previous=None, step=0):
            state.fill_(1 if previous is None else 9)
            if previous is not None:
                raise RuntimeError("extra pass failed")
            return h

        loop.run = run
        with (
            patch("vllm.hq_loop.stores", return_value=[state]),
            self.assertRaisesRegex(RuntimeError, "extra pass failed"),
        ):
            loop(None, torch.ones(1, 8192), None)
        self.assertEqual(state.item(), 1)

    def test_adaptive_and_cache(self):
        x = torch.ones(2, 4, 2048)
        x[1, :2] *= -1
        x = x.flatten(1)
        torch.testing.assert_close(syndrome(x), torch.tensor([0.0, 4.0]))
        storage = [torch.zeros(3), torch.zeros(2, dtype=torch.int8)]
        loop = CoreLoop("auto", {})
        loop.enter = lambda a, prev, step: prev

        def run(layers, h, positions, previous=None, step=0):
            for t in storage:
                self.assertEqual(t.sum(), 0)
                t.fill_(1 if previous is None else 9)
            return h * 2

        loop.run = run
        with patch("vllm.hq_loop.stores", return_value=storage):
            out = loop(None, x, None)
        torch.testing.assert_close(out[0], x[0] * 2)
        torch.testing.assert_close(out[1], x[1] * 8)
        for t in storage:
            torch.testing.assert_close(t, torch.ones_like(t))


if __name__ == "__main__":
    unittest.main()
