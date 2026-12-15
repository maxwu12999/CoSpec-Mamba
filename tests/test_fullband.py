"""CPU invariants for full-band inference, paired training and spatial evaluation."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import maximum_filter
import torch

from cospec import build_fullband
from cospec.fullband import _prefix
from cospec.report import aggregate, score_pixels, selected
from cospec.splits import SPLITS, load_split, normalize
from cospec.train import run


class FullbandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.wave = np.linspace(400, 890, 24, dtype=np.float32)
        cls.x = torch.randn(2, 24, 15, 15, generator=torch.Generator().manual_seed(7))

    def model(self, arm="shared", **kwargs):
        return build_fullband(self.wave, 3, arm=arm, seed=2, **kwargs).eval()

    @torch.no_grad()
    def test_paired_initialization(self):
        base = self.model("K1")
        rng = torch.get_rng_state()
        count = sum(p.numel() for p in base.parameters())
        ref = base(self.x)["logits"]
        for arm, n in dict(shared=5377, equal=5376, window=5450, adaptive=5450).items():
            net = self.model(arm)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in net.parameters()), count + n)
            weights = {k.replace("operator.encoder.", "operator."): v
                       for k, v in net.state_dict().items() if not k.startswith("operator.adapter.")}
            torch.testing.assert_close(weights, base.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(net(self.x)["logits"], ref, atol=0, rtol=0)

    def test_global_gate(self):
        net = self.model()
        adapter = net.operator.adapter
        self.assertEqual(adapter.logit.shape, torch.Size([]))
        self.assertEqual(adapter.logit.sigmoid().item(), 0.5)
        net(self.x)["logits"].sum().backward()
        self.assertGreater(adapter.out.weight.grad.abs().max().item(), 0)
        self.assertEqual(adapter.logit.grad.item(), 0)
        self.assertEqual(adapter.near.weight.grad.abs().max().item(), 0)
        net.zero_grad(set_to_none=True)
        with torch.no_grad():
            adapter.out.weight.normal_(0, 0.02)
            adapter.logit.fill_(0.7)
        net(self.x)["logits"].sum().backward()
        self.assertGreater(abs(adapter.logit.grad.item()), 0)

    @torch.no_grad()
    def test_window_and_interventions_after_projection_update(self):
        adaptive, window = self.model("adaptive"), self.model("window")
        adaptive.operator.adapter.out.weight.normal_(0, 0.1)
        window.load_state_dict(adaptive.state_dict())
        expected = window(self.x)["logits"]
        observed = adaptive(self.x, override="mean_logits")["logits"]
        torch.testing.assert_close(expected, observed, atol=0, rtol=0)
        self.assertFalse(torch.equal(observed, adaptive(self.x)["logits"]))
        self.assertFalse(torch.equal(observed, adaptive(self.x, override="mean_alpha")["logits"]))
        with self.assertRaises(ValueError):
            adaptive.train()(self.x, override=0.5)

    def test_tensor_scan_and_gradients(self):
        for size in (1, 2, 7, 8, 225):
            a = torch.rand(1, 2, size, 3, requires_grad=True)
            b = torch.randn_like(a, requires_grad=True)
            values = [b[:, :, 0]]
            for i in range(1, size):
                values.append(values[-1] * a[:, :, i] + b[:, :, i])
            seq, tree = torch.stack(values, 2), _prefix(a, b)
            torch.testing.assert_close(seq, tree)
            if size > 1:
                torch.testing.assert_close(torch.autograd.grad(seq.sum(), (a, b)),
                                           torch.autograd.grad(tree.sum(), (a, b)))
        x = self.x.clone().requires_grad_()
        ref = self.model(backend="reference")(x)["logits"]
        test = self.model()(x)["logits"]
        torch.testing.assert_close(ref, test)
        torch.testing.assert_close(torch.autograd.grad(ref.sum(), x),
                                   torch.autograd.grad(test.sum(), x))

    def test_inputs(self):
        net = self.model()
        with self.assertRaises(ValueError):
            net(self.x, torch.zeros(self.x.shape[:2], dtype=torch.bool))
        with self.assertRaises(ValueError):
            net(self.x[:, :, :-1])
        with self.assertRaises(ValueError):
            net(self.x, override=0.5)
        with self.assertRaises(ValueError):
            build_fullband([1, 1], 4)
        with self.assertRaises(ValueError):
            self.model("unknown")

    def test_frozen_masks(self):
        self.assertEqual(len(SPLITS), 15)
        folds = {}
        for key in SPLITS:
            train, test, wave = load_split(key)
            self.assertTrue((np.diff(wave) > 0).all())
            self.assertFalse(((train > 0) & (test > 0)).any())
            if key.endswith("_R"):
                continue
            self.assertFalse(maximum_filter(train > 0, size=29)[test > 0].any())
            self.assertTrue((np.bincount(train.ravel())[1:] == 100).all())
            self.assertTrue((np.bincount(test.ravel())[1:] >= 30).all())
            if key.endswith("_B"):
                self.assertFalse((folds[key[:-2]] & (test > 0)).any())
            folds[key] = test > 0

    def test_scene_weighting(self):
        rows = [dict(split=s, seed=k, OA=float(s.startswith("LongKou")), AA=k, Macro_F1=0)
                for s in selected("spatial") for k in (1, 2, 3)]
        mean = aggregate(rows, "spatial")["scene_mean"]
        self.assertAlmostEqual(mean["OA"], 1 / 6)
        self.assertEqual(mean["AA"], 2.0)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1], "spatial")

    def test_training_and_checkpoint_replay(self):
        raw = np.random.default_rng(2).normal(size=(12, 11, len(self.wave))).astype("f4")
        train = np.zeros(raw.shape[:2], dtype=np.int64)
        test = np.zeros_like(train)
        train[0, :3] = test[-1, :3] = [1, 2, 3]
        raw[-1] *= 10
        _, mean, _ = normalize(raw, train)
        self.assertEqual(mean, raw[0, :3].astype("f8").mean())
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch("cospec.train.load_cube", return_value=raw), \
                patch("cospec.train.load_split", return_value=(train, test, self.wave)):
            path = Path(tmp)
            args = argparse.Namespace(split="Salinas", cube=None, arm="adaptive", seed=1,
                                      epochs=6, backend="tensor", device="cpu", out=path / "run",
                                      checkpoint=None, interventions=False)
            run(args)
            saved = torch.load(args.out / "final.pt", weights_only=True)
            self.assertEqual(len(saved["history"]), 6)
            args.checkpoint = args.out / "final.pt"
            args.out, args.interventions = path / "replay", True
            run(args)
            replay = json.loads((args.out / "result.json").read_text())
            self.assertEqual(len(replay["interventions"]), 6)
            with np.load(args.out / "test_pixels.npz") as a, np.load(path / "run/test_pixels.npz") as b:
                self.assertTrue(np.array_equal(a["predicted_class"], b["predicted_class"]))
                self.assertEqual(score_pixels(test, a)["OA"], replay["OA"])
                with self.assertRaises(ValueError):
                    score_pixels(train, a)
            args.seed = 2
            with self.assertRaises(ValueError):
                run(args)
