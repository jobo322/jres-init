"""Numerical and integration tests, all runnable without real spectra."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from jres.config import Config
from jres.data import Sample, make_batch, read_sample, simulate, write_sample
from jres.fit import estimate_singlet, refine
from jres.learning import assign, objective
from jres.model import Initializer
from jres.physics import basis, reconstruction_loss, torch_basis
from jres.predict import initialize
from jres.runtime import load_checkpoint, save_checkpoint


def config(slots=1, sign=1):
    cfg = Config.load(Path(__file__).parents[1] / "config.toml")
    cfg = replace(cfg, model=replace(cfg.model, slots=slots), grid=replace(cfg.grid, sign=sign))
    cfg.check()
    return cfg


class PhysicsTests(unittest.TestCase):
    def test_analytic_echo_and_sign(self):
        t = np.array([0.0, 1 / 28])
        f = np.array([0.0, 7.0])
        for sign in (-1, 1):
            y = basis([0, 7, 1, 3], t, f, sign)
            # At f=0, the two satellites contribute +/- 7/(2*(1+49)) after 1/4 rotation.
            self.assertAlmostEqual(y[0, 0].real, 0.51)
            self.assertAlmostEqual(y[1, 0].real, np.exp(-3 / 28) * (0.5 - sign * 0.07))
            self.assertAlmostEqual(y[1, 0].imag, 0.0)

    def test_numpy_and_torch_agree(self):
        t, f = config().grid.axes()
        theta = np.array([[[1.4, 7.2, 0.4, 2.2], [0.8, 6.8, 0.5, 3.1]]])
        for sign in (-1, 1):
            real, imag = torch_basis(torch.tensor(theta), torch.tensor(t), torch.tensor(f), sign)
            np.testing.assert_allclose(
                real.numpy() + 1j * imag.numpy(), basis(theta, t, f, sign), rtol=1e-11, atol=1e-12
            )

    def test_joint_fit_complex_coefficients_and_nuisance(self):
        cfg = config(2)
        t, f = cfg.grid.axes()
        theta = np.array([[0.6, 6.3, 0.6, 3.1], [2.1, 7.5, 0.5, 1.2]])
        coeff = np.array([0.42 + 0.57j, -0.15 - 0.25j])
        y = (coeff[:, None, None] * basis(theta, t, f)).sum(0)
        y += 2j * basis([1.1, 0, 0.5, 4], t, f, singlet=True)
        nuisance = np.array([[1.1, 0.5, 4]])
        result = refine(y, theta + [0.16, -0.13, 0.15, 0.6], cfg, nuisance)
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.theta, theta, atol=2e-5)
        np.testing.assert_allclose(result.coefficients, coeff, atol=2e-6)
        np.testing.assert_allclose(result.nuisance_coefficients, [2j], atol=2e-6)
        self.assertLess(result.relative_residual, 1e-6)
        self.assertFalse(refine(y, theta[[0, 0]], cfg, max_nfev=0).success)

    def test_projected_filter_with_strong_singlet(self):
        for sign in (1, -1):
            cfg = config(sign=sign)
            model = Initializer(cfg)
            t, f = cfg.grid.axes()
            y = basis([0, 7, 0.6, 3], t, f, sign)
            y += 4 * basis([3, 0, 0.6, 3], t, f, sign, singlet=True)
            pred, _ = initialize(model, y, physical=True, count=1)
            np.testing.assert_allclose(pred[0, :2], [0, 7], atol=0.01)

    def test_unknown_singlet_joint_refinement(self):
        cfg = config()
        t, f = cfg.grid.axes()
        theta = np.array([[0.25, 7.45, 0.81, 1.5]])
        y = basis(theta[0], t, f)
        y += 1.6j * basis([2.7, 0, 0.7, 4.5], t, f, singlet=True)
        start = theta + [0.1, 0.1, -0.1, 1]
        guess = estimate_singlet(y, start, cfg)
        fitted = refine(y, start, cfg, guess, vary_singlet=True)
        np.testing.assert_allclose(fitted.theta, theta, atol=1e-5)
        np.testing.assert_allclose(fitted.nuisance_shapes, [[2.7, 0.7, 4.5]], atol=1e-5)
        np.testing.assert_allclose(fitted.coefficients, [1], atol=1e-5)

    def test_six_distinct_candidates_and_joint_fit(self):
        cfg = config(6)
        theta = np.array([[nu, 7, 0.6, 3] for nu in (-15, -9, -3, 3, 9, 15)])
        signal = basis(theta, *cfg.grid.axes()).sum(0)
        start, _ = initialize(Initializer(cfg), signal, physical=True, count=6)
        result = refine(signal, start, cfg, max_nfev=20)
        self.assertTrue(result.success)
        ordered = result.theta[result.theta[:, 0].argsort()]
        np.testing.assert_allclose(ordered, theta, atol=1e-4)

    def test_reconstruction_is_scale_phase_and_padding_invariant(self):
        cfg = config(3)
        sample = simulate(cfg, np.random.default_rng(3), count=2, with_singlet=True)
        t, f = cfg.grid.axes()
        sample.signal = (sample.coefficients[:, None, None] * basis(sample.labels, t, f)).sum(0)
        nu, gamma, rate = sample.singlets[0]
        sample.signal += 3j * basis([nu, 0, gamma, rate], t, f, singlet=True)
        batch, truth, nuisance = make_batch([sample], cfg, "cpu")
        bank = Initializer(cfg).bank
        # Padding is represented by inactive slots with valid, arbitrary predictions.
        active = truth[..., 3] > 0
        truth[:, 2] = truth[:, 0]
        loss = reconstruction_loss(truth, active, batch, bank.t, bank.f, 1, nuisance)
        self.assertLess(loss.item(), 1e-7)


class PipelineTests(unittest.TestCase):
    def test_supervised_and_unlabelled_files(self):
        cfg = config()
        sample = simulate(cfg, np.random.default_rng(9), count=1, with_singlet=True)
        sample.origin = 1270.25
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.npz"
            write_sample(path, sample, cfg)
            data = read_sample(path, cfg, supervised=True)
            np.testing.assert_allclose(data.labels, sample.labels)
            np.testing.assert_allclose(data.singlets, sample.singlets)
            self.assertEqual(len(read_sample(path, cfg).labels), 0)
            t, f = cfg.grid.axes()
            np.savez(path, signal=sample.signal[:, ::-1], t1_s=t, f2_hz=f[::-1] + sample.origin)
            data = read_sample(path, cfg)
            self.assertEqual(data.origin, sample.origin)
            np.testing.assert_allclose(data.signal, sample.signal)
            np.savez(path, signal=sample.signal, t1_s=t * 2, f2_hz=f)
            with self.assertRaises(ValueError):
                read_sample(path, cfg)

    def test_permutation_and_empty_slots(self):
        params = torch.tensor([[[1.0, 7.0, 1.0, 2.0], [3.0, 5.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]])
        permuted = params[:, [2, 0, 1]]
        torch.testing.assert_close(assign(permuted, params), permuted)

    def test_multi_backward_and_checkpoint(self):
        torch.manual_seed(5)
        cfg = config(6)
        rng = np.random.default_rng(5)
        samples = [simulate(cfg, rng, count=n, with_singlet=n > 0) for n in (0, 2, 6)]
        batch = make_batch(samples, cfg, "cpu")
        model = Initializer(cfg)
        out = model(batch[0])
        self.assertEqual(tuple(out["theta"].shape), (3, 6, 4))
        loss, _ = objective(model, out, batch)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        torch.optim.AdamW(model.parameters()).step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            save_checkpoint(path, {"config": cfg.as_dict(), "model": model.state_dict()})
            restored = load_checkpoint(path, "cpu")
            with torch.no_grad():
                torch.testing.assert_close(
                    model.eval()(batch[0])["theta"], restored(batch[0])["theta"]
                )

    def test_empty_negative_batch(self):
        cfg = config()
        t, f = cfg.grid.axes()
        sample = Sample(np.ones((len(t), len(f)), complex), np.empty((0, 4)), np.empty((0, 3)))
        batch = make_batch([sample], cfg, "cpu")
        model = Initializer(cfg)
        loss, _ = objective(model, model(batch[0]), batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.head[-1].weight.grad).all())


if __name__ == "__main__":
    unittest.main()
