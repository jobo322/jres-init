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


class BileAcidsTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).parents[1]
        self.cfg = Config.load(self.repo / "config_biliares.toml")

    def test_config_biliares_and_pilot_backwards_compatibility(self):
        self.assertEqual(self.cfg.grid.points, 1024)
        self.assertEqual(self.cfg.model.slots, 6)
        self.assertGreaterEqual(self.cfg.model.gamma_max, 6.0)
        self.assertEqual(self.cfg.simulation.mode, "bile_acids")
        pilot = self.repo / "examples" / "pilot.pt"
        if pilot.is_file():
            model = load_checkpoint(pilot, "cpu")
            self.assertEqual(model.cfg.simulation.mode, "generic")

    def test_priors_loading_via_path_and_env(self):
        import os
        from jres.bile_acids import DEFAULT_PRIORS_ENV, SPECIES_ORDER, load_priors, resolve_priors_path

        resolved = resolve_priors_path()
        priors = load_priors(resolved)
        self.assertEqual(len(priors.traces), 5)
        self.assertEqual(len(priors.complete_traces), 2)
        self.assertEqual(len(priors.profiles), 24)
        for sp in SPECIES_ORDER:
            self.assertGreater(priors.fwhm_medians_hz[sp], 5.0)

        old = os.environ.get(DEFAULT_PRIORS_ENV)
        try:
            os.environ[DEFAULT_PRIORS_ENV] = str(resolved)
            self.assertEqual(resolve_priors_path(), resolved)
        finally:
            if old is None:
                os.environ.pop(DEFAULT_PRIORS_ENV, None)
            else:
                os.environ[DEFAULT_PRIORS_ENV] = old

    def test_hierarchical_reproducibility_bounds_and_ordering(self):
        from jres.bile_acids import SPECIES_ORDER, load_priors, simulate_bile_acids

        priors = load_priors()
        s1 = simulate_bile_acids(
            self.cfg, np.random.default_rng(1234), count=6, with_singlet=True, priors=priors
        )
        s2 = simulate_bile_acids(
            self.cfg, np.random.default_rng(1234), count=6, with_singlet=True, priors=priors
        )
        np.testing.assert_array_equal(s1.signal, s2.signal)
        np.testing.assert_array_equal(s1.labels, s2.labels)
        np.testing.assert_array_equal(s1.coefficients, s2.coefficients)
        np.testing.assert_array_equal(s1.singlets, s2.singlets)
        self.assertEqual(s1.species, SPECIES_ORDER)

        m = self.cfg.model
        lo = np.array([-m.center_limit, m.j_min, m.gamma_min, m.rate_min])
        hi = np.array([m.center_limit, m.j_max, m.gamma_max, m.rate_max])

        broad_gammas = []
        narrow_gammas = []
        rng = np.random.default_rng(77)
        for field_mhz in (600.0, 800.0):
            cfg_f = replace(self.cfg, simulation=replace(self.cfg.simulation, field_mhz=field_mhz))
            for regime in ("narrow", "broad"):
                for _ in range(5):
                    sample = simulate_bile_acids(
                        cfg_f, rng, count=6, with_singlet=False, priors=priors, linewidth_regime=regime
                    )
                    self.assertEqual(sample.signal.shape, (cfg_f.grid.echoes, cfg_f.grid.points))
                    self.assertTrue(np.isfinite(sample.signal).all())
                    self.assertTrue((sample.labels >= lo).all() and (sample.labels <= hi).all())
                    centers = dict(zip(sample.species, sample.labels[:, 0]))
                    self.assertGreater(centers["TCA"], centers["TDCA"])
                    self.assertGreater(centers["TDCA"], centers["TCDCA"])
                    self.assertGreater(centers["TCDCA"], centers["GCA"])
                    self.assertGreater(centers["GCA"], centers["GDCA"])
                    self.assertGreater(centers["GDCA"], centers["GCDCA"])
                    if regime == "broad":
                        broad_gammas.extend(sample.labels[:, 2].tolist())
                    else:
                        narrow_gammas.extend(sample.labels[:, 2].tolist())

        self.assertGreater(np.median(broad_gammas), 2.2)
        self.assertLess(np.median(narrow_gammas), 1.8)

        # Verify generic_fraction mixes bile-acid and generic samples in simulate().
        rng_mix = np.random.default_rng(99)
        mixed = [simulate(self.cfg, rng_mix, stage=5, count=4) for _ in range(40)]
        n_generic = sum(s.species is None for s in mixed)
        self.assertGreater(n_generic, 0)
        self.assertLess(n_generic, len(mixed))

    def test_bile_acid_npz_roundtrip_and_batch_backward(self):
        from jres.bile_acids import load_priors, simulate_bile_acids
        from jres.data import batch_stream

        priors = load_priors()
        sample = simulate_bile_acids(
            self.cfg, np.random.default_rng(55), count=6, with_singlet=True, priors=priors
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bile.npz"
            write_sample(path, sample, self.cfg)
            loaded = read_sample(path, self.cfg, supervised=True)
            self.assertAlmostEqual(loaded.origin, sample.origin)
            np.testing.assert_allclose(loaded.labels, sample.labels)
            np.testing.assert_allclose(loaded.singlets, sample.singlets)
            self.assertEqual(len(read_sample(path, self.cfg, supervised=False).labels), 0)

        small_cfg = replace(self.cfg, train=replace(self.cfg.train, batch=2))
        batch = next(batch_stream(small_cfg, stage=5, seed=[1729, 1, 1], steps=1, device="cpu"))
        model = Initializer(small_cfg)
        out = model(batch[0])
        self.assertEqual(tuple(out["theta"].shape), (2, 6, 4))
        loss, _ = objective(model, out, batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_varpro_family_sharing(self):
        from jres.bile_acids import SPECIES_ORDER, family_groups

        t, f = self.cfg.grid.axes()
        groups = family_groups(SPECIES_ORDER)
        theta = np.array(
            [
                [45.0, 6.2, 2.4, 2.5],
                [32.0, 6.2, 2.4, 3.0],
                [24.4, 6.2, 2.4, 2.2],
                [-5.0, 7.4, 3.6, 3.4],
                [-26.0, 7.4, 3.6, 2.8],
                [-47.5, 7.4, 3.6, 3.1],
            ]
        )
        coeff = np.array([0.8 + 0.3j, 0.5 - 0.2j, 0.7 + 0.1j, 1.4 - 0.5j, 1.1 + 0.4j, 1.3 - 0.2j])
        signal = (coeff[:, None, None] * basis(theta, t, f, self.cfg.grid.sign)).sum(0)
        start = theta + np.array([0.3, -0.25, 0.3, 0.4])

        fitted = refine(signal, start, self.cfg, max_nfev=60, share_j=groups, share_gamma=groups)
        self.assertTrue(fitted.success)
        np.testing.assert_allclose(fitted.theta, theta, atol=2e-4)
        np.testing.assert_allclose(fitted.coefficients, coeff, atol=1e-4)
        self.assertEqual(len(set(fitted.theta[:3, 1].tolist())), 1)
        self.assertEqual(len(set(fitted.theta[3:, 1].tolist())), 1)
        self.assertEqual(len(set(fitted.theta[:3, 2].tolist())), 1)
        self.assertEqual(len(set(fitted.theta[3:, 2].tolist())), 1)

        with self.assertRaises(ValueError):
            refine(signal, start, self.cfg, share_j=[0, 1])

        # Verify negative J-evolution sign with analytical VARPRO and varying singlet.
        cfg_neg = replace(self.cfg, grid=replace(self.cfg.grid, sign=-1))
        sub_theta = theta[:2]
        sub_coeff = coeff[:2]
        y_neg = (sub_coeff[:, None, None] * basis(sub_theta, t, f, -1)).sum(0)
        y_neg += (1.2 - 0.5j) * basis([10.0, 0.0, 1.8, 3.5], t, f, -1, singlet=True)
        fit_neg = refine(
            y_neg,
            sub_theta + np.array([0.2, -0.15, 0.2, 0.3]),
            cfg_neg,
            singlets=np.array([[10.3, 1.5, 2.8]]),
            max_nfev=60,
            vary_singlet=True,
            share_j=[0, 0],
        )
        self.assertTrue(fit_neg.success)
        np.testing.assert_allclose(fit_neg.theta, sub_theta, atol=2e-4)
        np.testing.assert_allclose(fit_neg.nuisance_shapes, [[10.0, 1.8, 3.5]], atol=2e-4)

    def test_identifiability_cell_smoke(self):
        from jres.bile_acids import load_priors
        from jres.identifiability import run_cell

        priors = load_priors()
        summary = run_cell(
            self.cfg,
            priors,
            species=("TDCA", "TCDCA"),
            linewidth_regime="narrow",
            snr=20.0,
            trials=1,
            seed=11,
            max_nfev=15,
            sharing_modes=("free", "share_j"),
            include_physical=True,
        )
        self.assertEqual(set(summary.keys()), {"free", "share_j", "physical_free"})
        self.assertGreaterEqual(summary["free"]["success_rate"], 0.0)

    def test_min_stage_curriculum_and_validation(self):
        from jres.train import stage_for_epoch

        # min_stage=1 matches the original 5-stage schedule.
        self.assertEqual([stage_for_epoch(e, 50, 1) for e in (1, 10, 11, 31, 50)], [1, 1, 2, 4, 5])
        # min_stage=4 splits epochs across multi-triplet stages 4 and 5 only.
        self.assertEqual([stage_for_epoch(e, 50, 4) for e in (1, 25, 26, 50)], [4, 4, 5, 5])
        # min_stage=5 stays in stage 5 across resumed epochs (e.g. 51..90).
        self.assertEqual([stage_for_epoch(e, 90, 5) for e in (1, 51, 70, 90)], [5, 5, 5, 5])

        for bad in (0, 6):
            with self.assertRaises(ValueError):
                replace(self.cfg, train=replace(self.cfg.train, min_stage=bad)).check()

    def test_bruker_hybrid_reader_and_baseline(self):
        from jres.bruker import (
            extract_native_roi,
            load_bruker_hybrid,
            resample_roi_to_config,
            subtract_edge_baseline,
        )

        # Synthetic minimal Bruker 2D JRES directory (no external files required).
        td1, td2_c = 16, 512
        sw_hz, sf_mhz = 10000.0, 600.0
        dt_s = 0.012
        t2 = np.arange(td2_c) / sw_hz
        t1 = np.arange(td1) * dt_s
        # Singlet at offset -2000 Hz from carrier (O1 = 2800 Hz -> 4.667 + (-2000/600))
        fid = np.exp(-3.0 * t1[:, None]) * np.exp((-10.0 - 2j * np.pi * 500.0) * t2[None, :])
        raw = np.empty((td1, 2 * td2_c), dtype="<i4")
        raw[:, 0::2] = np.round(fid.real * 1e6).astype("<i4")
        raw[:, 1::2] = np.round(fid.imag * 1e6).astype("<i4")

        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp"
            (exp / "pdata" / "1").mkdir(parents=True)
            raw.tofile(exp / "ser")
            (exp / "acqus").write_text(
                f"##$TD= {2 * td2_c}\n##$BYTORDA= 0\n##$DTYPA= 0\n##$GRPDLY= 0\n"
                f"##$SW_h= {sw_hz}\n##$BF1= {sf_mhz}\n##$O1= 2820.0\n##$PULPROG= <jresgpprqf>\n"
                f"##$INF= (0..7)\n0 {dt_s * 1e6}\n##$D= (0..16)\n"
                + " ".join(["0"] * 17)
                + "\n##$P= (0..16)\n"
                + " ".join(["0"] * 17)
                + "\n",
                encoding="latin-1",
            )
            (exp / "acqu2s").write_text(f"##$TD= {td1}\n##$SW_h= {1.0 / dt_s}\n", encoding="latin-1")
            (exp / "pdata" / "1" / "procs").write_text(
                f"##$SF= {sf_mhz}\n##$OFFSET= 13.0\n", encoding="latin-1"
            )

            hybrid = load_bruker_hybrid(exp, si_f2=4096)
            self.assertEqual(hybrid.signal.shape, (td1, 4096))
            self.assertTrue(np.all(np.diff(hybrid.ppm) > 0))
            roi, cfg_n, orig = extract_native_roi(hybrid, self.cfg, center_ppm=7.935, points=256)
            self.assertEqual(roi.shape, (td1, 256))
            clean, bg = subtract_edge_baseline(roi, cfg_n.grid.axes()[1], edge_hz=(-250.0, 250.0))
            self.assertEqual(clean.shape, roi.shape)
            self.assertTrue(np.isfinite(clean).all() and np.isfinite(bg).all())

            resampled, _ = resample_roi_to_config(hybrid, self.cfg, center_ppm=7.935)
            self.assertEqual(resampled.shape, (self.cfg.grid.echoes, self.cfg.grid.points))
            self.assertTrue(np.isfinite(resampled).all())

    def test_ivdr600_config_and_sinc_ripple(self):
        from jres.data import batch_stream

        ivdr_cfg = Config.load(self.repo / "config_ivdr600.toml")
        self.assertEqual((ivdr_cfg.grid.echoes, ivdr_cfg.grid.points), (40, 800))
        self.assertEqual(ivdr_cfg.model.rate_max, 25.0)
        self.assertGreater(ivdr_cfg.simulation.sinc_ripple_prob, 0.0)
        self.assertGreater(ivdr_cfg.simulation.residual_baseline_prob, 0.0)

        # Ensure sinc ripple / baseline alters stage >= 3 signals cleanly and stays finite.
        cfg_rip = replace(
            ivdr_cfg,
            simulation=replace(
                ivdr_cfg.simulation,
                generic_fraction=0.0,
                sinc_ripple_prob=1.0,
                residual_baseline_prob=1.0,
            ),
        )
        cfg_clean = replace(
            cfg_rip,
            simulation=replace(cfg_rip.simulation, sinc_ripple_prob=0.0, residual_baseline_prob=0.0),
        )
        s_rip = simulate(cfg_rip, np.random.default_rng(101), stage=5, count=4, with_singlet=False)
        s_clean = simulate(cfg_clean, np.random.default_rng(101), stage=5, count=4, with_singlet=False)
        self.assertTrue(np.isfinite(s_rip.signal).all())
        self.assertGreater(np.linalg.norm(s_rip.signal - s_clean.signal), 0.0)

        # Verify model forward/backward on native 40x800 grid.
        small_cfg = replace(ivdr_cfg, train=replace(ivdr_cfg.train, batch=2))
        batch = next(batch_stream(small_cfg, stage=5, seed=[1729, 1, 1], steps=1, device="cpu"))
        model = Initializer(small_cfg)
        loss, _ = objective(model, model(batch[0]), batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
