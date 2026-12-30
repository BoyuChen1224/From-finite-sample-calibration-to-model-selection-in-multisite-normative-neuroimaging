"""Small deterministic checks. These do not require or reconstruct participant data."""
import unittest
from itertools import product
from math import pi, sqrt
import numpy as np
from scipy.special import digamma, polygamma
from scipy.stats import t
from examples.synthetic import generate
from src import calibration as gates, scores, selection, refit, inference
from src.design import CFG, S, M, layouts, exact, sample_indices
from src.history import comparisons, METHODS
from src.mechanism import adaptation_simulation
from src.normative import (choose_alpha, partial_pooling_posterior, reml_normal,
                           fit_source, site_hierarchy)
from src.pipeline import fit, decisions, lock, site_inputs
from src.simulation import simulate


class Calibration(unittest.TestCase):
    def test_domains_and_boundaries(self):
        cfg = gates.settings()
        self.assertEqual(len(gates.fixed_gate_specs(cfg)), 27)
        for n in cfg["grids"]["test_sample_sizes"]:
            a, b = gates.coverage_integer_domain(n, .90, .98)
            self.assertEqual(list(range(a, b+1)), [i for i in range(n+1) if .9 <= i/n <= .98])
        self.assertEqual(gates.coverage_integer_domain(10, .90, .98), (9, 9))
        gate = gates.fixed_original_gate(cfg)
        p = gates.gate_pass_arrays([.1, -.1, .1, .100001], [.8, 1.2, 1., 1.], [9, 9, 10, 9], 10, gate)
        np.testing.assert_array_equal(p[-1], [True, True, False, False])
        with self.assertRaises(ValueError):
            gates.coverage_integer_domain(2, .9, .98)

    def test_threshold_link(self):
        bonf, joint = gates.reference(10)
        self.assertAlmostEqual(bonf["component_tail_alpha"], .05 / 3)
        self.assertGreaterEqual(bonf["coverage_acceptance_probability"], 1-.05/3)
        names = ("mean_abs_max", "sd_min", "sd_max", "coverage_k_min", "coverage_k_max")
        np.testing.assert_allclose([joint[k] for k in names], CFG["gate"], atol=1e-14, rtol=0)
        q = np.random.default_rng(1).normal(size=(2, 10, 16))
        arrays = gates.gate_pass_arrays(q.mean(1), q.std(1, ddof=1), (abs(q)<=1.96).sum(1), 10, joint)
        np.testing.assert_array_equal(selection.gate(q), np.stack([a.sum(1) for a in arrays], axis=1))

    def test_independent_validation(self):
        run = simulate(mode="calibrate")["adaptive_joint_mc"]
        self.assertNotEqual(run["calibration_stream"]["entropy"], run["validation_stream"]["entropy"])
        eligible = [r for r in run["candidate_search_table"] if r["joint_false_failure_ci_high"] <= .05]
        selected = min(eligible, key=lambda r: (abs(r["joint_false_failure"]-.05), -r["tail_alpha"]))
        self.assertEqual(run["component_tail_alpha"], selected["tail_alpha"])

    def test_dependence(self):
        cfg = gates.settings()
        r = np.random.default_rng(9)
        x = r.normal(size=(24, 360))
        y = x.copy()
        y[:, 119] = 0
        a = gates.empirical_template(x, y)
        np.testing.assert_array_equal(a, gates.empirical_template(x, y))
        self.assertGreater(np.std(a[24:, 119]), 0)
        for c in gates.dependence_correlations(cfg) + gates.inherited_correlations(cfg):
            v = gates.latent_chunk(r, 3, 10, 360, c, a)
            self.assertEqual(v.shape, (3, 10, 360))
            if c["kind"] == "empirical_resampling":
                self.assertTrue(any(np.array_equal(row, v[0, 0]) for row in a))
        self.assertAlmostEqual(gates.fraction_summary([0, .5, 1])["fraction_q50"], .5)

    def test_streams(self):
        self.assertEqual(len(simulate(mode="baseline")), 10)
        fixed = simulate()
        self.assertEqual(len(fixed), 290)
        self.assertEqual(len({r["sample_batch_key"] for r in fixed}), 1)
        dep = simulate(mode="dependence", correlation=4)
        self.assertEqual(len(dep), 30)
        for row in dep:
            self.assertAlmostEqual(row["whole_brain_mcse"], row["fraction_sd"]/sqrt(8))


class Methods(unittest.TestCase):
    def test_scores(self):
        self.assertAlmostEqual(float(scores.gaussian_crps(3, 3, 2)), 2*(sqrt(2)-1)/sqrt(pi))
        self.assertAlmostEqual(float(scores.gaussian_nlpd(5, 3, 2)), .5*np.log(2*pi)+np.log(2)+.5)
        for fn in (scores.gaussian_nlpd, scores.gaussian_crps):
            with self.assertRaises(ValueError):
                fn(1, 0, 0)

    def test_affine(self):
        x = np.arange(5., dtype=float).reshape(1, 5, 1)
        pri = np.array([[0.], [.5], [0.], [.2]])
        u, s, loc, sd, w, g = selection.affine(x, pri)
        self.assertAlmostEqual(s.item(), sqrt(2.5))
        self.assertAlmostEqual(loc.item(), 1.)
        bias = (digamma(2)-np.log(2))/2
        weight = .2/(.2+polygamma(1, 2)/4)
        self.assertAlmostEqual(np.log(sd.item()), weight*(np.log(sqrt(2.5))-bias))
        from src.design import PKEY
        post = partial_pooling_posterior(x[0], dict(zip(PKEY, pri)))
        np.testing.assert_allclose(np.exp(post.log_scale), sd[0])
        with self.assertRaises(ValueError):
            selection.affine(np.ones_like(x), pri)

    def test_reml_and_ridge_ties(self):
        mu, tau, se = reml_normal([2, 2, 2], [1, 1, 1])
        self.assertEqual(tau, 0.)
        self.assertAlmostEqual(mu, 2.)
        self.assertAlmostEqual(se, 1/sqrt(3))
        groups = np.repeat(np.arange(5), 6)
        x = np.column_stack((np.arange(30), np.ones(30), np.arange(30)**2))
        a, _, n = choose_alpha(x, np.zeros(30), groups, [.1, 1., 10., 100.], 4, 5)
        self.assertEqual((a, n), (100., 5))
        with self.assertRaises(ValueError):
            site_hierarchy(np.ones(30), groups)

    def test_exact_ties_and_roles(self):
        x = np.array([-1., -1., 0., 1., 1.] + [0.]*10)[:, None]
        z = selection.select(x, np.zeros((4, 1)), np.arange(15)[None, :])
        np.testing.assert_array_equal(z["choice"], [[0, 0]])
        roles = exact()
        self.assertEqual(len(np.unique(roles[:, :5], axis=0)), 3003)
        with self.assertRaises(ValueError):
            selection.select(x, np.zeros((4, 1)), np.zeros((1, 15), dtype=int))
        test, pool = sample_indices(S[0], 0, 24, 10)
        self.assertFalse(np.intersect1d(test, pool).size)

    def test_sites(self):
        values = np.arange(1., 9.)
        out = inference.primary(values)
        self.assertEqual(out["flip_p"], 2/256)
        self.assertAlmostEqual(out["hi95"], values.mean()+t.ppf(.975, 7)*values.std(ddof=1)/sqrt(8))
        with self.assertRaises(ValueError):
            inference.primary(np.tile(values, 400))
        np.testing.assert_allclose(scores.holm_adjust([.03, .001, .04]), [.06, .003, .06])
        sites = [dict(site=s, modality=m, budget=b, method=k, crps=i, nlpd=i/2)
                 for s, m, b, (i, k) in product(S, M, [5, 10], enumerate(METHODS))]
        rows = comparisons(sites)
        self.assertEqual(sum(r["holm_p_primary_family_8"] != "" for r in rows), 8)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fitted = fit(generate(regions=3))

    def test_isolation(self):
        ids, inputs = site_inputs(self.fitted, S[0])
        _, pool, h, roles = next(layouts(ids, S[0]))
        self.assertFalse(np.intersect1d(pool, h).size)
        original = lock(inputs, pool, h, roles)
        changed = [(x.copy(), pri) for x, pri in inputs]
        for x, _ in changed:
            x[h] += 1000
        again = lock(changed, pool, h, roles)
        for (a, f), (b, g) in zip(original, again):
            for key in ("choice", "par", "judge", "counts"):
                np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(f["m1"], g["m1"])
        with self.assertRaises(ValueError):
            lock(inputs, pool, pool[:1], roles)

    def test_refit_and_contributions(self):
        tab = decisions(self.fitted, exhaustive=True)
        self.assertEqual(tab["primary"][0]["n_sites"], 8)
        tr = [r for r in tab["transition_means"] if r["modality"] == "equal"]
        self.assertAlmostEqual(sum(r["contribution"] for r in tr), tab["primary"][0]["delta"])
        self.assertEqual(len(tab["tie_means"]), 18)
        for r in tab["refit_decomposition"]:
            self.assertAlmostEqual(r["old_minus_direct"], r["old_minus_refit"]+r["refit_minus_direct"])
        for r in tab["refit_contributions"]:
            if r["original_choice"] == "M2_5":
                self.assertEqual(r["contribution"], 0.)
        for r in tab["refit_structural_zeros"]:
            self.assertGreaterEqual(r["refit_rule_pair_zeros"], r["same_choice"])

    def test_mechanism(self):
        self.assertEqual(len(adaptation_simulation(M[0], self.fitted[M[0]])), 48)

    def test_source_leakage(self):
        data = generate(regions=2)
        with self.assertRaises(ValueError):
            fit_source(data, data, M[0])
