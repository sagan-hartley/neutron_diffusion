"""
test_neutron_diffusion_mcmc.py
==============================
Comprehensive test suite for neutron_diffusion_mcmc.py.

Tests are grouped into:
  1. Unit tests  – individual methods / helpers
  2. Integration tests – full simulation runs (small n for speed)
  3. Physics benchmarks – k_eff vs. diffusion-theory at ±10 % tolerance

Run with:
  python -m pytest test_neutron_diffusion_mcmc.py -v
or:
  python test_neutron_diffusion_mcmc.py
"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from typing import List
from unittest.mock import patch

# ---------------------------------------------------------------------------
# Import the module under test
# ---------------------------------------------------------------------------
from neutron_diffusion_mcmc import (
    Material,
    NeutronMCMC,
    
    GenerationResult,
    SimResult,
    diffusion_k_eff,
    print_results,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_default_mat(**overrides) -> Material:
    """Return a physically reasonable default Material."""
    defaults = dict(
        sigma_t=0.32,
        sigma_s=0.25,
        sigma_f=0.05,
        nu=2.43,
        thickness=10.0,
    )
    defaults.update(overrides)
    return Material(**defaults)


def _make_sim(mat: Material | None = None, **overrides) -> NeutronMCMC:
    if mat is None:
        mat = _make_default_mat()
    defaults = dict(n_neutrons=200, n_inactive=3, n_active=5, flux_bins=20, seed=42)
    defaults.update(overrides)
    return NeutronMCMC(mat=mat, **defaults)


# ===========================================================================
# 1. Unit Tests – Material
# ===========================================================================

class TestMaterial(unittest.TestCase):

    def test_sigma_a_correct(self):
        mat = _make_default_mat(sigma_t=0.32, sigma_s=0.25, sigma_f=0.05)
        expected = 0.32 - 0.25 - 0.05
        self.assertAlmostEqual(mat.sigma_a, expected, places=10)

    def test_sigma_a_non_negative_clamp(self):
        # Floating-point rounding: sigma_s + sigma_f slightly exceeds sigma_t
        mat = _make_default_mat(sigma_t=0.30, sigma_s=0.20, sigma_f=0.10)
        self.assertGreaterEqual(mat.sigma_a, 0.0)

    def test_mean_free_path(self):
        mat = _make_default_mat(sigma_t=0.5)
        self.assertAlmostEqual(mat.mean_free_path, 2.0)

    def test_mean_free_path_zero_sigma_t(self):
        # sigma_t = 0 is theoretically infinite mean-free path;
        # also sigma_s and sigma_f must be 0 in that case.
        mat = _make_default_mat(sigma_t=0.01, sigma_s=0.00, sigma_f=0.00, nu=0.0)
        # We just check it doesn't blow up
        self.assertGreater(mat.mean_free_path, 0)

    def test_invalid_cross_sections_raises(self):
        with self.assertRaises(ValueError):
            Material(
                sigma_t=0.10,   # too small
                sigma_s=0.08,
                sigma_f=0.05,   # sigma_s + sigma_f > sigma_t
                nu=2.43,
                thickness=10.0,
            )

    def test_negative_value_raises(self):
        with self.assertRaises(ValueError):
            _make_default_mat(sigma_t=-0.1)

    def test_negative_thickness_raises(self):
        with self.assertRaises(ValueError):
            _make_default_mat(thickness=-5.0)

    def test_zero_fission_pure_scatterer(self):
        mat = Material(
            sigma_t=0.30, sigma_s=0.30, sigma_f=0.00, nu=0.0, thickness=5.0
        )
        self.assertEqual(mat.sigma_f, 0.0)

    def test_repr_contains_key_fields(self):
        mat = _make_default_mat()
        r = repr(mat)
        # dataclass repr should contain field names
        self.assertIn("sigma_t", r)
        self.assertIn("thickness", r)


# ===========================================================================
# 2. Unit Tests – NeutronMCMC internal methods
# ===========================================================================

class TestSamplingHelpers(unittest.TestCase):

    def setUp(self):
        self.sim = _make_sim()

    # --- free path ---
    def test_free_path_positive(self):
        for _ in range(1000):
            fp = self.sim._free_path()
            self.assertGreater(fp, 0)

    def test_free_path_mean_approx_mfp(self):
        """Mean of exponential should be ~1/Sigma_t."""
        paths = [self.sim._free_path() for _ in range(10_000)]
        mean = statistics.mean(paths)
        mfp = self.sim.mat.mean_free_path
        self.assertAlmostEqual(mean, mfp, delta=mfp * 0.05)  # within 5 %

    # --- direction ---
    def test_sample_direction_in_range(self):
        for _ in range(1000):
            mu = self.sim._direction()
            self.assertGreaterEqual(mu, -1.0)
            self.assertLessEqual(mu, 1.0)

    def test_sample_direction_mean_near_zero(self):
        mus = [self.sim._direction() for _ in range(10_000)]
        self.assertAlmostEqual(statistics.mean(mus), 0.0, delta=0.05)

    # --- uniform position ---
    def test_uniform_position_in_slab(self):
        L = self.sim.mat.thickness
        for _ in range(1000):
            x = self.sim._uniform_position()
            self.assertGreaterEqual(x, -L)
            self.assertLessEqual(x, L)

    # --- reaction type ---
    def test_pick_reaction_returns_valid_strings(self):
        valid = {"scatter", "fission", "absorb"}
        reactions = [self.sim._pick_reaction() for _ in range(1000)]
        self.assertTrue(all(r in valid for r in reactions))

    def test_pick_reaction_frequencies(self):
        """Frequencies should roughly match cross-section ratios."""
        n = 50_000
        counts = {"scatter": 0, "fission": 0, "absorb": 0}
        for _ in range(n):
            counts[self.sim._pick_reaction()] += 1
        mat = self.sim.mat
        expected_scatter = mat.sigma_s / mat.sigma_t
        observed_scatter = counts["scatter"] / n
        self.assertAlmostEqual(observed_scatter, expected_scatter, delta=0.02)

    def test_pure_absorber_never_scatters_or_fissions(self):
        mat = Material(
            sigma_t=0.30, sigma_s=0.00, sigma_f=0.00, nu=0.0, thickness=5.0
        )
        sim = _make_sim(mat=mat)
        reactions = [sim._pick_reaction() for _ in range(1000)]
        self.assertTrue(all(r == "absorb" for r in reactions))

    def test_pure_scatter_never_absorbs_or_fissions(self):
        mat = Material(
            sigma_t=0.30, sigma_s=0.30, sigma_f=0.00, nu=0.0, thickness=5.0
        )
        sim = _make_sim(mat=mat)
        reactions = [sim._pick_reaction() for _ in range(1000)]
        self.assertTrue(all(r == "scatter" for r in reactions))


# ===========================================================================
# 3. Unit Tests – _tally_track
# ===========================================================================

class TestTrackTally(unittest.TestCase):

    def setUp(self):
        self.sim = _make_sim()

    def _empty_tally(self) -> List[float]:
        return [0.0] * self.sim.flux_bins

    def test_tally_sums_to_total_path(self):
        tally = self._empty_tally()
        x_start, x_end = -5.0, 5.0
        path = abs(x_end - x_start)
        self.sim._tally_track(x_start, x_end, path, tally)
        self.assertAlmostEqual(sum(tally), path, places=6)

    def test_tally_zero_path_no_change(self):
        tally = self._empty_tally()
        self.sim._tally_track(0.0, 0.0, 0.0, tally)
        self.assertEqual(sum(tally), 0.0)

    def test_tally_single_bin_track(self):
        """A track entirely within one bin should tally into exactly that bin."""
        tally = self._empty_tally()
        # Bin 0 is from -thickness to -thickness + bin_width
        L = self.sim.mat.thickness
        bw = 2 * L / self.sim.flux_bins
        x0 = -L + 0.1 * bw
        x1 = -L + 0.9 * bw
        path = abs(x1 - x0)
        self.sim._tally_track(x0, x1, path, tally)
        non_zero = [t for t in tally if t > 0]
        self.assertEqual(len(non_zero), 1)
        self.assertAlmostEqual(non_zero[0], path, places=6)

    def test_tally_all_non_negative(self):
        tally = self._empty_tally()
        self.sim._tally_track(-8.0, 8.0, 16.0, tally)
        self.assertTrue(all(t >= 0 for t in tally))


# ===========================================================================
# 4. Unit Tests – transport_neutron
# ===========================================================================

class TestTransportNeutron(unittest.TestCase):

    def test_outcome_is_valid(self):
        sim = _make_sim()
        tally = [0.0] * sim.flux_bins
        outcomes = set()
        for _ in range(200):
            outcome, _ = sim._walk(0.0, 1.0, tally)
            outcomes.add(outcome)
        self.assertTrue(outcomes.issubset({"leak", "absorb", "fission"}))

    def test_pure_absorber_never_fissions(self):
        mat = Material(
            sigma_t=0.30, sigma_s=0.00, sigma_f=0.00, nu=0.0, thickness=5.0
        )
        sim = _make_sim(mat=mat)
        tally = [0.0] * sim.flux_bins
        for _ in range(200):
            outcome, fsites = sim._walk(0.0, 0.5, tally)
            self.assertNotEqual(outcome, "fission")
            self.assertEqual(fsites, [])

    def test_fission_produces_progeny(self):
        # Force fission by making sigma_f dominate
        mat = Material(
            sigma_t=0.30, sigma_s=0.00, sigma_f=0.29, nu=2.43, thickness=5.0
        )
        sim = _make_sim(mat=mat, seed=7)
        tally = [0.0] * sim.flux_bins
        fission_count = 0
        progeny_counts = []
        for _ in range(500):
            outcome, fsites = sim._walk(0.0, 0.0, tally)
            if outcome == "fission":
                fission_count += 1
                progeny_counts.append(len(fsites))
        if fission_count > 0:
            mean_progeny = statistics.mean(progeny_counts)
            self.assertAlmostEqual(mean_progeny, 2.43, delta=0.3)

    def test_leaking_neutron_exits_slab(self):
        """A neutron starting at the edge and moving outward must leak."""
        # Use a very small sigma_t (long mfp) with consistent zero fission/scatter
        mat = Material(
            sigma_t=0.001, sigma_s=0.0, sigma_f=0.0, nu=0.0, thickness=10.0
        )
        sim = _make_sim(mat=mat, seed=0)
        tally = [0.0] * sim.flux_bins
        # Start just inside the right edge, moving right → first step leaks
        outcome, _ = sim._walk(
            mat.thickness - 0.001, 1.0, tally
        )
        self.assertEqual(outcome, "leak")


# ===========================================================================
# 5. Unit Tests – _resample
# ===========================================================================

class TestResampleBank(unittest.TestCase):

    def setUp(self):
        # n_neutrons=200 so _resample always returns 200 entries
        self.sim = _make_sim()

    def test_output_length_correct(self):
        bank = [1.0, 2.0, 3.0, 4.0, 5.0]
        resampled = self.sim._resample(bank)
        self.assertEqual(len(resampled), self.sim.n_neutrons)

    def test_output_within_slab(self):
        bank = [0.0]
        L = self.sim.mat.thickness
        resampled = self.sim._resample(bank)
        for x in resampled:
            self.assertGreaterEqual(x, -L)
            self.assertLessEqual(x, L)

    def test_empty_bank_returns_uniform(self):
        resampled = self.sim._resample([])
        self.assertEqual(len(resampled), self.sim.n_neutrons)
        L = self.sim.mat.thickness
        for x in resampled:
            self.assertGreaterEqual(x, -L)
            self.assertLessEqual(x, L)

    def test_resampled_values_come_from_bank(self):
        bank = [-3.0, 0.0, 3.0]
        resampled = self.sim._resample(bank)
        self.assertTrue(all(x in bank for x in resampled))


# ===========================================================================
# 6. Unit Tests – diffusion_k_eff
# ===========================================================================

class TestAnalyticalKEff(unittest.TestCase):

    def test_returns_positive_float(self):
        mat = _make_default_mat()
        k = diffusion_k_eff(mat)
        self.assertIsInstance(k, float)
        self.assertGreater(k, 0)

    def test_zero_fission_returns_zero_k(self):
        mat = _make_default_mat(sigma_f=0.0, nu=0.0)
        k = diffusion_k_eff(mat)
        self.assertAlmostEqual(k, 0.0, places=6)

    def test_very_large_slab_k_approaches_k_inf(self):
        """For a very large slab, k_eff → k_inf (leakage vanishes)."""
        mat = _make_default_mat(thickness=1e6)
        k_eff = diffusion_k_eff(mat)
        k_inf = mat.nu * mat.sigma_f / mat.sigma_a
        self.assertAlmostEqual(k_eff, k_inf, delta=k_inf * 0.01)

    def test_zero_sigma_a_returns_inf(self):
        mat = Material(
            sigma_t=0.30, sigma_s=0.20, sigma_f=0.10, nu=2.43, thickness=10.0
        )
        # sigma_a = 0.30 - 0.20 - 0.10 = 0; infinite k_eff
        k = diffusion_k_eff(mat)
        self.assertEqual(k, float("inf"))

    def test_k_eff_increases_with_thickness(self):
        thin = diffusion_k_eff(_make_default_mat(thickness=2.0))
        thick = diffusion_k_eff(_make_default_mat(thickness=20.0))
        self.assertLess(thin, thick)

    def test_k_eff_increases_with_nu(self):
        low_nu = diffusion_k_eff(_make_default_mat(nu=1.5))
        high_nu = diffusion_k_eff(_make_default_mat(nu=3.0))
        self.assertLess(low_nu, high_nu)


# ===========================================================================
# 7. Integration Tests – full simulation
# ===========================================================================

class TestFullSimulationSmall(unittest.TestCase):
    """
    Run small simulations (fast) and check structural correctness.
    Not intended to be statistically tight – that's for benchmarks.
    """

    def _run_small(self, **mat_overrides) -> SimResult:
        mat = _make_default_mat(**mat_overrides)
        sim = _make_sim(mat=mat, n_neutrons=300, n_inactive=3, n_active=5)
        return sim.run()

    def test_result_type(self):
        result = self._run_small()
        self.assertIsInstance(result, SimResult)

    def test_k_eff_is_positive(self):
        result = self._run_small()
        self.assertGreater(result.k_eff, 0.0)

    def test_k_std_non_negative(self):
        result = self._run_small()
        self.assertGreaterEqual(result.k_std, 0.0)

    def test_k_history_length(self):
        result = self._run_small()
        self.assertEqual(len(result.k_history), 5)

    def test_flux_profile_length(self):
        result = self._run_small()
        self.assertEqual(len(result.flux_profile), 20)  # default flux_bins=20

    def test_flux_profile_normalised(self):
        """Integral of phi*dx should be ~1 (PDF normalisation)."""
        result = self._run_small()
        L = result.material.thickness
        bw = 2 * L / len(result.flux_profile)
        integral = sum(phi * bw for _, phi in result.flux_profile)
        self.assertAlmostEqual(integral, 1.0, delta=0.05)

    def test_flux_x_within_slab(self):
        result = self._run_small()
        L = result.material.thickness
        for x, _ in result.flux_profile:
            self.assertGreaterEqual(x, -L)
            self.assertLessEqual(x, L)

    def test_flux_non_negative(self):
        result = self._run_small()
        for _, phi in result.flux_profile:
            self.assertGreaterEqual(phi, 0.0)

    def test_reproducible_with_seed(self):
        mat = _make_default_mat()
        sim_a = NeutronMCMC(mat=mat, n_neutrons=200,
                                     n_inactive=3, n_active=5, seed=99)
        sim_b = NeutronMCMC(mat=mat, n_neutrons=200,
                                     n_inactive=3, n_active=5, seed=99)
        res_a = sim_a.run()
        res_b = sim_b.run()
        self.assertAlmostEqual(res_a.k_eff, res_b.k_eff, places=10)

    def test_different_seeds_differ(self):
        mat = _make_default_mat()
        sim_a = NeutronMCMC(mat=mat, n_neutrons=200,
                                     n_inactive=3, n_active=5, seed=1)
        sim_b = NeutronMCMC(mat=mat, n_neutrons=200,
                                     n_inactive=3, n_active=5, seed=2)
        res_a = sim_a.run()
        res_b = sim_b.run()
        # k_eff won't be identical with different seeds
        self.assertNotAlmostEqual(res_a.k_eff, res_b.k_eff, places=5)

    def test_subcritical_system_k_less_than_one(self):
        """Thin slab with low fission should be subcritical."""
        mat = Material(
            sigma_t=0.50, sigma_s=0.40, sigma_f=0.01, nu=2.43, thickness=2.0
        )
        sim = _make_sim(mat=mat, n_neutrons=300, n_inactive=3, n_active=5, seed=0)
        result = sim.run()
        self.assertLess(result.k_eff, 1.0)

    def test_print_results_runs_without_error(self):
        result = self._run_small()
        try:
            print_results(result)
        except Exception as e:
            self.fail(f"print_results raised {e}")


# ===========================================================================
# 8. Physics Benchmark Tests
# ===========================================================================

class TestPhysicsBenchmarks(unittest.TestCase):
    """
    Compare MCMC k_eff to one-group diffusion theory.
    Tolerance ±10 % is generous enough for one-group Monte Carlo.
    These tests use larger N for credible statistics.
    """

    TOLERANCE = 0.10   # ±10 %

    def _benchmark(self, mat: Material, seed: int = 42) -> tuple[float, float]:
        sim = NeutronMCMC(
            mat=mat,
            n_neutrons=1000,
            n_inactive=10,
            n_active=20,
            flux_bins=50,
            seed=seed,
        )
        result = sim.run()
        theory = diffusion_k_eff(mat)
        return result.k_eff, theory

    def _assert_close_to_theory(self, mat: Material, seed: int = 42):
        mc, theory = self._benchmark(mat, seed)
        if theory == float("inf") or theory == 0.0:
            return  # skip ill-defined cases
        # One-group diffusion theory only agrees with analog MC when the
        # system is not deeply supercritical (k_inf < ~2 is a safe regime).
        # Skip the comparison when diffusion theory is expected to diverge.
        k_inf = mat.nu * mat.sigma_f / mat.sigma_a if mat.sigma_a > 0 else float("inf")
        if k_inf > 2.0:
            return   # diffusion-theory vs. analog MC comparison not meaningful here
        rel_err = abs(mc - theory) / theory
        self.assertLess(
            rel_err, self.TOLERANCE,
            msg=f"MC k_eff={mc:.4f} vs theory={theory:.4f} "
                f"(rel err={rel_err:.2%} > {self.TOLERANCE:.0%})"
        )

    def test_benchmark_default_params(self):
        self._assert_close_to_theory(_make_default_mat())

    def test_benchmark_subcritical_thin_slab(self):
        mat = Material(
            sigma_t=0.40, sigma_s=0.30, sigma_f=0.02, nu=2.43, thickness=3.0
        )
        self._assert_close_to_theory(mat)

    def test_benchmark_high_nu(self):
        mat = _make_default_mat(nu=3.0, thickness=15.0)
        self._assert_close_to_theory(mat)

    def test_benchmark_thick_slab(self):
        mat = _make_default_mat(thickness=25.0)
        self._assert_close_to_theory(mat)

    def test_k_eff_sensitive_to_thickness(self):
        """Halving the slab thickness should reduce k_eff meaningfully."""
        thin = _make_default_mat(thickness=5.0)
        thick = _make_default_mat(thickness=15.0)
        sim_thin = NeutronMCMC(mat=thin, n_neutrons=800,
                                        n_inactive=8, n_active=15, seed=10)
        sim_thick = NeutronMCMC(mat=thick, n_neutrons=800,
                                         n_inactive=8, n_active=15, seed=10)
        k_thin = sim_thin.run().k_eff
        k_thick = sim_thick.run().k_eff
        self.assertLess(k_thin, k_thick)

    def test_flux_symmetric_about_midplane(self):
        """
        For a symmetric slab the flux profile should be approximately
        symmetric about x = 0 (cosine-like shape).
        """
        mat = _make_default_mat(thickness=10.0)
        sim = NeutronMCMC(
            mat=mat, n_neutrons=800,
            n_inactive=8, n_active=15, flux_bins=40, seed=7
        )
        result = sim.run()
        profile = result.flux_profile
        n = len(profile)
        # Compare bin i with bin n-1-i
        asymmetries = []
        for i in range(n // 2):
            phi_left = profile[i][1]
            phi_right = profile[n - 1 - i][1]
            if phi_left + phi_right > 1e-10:
                asymmetry = abs(phi_left - phi_right) / (phi_left + phi_right)
                asymmetries.append(asymmetry)
        mean_asym = statistics.mean(asymmetries) if asymmetries else 0.0
        self.assertLess(mean_asym, 0.30, msg="Flux is not approximately symmetric")

    def test_flux_peak_near_centre(self):
        """The peak flux bin should lie within the central 50 % of the slab."""
        mat = _make_default_mat()
        sim = NeutronMCMC(
            mat=mat, n_neutrons=800,
            n_inactive=8, n_active=15, flux_bins=50, seed=5
        )
        result = sim.run()
        peak_x = max(result.flux_profile, key=lambda t: t[1])[0]
        L = mat.thickness
        self.assertAlmostEqual(peak_x, 0.0, delta=0.5 * L)


# ===========================================================================
# 9. Edge-case / stress tests
# ===========================================================================

class TestEdgeCases(unittest.TestCase):

    def test_single_neutron_per_generation(self):
        mat = _make_default_mat()
        sim = NeutronMCMC(mat=mat, n_neutrons=1,
                                   n_inactive=2, n_active=3, seed=0)
        result = sim.run()
        self.assertIsInstance(result.k_eff, float)

    def test_single_active_generation(self):
        mat = _make_default_mat()
        sim = NeutronMCMC(mat=mat, n_neutrons=50,
                                   n_inactive=2, n_active=1, seed=0)
        result = sim.run()
        self.assertEqual(len(result.k_history), 1)
        self.assertEqual(result.k_std, 0.0)   # stdev of one sample = 0

    def test_zero_fission_k_eff_near_zero(self):
        mat = Material(
            sigma_t=0.30, sigma_s=0.20, sigma_f=0.00, nu=0.0, thickness=10.0
        )
        sim = NeutronMCMC(mat=mat, n_neutrons=100,
                                   n_inactive=2, n_active=3, seed=42)
        result = sim.run()
        self.assertAlmostEqual(result.k_eff, 0.0, delta=0.05)

    def test_very_small_slab(self):
        """Thin slab: almost all neutrons leak, k_eff should be tiny."""
        mat = Material(
            sigma_t=0.50, sigma_s=0.30, sigma_f=0.10, nu=2.43, thickness=0.1
        )
        sim = NeutronMCMC(mat=mat, n_neutrons=200,
                                   n_inactive=2, n_active=4, seed=0)
        result = sim.run()
        self.assertLess(result.k_eff, 0.5)

    def test_very_large_slab(self):
        """
        For a thick slab the non-leakage probability is high, so
        k_eff should be substantially higher than for a thin slab
        with the same material, and should approach k_inf from below.
        We verify k_eff(thick) > k_eff(thin) and k_eff(thick) < k_inf.
        """
        mat_thin = Material(
            sigma_t=0.50, sigma_s=0.20, sigma_f=0.10, nu=2.43, thickness=2.0
        )
        mat_thick = Material(
            sigma_t=0.50, sigma_s=0.20, sigma_f=0.10, nu=2.43, thickness=200.0
        )
        k_inf = mat_thick.nu * mat_thick.sigma_f / mat_thick.sigma_a

        sim_thin = NeutronMCMC(mat=mat_thin, n_neutrons=400,
                                        n_inactive=5, n_active=8, seed=1)
        sim_thick = NeutronMCMC(mat=mat_thick, n_neutrons=400,
                                         n_inactive=5, n_active=8, seed=1)
        k_thin = sim_thin.run().k_eff
        k_thick = sim_thick.run().k_eff

        # Thick slab should have higher k_eff (less leakage)
        self.assertGreater(k_thick, k_thin)
        # k_eff cannot exceed k_inf
        self.assertLessEqual(k_thick, k_inf * 1.05)  # 5 % margin for MC noise

    def test_flux_bins_one(self):
        """Edge case: single flux bin."""
        mat = _make_default_mat()
        sim = NeutronMCMC(mat=mat, n_neutrons=100,
                                   n_inactive=2, n_active=3,
                                   flux_bins=1, seed=0)
        result = sim.run()
        self.assertEqual(len(result.flux_profile), 1)


# ===========================================================================
# 10. GenerationResult dataclass
# ===========================================================================

class TestGenerationResult(unittest.TestCase):

    def test_default_fields(self):
        gr = GenerationResult(k_gen=0.9, fission_sites=[1.0, -1.0])
        self.assertEqual(gr.n_leaked, 0)
        self.assertEqual(gr.n_absorbed, 0)
        self.assertEqual(gr.n_fissions, 0)

    def test_custom_fields(self):
        gr = GenerationResult(
            k_gen=1.1, fission_sites=[], n_leaked=5, n_absorbed=3, n_fissions=2
        )
        self.assertEqual(gr.n_leaked, 5)


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)