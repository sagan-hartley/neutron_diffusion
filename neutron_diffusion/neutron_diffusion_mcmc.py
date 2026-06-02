"""
neutron_diffusion_mcmc.py

A one-group, 1-D Monte Carlo neutron transport code for a bare slab.
Estimates k_eff using analog k-code power iteration.

Quick usage:
    python neutron_diffusion_mcmc.py
    python neutron_diffusion_mcmc.py --thickness 15 --n-neutrons 2000 --seed 42

The slab runs from -L to +L (vacuum boundaries on both sides).
Cross-sections are macroscopic, in cm^-1. Geometry is purely 1-D,
so directions are just a cosine mu in [-1, 1].
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import statistics
from dataclasses import dataclass
from typing import List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Material and result containers
# --------------------------------------------------------------------------

@dataclass
class Material:
    """Everything the simulation needs to know about the medium."""
    sigma_t: float    # total XS [cm^-1]
    sigma_s: float    # scatter XS
    sigma_f: float    # fission XS
    nu: float         # neutrons released per fission event
    thickness: float  # slab half-thickness L [cm]

    def __post_init__(self):
        if self.sigma_s + self.sigma_f > self.sigma_t + 1e-12:
            raise ValueError(
                f"sigma_s + sigma_f ({self.sigma_s + self.sigma_f:.4f}) "
                f"can't exceed sigma_t ({self.sigma_t:.4f})"
            )
        if any(v < 0 for v in (self.sigma_t, self.sigma_s, self.sigma_f, self.nu, self.thickness)):
            raise ValueError("All material values must be non-negative.")

    @property
    def sigma_a(self):
        # absorption = everything that isn't scatter or fission
        return max(0.0, self.sigma_t - self.sigma_s - self.sigma_f)

    @property
    def mean_free_path(self):
        return 1.0 / self.sigma_t if self.sigma_t > 0 else math.inf


@dataclass
class GenerationResult:
    k_gen: float
    fission_sites: List[float]
    n_leaked: int = 0
    n_absorbed: int = 0
    n_fissions: int = 0


@dataclass
class SimResult:
    k_eff: float
    k_std: float                              # std error over active gens
    k_history: List[float]
    flux_profile: List[Tuple[float, float]]  # (x_midpoint, normalised flux)
    material: Material
    n_active: int
    n_inactive: int
    n_per_gen: int


# --------------------------------------------------------------------------
# The simulator
# --------------------------------------------------------------------------

class NeutronMCMC:
    """
    Walks neutrons through the slab one at a time.

    Each neutron starts at a fission site from the previous generation,
    bounces around until it either leaks out or has a terminal collision,
    and deposits new fission sites for the next generation if it fissions.
    After enough burn-in generations the fission source converges to the
    fundamental mode, and we start averaging k and tallying flux.
    """

    def __init__(
        self,
        mat: Material,
        n_neutrons: int = 1000,
        n_inactive: int = 20,
        n_active: int = 50,
        flux_bins: int = 50,
        seed: Optional[int] = None,
    ):
        self.mat = mat
        self.n_neutrons = n_neutrons
        self.n_inactive = n_inactive
        self.n_active = n_active
        self.flux_bins = flux_bins
        self._rng = random.Random(seed)

        L = mat.thickness
        self._bin_edges = [-L + i * (2 * L / flux_bins) for i in range(flux_bins + 1)]

    # --- sampling primitives ---

    def _free_path(self) -> float:
        # inverse-transform sampling of Exp(sigma_t)
        u = self._rng.random()
        return -math.log(max(u, 1e-15)) / self.mat.sigma_t

    def _direction(self) -> float:
        # isotropic in 1-D means uniform on [-1, 1]
        return 2.0 * self._rng.random() - 1.0

    def _uniform_position(self) -> float:
        return self._rng.uniform(-self.mat.thickness, self.mat.thickness)

    def _pick_reaction(self) -> str:
        # dart-board sampling: scale a uniform by sigma_t, see which XS it lands in
        xi = self._rng.random() * self.mat.sigma_t
        if xi < self.mat.sigma_s:
            return "scatter"
        if xi < self.mat.sigma_s + self.mat.sigma_f:
            return "fission"
        return "absorb"

    # --- flux tally ---

    def _tally_track(self, x_start: float, x_end: float, path: float, tally: List[float]):
        """Add path length to whichever bins the track crosses."""
        if path == 0:
            return
        x_lo, x_hi = sorted((x_start, x_end))
        span = max(abs(x_end - x_start), 1e-15)

        for i in range(self.flux_bins):
            lo = max(x_lo, self._bin_edges[i])
            hi = min(x_hi, self._bin_edges[i + 1])
            if hi > lo:
                tally[i] += (hi - lo) / span * path

    # --- single neutron history ---

    def _walk(self, x0: float, mu0: float, tally: List[float]) -> Tuple[str, List[float]]:
        """
        Follow one neutron until it's done.
        Returns the outcome and any fission sites it produced.
        """
        x, mu = x0, mu0
        L = self.mat.thickness
        fission_sites = []

        while True:
            path = self._free_path()
            x_new = x + mu * path

            self._tally_track(x, x_new, path, tally)

            if x_new < -L or x_new > L:
                return "leak", fission_sites

            x = x_new
            reaction = self._pick_reaction()

            if reaction == "scatter":
                mu = self._direction()

            elif reaction == "fission":
                # nu is non-integer so we probabilistically round up or down
                n_born = int(self.mat.nu)
                if self._rng.random() < (self.mat.nu - n_born):
                    n_born += 1
                fission_sites.extend([x] * n_born)
                return "fission", fission_sites

            else:
                return "absorb", fission_sites

    # --- one full generation ---

    def _run_generation(self, source: List[float], tally: List[float]) -> GenerationResult:
        if not source:
            log.warning("Source bank is empty - falling back to uniform")
            return GenerationResult(k_gen=0.0, fission_sites=[])

        n_leaked = n_absorbed = n_fissions = 0
        new_sites = []

        for _ in range(self.n_neutrons):
            x0 = self._rng.choice(source)
            mu0 = self._direction()
            outcome, sites = self._walk(x0, mu0, tally)

            if outcome == "leak":
                n_leaked += 1
            elif outcome == "absorb":
                n_absorbed += 1
            else:
                n_fissions += 1
                new_sites.extend(sites)

        k_gen = len(new_sites) / self.n_neutrons

        return GenerationResult(
            k_gen=k_gen,
            fission_sites=new_sites,
            n_leaked=n_leaked,
            n_absorbed=n_absorbed,
            n_fissions=n_fissions,
        )

    def _resample(self, bank: List[float]) -> List[float]:
        """Bootstrap the bank back to n_neutrons entries."""
        if not bank:
            return [self._uniform_position() for _ in range(self.n_neutrons)]
        return [self._rng.choice(bank) for _ in range(self.n_neutrons)]

    # --- main entry point ---

    def run(self) -> SimResult:
        # start with a flat uniform source - it'll converge during burn-in
        source = [self._uniform_position() for _ in range(self.n_neutrons)]

        # burn-in: let the source distribution settle, throw away k estimates
        log.info("Burn-in: %d inactive generations", self.n_inactive)
        dummy = [0.0] * self.flux_bins
        for i in range(self.n_inactive):
            result = self._run_generation(source, dummy)
            source = self._resample(result.fission_sites)
            log.debug("  inactive %d  k=%.4f", i + 1, result.k_gen)

        # active: now accumulate k and flux
        log.info("Active: %d generations", self.n_active)
        k_history = []
        flux_tally = [0.0] * self.flux_bins

        for i in range(self.n_active):
            result = self._run_generation(source, flux_tally)
            k_history.append(result.k_gen)
            source = self._resample(result.fission_sites)
            log.info(
                "  gen %d/%d  k=%.4f  leaked=%d  absorbed=%d  fissions=%d",
                i + 1, self.n_active,
                result.k_gen, result.n_leaked, result.n_absorbed, result.n_fissions,
            )

        k_eff = statistics.mean(k_history)
        k_std = statistics.stdev(k_history) / math.sqrt(self.n_active) if self.n_active > 1 else 0.0

        # normalise flux to a PDF (integral = 1)
        L = self.mat.thickness
        bin_width = 2 * L / self.flux_bins
        total = sum(flux_tally)
        flux_profile = []
        for i in range(self.flux_bins):
            x_mid = self._bin_edges[i] + 0.5 * bin_width
            phi = flux_tally[i] / (total * bin_width) if total > 0 else 0.0
            flux_profile.append((x_mid, phi))

        log.info("k_eff = %.5f +/- %.5f", k_eff, k_std)

        return SimResult(
            k_eff=k_eff,
            k_std=k_std,
            k_history=k_history,
            flux_profile=flux_profile,
            material=self.mat,
            n_active=self.n_active,
            n_inactive=self.n_inactive,
            n_per_gen=self.n_neutrons,
        )


# --------------------------------------------------------------------------
# One-group diffusion theory (for comparison)
# --------------------------------------------------------------------------

def diffusion_k_eff(mat: Material) -> float:
    """
    Textbook one-group estimate for a bare slab.
    Good for sanity-checking but diverges from analog MC for highly
    supercritical materials (k_inf >> 1) due to transport vs. diffusion
    approximation differences.

    k_inf = nu * sigma_f / sigma_a
    D     = 1 / (3 * sigma_t)        (diffusion coefficient)
    B^2   = (pi / 2*(L+d))^2         (geometric buckling)
    d     = 0.7104 / sigma_t         (extrapolation distance)
    k_eff = k_inf / (1 + M^2 * B^2)  where M^2 = D / sigma_a
    """
    if mat.sigma_a <= 0:
        return float("inf")

    k_inf = mat.nu * mat.sigma_f / mat.sigma_a
    D = 1.0 / (3.0 * mat.sigma_t)
    d = 0.7104 / mat.sigma_t
    B2 = (math.pi / (2.0 * (mat.thickness + d))) ** 2
    M2 = D / mat.sigma_a

    return k_inf / (1.0 + M2 * B2)


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def print_results(result: SimResult):
    mat = result.material
    theory = diffusion_k_eff(mat)

    line = "=" * 58
    print(f"\n{line}")
    print("  Neutron Diffusion MCMC - Results")
    print(line)
    print(f"  Slab half-thickness : {mat.thickness:.3f} cm")
    print(f"  sigma_t / s / f / a : {mat.sigma_t:.3f} / {mat.sigma_s:.3f} / {mat.sigma_f:.3f} / {mat.sigma_a:.3f} cm^-1")
    print(f"  nu                  : {mat.nu:.3f}")
    print(f"  Mean free path      : {mat.mean_free_path:.3f} cm")
    print(line)
    print(f"  Inactive gens       : {result.n_inactive}")
    print(f"  Active gens         : {result.n_active}")
    print(f"  Neutrons / gen      : {result.n_per_gen}")
    print(line)
    print(f"  k_eff (MC)          : {result.k_eff:.5f} +/- {result.k_std:.5f}")
    print(f"  k_eff (diffusion)   : {theory:.5f}")
    print(f"  Difference          : {result.k_eff - theory:+.5f}")
    print(line)

    # show ~10 flux bins spread across the slab
    n = len(result.flux_profile)
    step = max(1, n // 10)
    print("  Flux profile (normalised):")
    print(f"    {'x [cm]':>10}  {'phi(x)':>12}")
    for i in range(0, n, step):
        x, phi = result.flux_profile[i]
        print(f"    {x:>10.3f}  {phi:>12.6f}")
    print(line + "\n")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="1-D bare slab neutron MCMC (one-group analog transport)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--thickness",   type=float, default=10.0)
    p.add_argument("--sigma-t",     type=float, default=0.32, help="Total XS [cm^-1]")
    p.add_argument("--sigma-s",     type=float, default=0.25, help="Scatter XS [cm^-1]")
    p.add_argument("--sigma-f",     type=float, default=0.05, help="Fission XS [cm^-1]")
    p.add_argument("--nu",          type=float, default=2.43, help="Neutrons per fission")
    p.add_argument("--n-neutrons",  type=int,   default=5000, help="Neutrons per generation")
    p.add_argument("--n-inactive",  type=int,   default=20,   help="Burn-in generations")
    p.add_argument("--n-active",    type=int,   default=50,   help="Active generations to average")
    p.add_argument("--flux-bins",   type=int,   default=50)
    p.add_argument("--seed",        type=int,   default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main():
    args = build_parser().parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    mat = Material(
        sigma_t=args.sigma_t,
        sigma_s=args.sigma_s,
        sigma_f=args.sigma_f,
        nu=args.nu,
        thickness=args.thickness,
    )

    sim = NeutronMCMC(
        mat=mat,
        n_neutrons=args.n_neutrons,
        n_inactive=args.n_inactive,
        n_active=args.n_active,
        flux_bins=args.flux_bins,
        seed=args.seed,
    )

    result = sim.run()
    print_results(result)


if __name__ == "__main__":
    main()
