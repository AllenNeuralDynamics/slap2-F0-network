"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/wp6/scripts/inject_fp.py: unchanged but for the local paths, now QC_ORIG_TABLE (the original's registered trial table), and the injection device, now INJ_DEVICE (default auto, as before). The events' kinetics come from QC_INJ_KINETICS (JSON of tau_s, rise_s, min_interval_s, edge_s) where a recipe sets them (iGluSnFR4s sets); unset, the injection tool's defaults as before.

A second GFP injection whose footprints differ from the solver's start.

The first dataset's footprints are Gaussians of sigma 1.33 px, the solver's
starting footprint (sigma_px), so a fit that moves least from its start
looks best. Here: GFP control 847983, path DMD1, trials 1-3; 60 sources
cycling through three footprints: Gaussian sigma 1.0 px, Gaussian sigma
1.8 px, and an elongated Gaussian (sigma 2.2 x 0.9 px, major axis at 30
degrees from the rows). Events as in the first dataset (rate 1 Hz, sizes
0.25-8 in 200 Hz frame units at the peak pixel), seed 847984.

usage: inject_fp.py [OUT_DIR]
"""

import json
import os
import logging
import math
import sys
import time

import numpy as np

from giant_python.simulation import injection as inj

OUT = sys.argv[1] if len(sys.argv) > 1 else "D:/GIAnT_testdata/siloref/wp6/injection/847983fp_inj"
TYPES = ("gauss1.0", "gauss1.8", "elong2.2x0.9")


class RotatedGaussian:
    """An elongated Gaussian with a peak of 1 at the source, its major axis
    at ``angle_deg`` from the rows (the injection's footprint interface)."""

    kind = "rotated_gaussian"

    def __init__(self, sigma_major, sigma_minor, angle_deg, radius_sigmas=4.0):
        """Store the widths, the angle and the support radius."""
        self.sigma = (float(sigma_major), float(sigma_minor))
        self.angle = float(angle_deg)
        self.radius = float(radius_sigmas) * self.sigma[0]
        self.peak_offset = (0.0, 0.0)

    def __call__(self, dr, dc):
        """Value at row and column offsets from the source."""
        dr = np.asarray(dr, dtype=np.float64)
        dc = np.asarray(dc, dtype=np.float64)
        t = math.radians(self.angle)
        u = dr * math.cos(t) + dc * math.sin(t)
        v = -dr * math.sin(t) + dc * math.cos(t)
        q = (u / self.sigma[0]) ** 2 + (v / self.sigma[1]) ** 2
        return np.where(dr**2 + dc**2 > self.radius**2, 0.0, np.exp(-0.5 * q))

    def describe(self):
        """Parameters, as stored in the truth file."""
        return {"kind": self.kind, "sigma_major_minor": list(self.sigma),
                "angle_deg": self.angle, "radius_px": self.radius}


def footprint(kind):
    """The footprint of a type name."""
    if kind == "gauss1.0":
        return inj.GaussianFootprint(1.0, 4.0)
    if kind == "gauss1.8":
        return inj.GaussianFootprint(1.8, 4.0)
    return RotatedGaussian(2.2, 0.9, 30.0)


def main():
    """Inject and summarize."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    n = 60
    kinds = [TYPES[i % 3] for i in range(n)]
    settings = inj.InjectionSettings(rate_hz=1.0, seed=847984, device=os.environ.get("INJ_DEVICE", "auto"),
                                     **json.loads(os.environ.get("QC_INJ_KINETICS") or "{}"))
    t0 = time.time()
    summary = inj.inject_session(
        os.environ["QC_ORIG_TABLE"],
        OUT,
        trials=(1, 2, 3),
        paths=(1,),
        n_sources=n,
        settings=settings,
        footprints={1: [footprint(k) for k in kinds]},
    )
    summary["wall_s"] = time.time() - t0
    summary["footprint_types"] = kinds
    with open(f"{OUT}/footprint_types.json", "w") as f:
        json.dump(kinds, f)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
