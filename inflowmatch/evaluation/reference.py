"""DNS reference data for comparison.

Lee & Moser (2015), *Direct numerical simulation of turbulent channel flow up
to Re_tau = 5200*, JFM 774:395-415, at Re_tau = 543.5, 1000.5 and 1994.8; see
``dns_reference/README.md``.

The training data are wall-resolved LES, not DNS.  The high-wavenumber tail of
their spectra therefore falls below the DNS, and the total stress balance sits
a few percent low because the subgrid-scale contribution is missing from the
resolved field.  Neither is a defect.  The DNS is a sanity overlay; the target
of the models is the LES they were trained on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

REF_DIR = Path(__file__).resolve().parent / "dns_reference"

DNS_RE_TAU = 543.496
CITATION = ("Lee, M. & Moser, R.D. (2015), J. Fluid Mech. 774:395-415, "
            "Re_tau = 543.5 channel DNS")

FILES = {
    "mean": "LM_Channel_0550_mean_prof.dat",
    "fluc": "LM_Channel_0550_vel_fluc_prof.dat",
}


def available() -> bool:
    return all((REF_DIR / f).exists() for f in FILES.values())


def load() -> dict | None:
    """Return the DNS profiles in wall units, or ``None`` if unavailable."""
    if not available():
        return None

    mean = np.loadtxt(REF_DIR / FILES["mean"], comments="%")
    fluc = np.loadtxt(REF_DIR / FILES["fluc"], comments="%")

    # mean : y/delta, y+, U+, dU+/dy+, W+, P+
    # fluc : y/delta, y+, u'u'+, v'v'+, w'w'+, u'v'+, u'w'+, v'w'+, k+
    return {
        "re_tau": DNS_RE_TAU,
        "citation": CITATION,
        "y_plus": mean[:, 1],
        "u_plus": mean[:, 2],
        "y_plus_fluc": fluc[:, 1],
        "u_rms_plus": np.sqrt(np.maximum(fluc[:, 2], 0.0)),
        "v_rms_plus": np.sqrt(np.maximum(fluc[:, 3], 0.0)),
        "w_rms_plus": np.sqrt(np.maximum(fluc[:, 4], 0.0)),
        "uv_plus": fluc[:, 5],
        "k_plus": fluc[:, 8],
    }


def peak_urms() -> tuple[float, float]:
    """DNS peak ``u'_rms+`` and the ``y+`` at which it occurs."""
    d = load()
    if d is None:
        return float("nan"), float("nan")
    half = d["y_plus_fluc"] <= DNS_RE_TAU
    j = int(np.argmax(d["u_rms_plus"][half]))
    return float(d["u_rms_plus"][half][j]), float(d["y_plus_fluc"][half][j])


