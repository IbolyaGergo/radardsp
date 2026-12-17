from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tomllib
from scipy.signal import freqz, lfilter, tf2zpk


# filters/*.toml live at the repository root; resolve them relative to this
# module so lookups work regardless of the current working directory.
_FILTERS_DIR = Path(__file__).resolve().parents[2] / "filters"


@dataclass(frozen=True)
class Filter:
    """Digital filter coefficients with provenance metadata.

    Frozen (immutable) so a Filter can be shared and cached without risk of
    mutation. The filter's name lives in the registry key, not in a field.
    """

    b: np.ndarray
    a: np.ndarray
    source: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        # frozen=True makes ANY attribute assignment raise FrozenInstanceError
        # (the dataclass replaces __setattr__), including the normalization we
        # want to do here. We still need to normalize (list -> ndarray with a
        # fresh copy) and validate once, at construction time. So bypass the
        # frozen guard via object.__setattr__, the base implementation that
        # writes the instance dict directly and is not overridden by the
        # dataclass. After __post_init__ the object is genuinely immutable.
        b = np.array(self.b, dtype=float)
        a = np.array(self.a, dtype=float)
        if a[0] != 1.0:
            raise ValueError("a[0] must be 1 (normalized denominator)")
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "a", a)


def _load_toml(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read (b, a) coefficients from a TOML file (storage for file-backed filters)."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return np.array(data["b"], dtype=float), np.array(data["a"], dtype=float)


class _LazyFilter:
    """A filter whose coefficients live in a file, parsed on first use.

    Carries the same metadata as `Filter`, so inline and file-backed filters
    are interchangeable entries in `FILTER_REGISTRY`.
    """

    def __init__(self, path: str | Path, source: str = "", description: str = "") -> None:
        self._path = path
        self._source = source
        self._description = description
        self._filter: Filter | None = None

    def load(self) -> Filter:
        """Parse the file once and cache the resulting Filter."""
        filt = self._filter
        if filt is None:
            b, a = _load_toml(self._path)
            filt = Filter(b=b, a=a, source=self._source, description=self._description)
            self._filter = filt
        return filt


FILTER_REGISTRY: dict[str, Filter | _LazyFilter] = {
    "fir_single": Filter(
        b=[1.0, -1.0],
        a=[1.0],
        source="fir-canceller",
        description="single delay-line canceller, 20 dB/decade",
    ),
    "fir_double": Filter(
        b=[1.0, -2.0, 1.0],
        a=[1.0],
        source="fir-canceller",
        description="double canceller, 40 dB/decade",
    ),
    "fir_asr11_lowprf_40db": Filter(
        b=[0.50178, -0.80291, 0.06899, 0.30685, -0.06807],
        a=[1.0],
        source="asr-11",
        description="5-tap FIR, ASR-11 low-PRF, 40 dB rejection (Radar Handbook p. 2.51)",
    ),
    "iir_rvp8_widest_40db": Filter(
        b=[0.37359302, -1.42239330, 2.09937656, -1.42239330, 0.37359302],
        a=[1.0, -1.97031054, 1.79477930, -0.78656442, 0.13969494],
        source="rvp-8",
        description="4th-order Chebyshev, RVP-8 widest, 40 dB stopband at ~0.07 cyc/sample",
    ),
    "bp_2845_8mhz": _LazyFilter(
        _FILTERS_DIR / "bp_2845_8MHz.toml",
        source="designed",
        description="bandpass, 2.845 MHz, 8 MHz",
    ),
}


def get_filter(name: str) -> Filter:
    """Return the named filter, loading file-backed ones on first use."""
    try:
        entry = FILTER_REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(FILTER_REGISTRY))
        raise KeyError(f"unknown filter {name!r}; known filters: {known}") from None
    return entry.load() if isinstance(entry, _LazyFilter) else entry


def compute_noise_power_gain_db(b: np.ndarray, a: np.ndarray, n_points: int = 512) -> float:
    """Compute theoretical noise power gain of an IIR filter in dB using freqz."""
    freqs, h = freqz(b, a, worN=n_points)
    h_power = np.abs(h) ** 2
    gain = np.trapezoid(h_power, freqs) / np.pi
    with np.errstate(divide="ignore"):
        return float(10 * np.log10(gain))


def step_response_settling(b, a, suppression_db=35.0, n_samples=4096):
    """
    Settling time from a unit-step response, expressed as DC suppression.

    The unit step represents a DC input. At each sample the instantaneous
    attenuation is 20*log10|y[n]| relative to the unit input, floored at
    -240 dB. The filter is considered settled at the first sample after which
    that attenuation is at most -suppression_db and stays there forever.

    suppression_db is an absolute suppression target (e.g. 35.0 for "DC
    suppressed by 35 dB or better"), which is the physically meaningful
    criterion when sizing warm-up against the clutter-to-signal ratio.

    Returns (settle_index, steady_state, attenuation_db) where attenuation_db
    is the per-sample 20*log10|y[n]|. settle_index is None if the target is not
    reached within n_samples.
    """
    if suppression_db <= 0:
        raise ValueError(f"suppression_db must be positive, got {suppression_db}")

    y = lfilter(b, a, np.ones(n_samples))

    # Steady state
    ss = np.sum(b) / np.sum(a)  # DC gain = H(z=1)
    attenuation_db = 20 * np.log10(np.maximum(np.abs(y), 1e-12))

    inside = attenuation_db <= -suppression_db
    outside_idx = np.flatnonzero(~inside)
    if outside_idx.size == 0:
        settle = 0
    elif outside_idx[-1] >= n_samples - 1:
        settle = None  # did not settle within n_samples
    else:
        settle = int(outside_idx[-1] + 1)

    return settle, ss, attenuation_db


def pole_settling_estimate(b, a, suppression_db=35.0):
    """
    Conservative estimate of the settling time from the slowest pole.

    The suppression target is absolute: |y[n]| <= 10**(-suppression_db/20).
    The unit-step transient is assumed to have amplitude at most 1 and to decay
    like |p_max|^n, so the instantaneous output is bounded by
    |y[n]| <= |y_ss| + |p_max|^n. The target is therefore guaranteed once
    |p_max|^n <= 10**(-suppression_db/20) - |y_ss|.

    Returns None if the steady-state suppression is not better than the target.
    FIR filters settle in len(b) - 1 samples.
    """
    if suppression_db <= 0:
        raise ValueError(f"suppression_db must be positive, got {suppression_db}")

    ss = abs(np.sum(b) / np.sum(a))  # |H(z=1)|
    threshold = 10 ** (-suppression_db / 20)
    if ss >= threshold:
        return None  # steady state never reaches the target suppression

    _, p, _ = tf2zpk(b, a)
    nonzero_poles = p[np.abs(p) > 0]
    if nonzero_poles.size == 0:
        return len(b) - 1  # FIR

    p_max = np.max(np.abs(nonzero_poles))
    return int(np.ceil(np.log(threshold - ss) / np.log(p_max)))
