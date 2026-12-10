#!/usr/bin/env python3
"""Filter-induced velocity distortion of a weather-only signal.

Minimal clutter-filter experiment. A Gaussian weather spectrum is generated at
each true velocity on a swept grid, passed through an FIR high-pass filter, and
the pulse-pair velocity is estimated. The bias (mean estimate minus true
velocity) and standard deviation are plotted against true velocity. No clutter
and no noise, so every effect visible here is caused by the filter shaping the
weather spectrum near DC.

What to look for:
    * zero bias far from the notch
    * positive bias for v_true > 0 inside the notch, negative for v_true < 0
    * an SD bump near DC -- the "blind zone" where the filter reshapes the
      weather spectrum into two lobes and the velocity estimate becomes noisy

The Monte-Carlo bias is overlaid with the asymptotic (M -> infinity) pulse-pair
mean of the folded, filtered spectrum, computed directly in the frequency
domain. If the two disagree, treat it as a bug, not as noise.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import freqz, lfilter

from radarsig.processing import compute_pulse_pair_mean
from radarsig.signal_generator import gaussian_doppler_psd, generate_gaussian_doppler_signal

# ==========================================
# CONFIGURATION
# ==========================================
WAVELENGTH = 0.03  # m (X-band)
SIGMA_V = 4.0  # m/s, weather spectrum width
N_PULSES = 64  # M, pulses per block
N_MC = 500  # Monte-Carlo realizations per velocity
N_VEL = 41  # velocities swept over [-v_a, +v_a]
N_FFT = 16384  # frequency grid for the analytic reference

FILTERS = {
    "single": [1.0, -1.0],  # single delay-line canceller, 20 dB/decade
    "double": [1.0, -2.0, 1.0],  # double canceller, 40 dB/decade
}


# velocity_to_hz() {{{1
def velocity_to_hz(velocity: float) -> float:
    """Doppler frequency in Hz for a radial velocity (m/s)."""
    return 2.0 * velocity / WAVELENGTH


# hz_to_velocity() {{{1
def hz_to_velocity(freq_hz: float) -> float:
    """Radial velocity (m/s) for a Doppler frequency in Hz."""
    return freq_hz * WAVELENGTH / 2.0


# apply_fir() {{{1
def apply_fir(iq: np.ndarray, b: list[float]) -> np.ndarray:
    """Filter `iq` with FIR coefficients `b` and drop the startup transient."""
    y = lfilter(b, [1.0], iq)
    return y[len(b) - 1 :]


# estimate_velocity() {{{1
def estimate_velocity(iq: np.ndarray, prf: float) -> float:
    """Pulse-pair mean velocity in m/s."""
    return hz_to_velocity(float(compute_pulse_pair_mean(iq, prf)))


# filter_power_response() {{{1
def filter_power_response(b: list[float], freqs: np.ndarray, prf: float) -> np.ndarray:
    """|H(f)|^2 of an FIR filter on a frequency grid (Hz)."""
    _, h = freqz(b, [1.0], worN=freqs, fs=prf)
    return np.abs(h) ** 2


# analytic_velocity() {{{1
def analytic_velocity(prf: float, mean_hz: float, width_hz: float, b: list[float]) -> float:
    """Asymptotic pulse-pair mean velocity (m/s) of a folded, filtered Gaussian spectrum.

    Matches the generator's folding via gaussian_doppler_psd, then applies the
    filter in the steady state, i.e. the M -> inf limit of the Monte-Carlo
    estimate.
    """
    dt = 1.0 / prf
    freqs = np.fft.fftshift(np.fft.fftfreq(N_FFT, d=dt))  # sorted [-prf/2, prf/2)

    psd = gaussian_doppler_psd(freqs, prf, width_hz, mean_hz)
    h2 = filter_power_response(b, freqs, prf)

    r1 = np.trapezoid(h2 * psd * np.exp(1j * 2.0 * np.pi * freqs * dt), freqs)
    return hz_to_velocity(float(np.angle(r1) / (2.0 * np.pi * dt)))


# notch_edge_3db() {{{1
def notch_edge_3db(prf: float, b: list[float]) -> float:
    """Velocity (m/s) where the filter attenuates by -3 dB relative to input."""
    dt = 1.0 / prf
    freqs = np.fft.fftshift(np.fft.fftfreq(N_FFT, d=dt))
    h2 = filter_power_response(b, freqs, prf)

    positive = freqs >= 0.0
    f_edge = freqs[positive][np.argmin(np.abs(h2[positive] - 0.5))]
    return hz_to_velocity(float(f_edge))


# main() {{{1
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Study filter-induced velocity bias of a weather-only signal."
    )
    parser.add_argument(
        "--filter",
        choices=list(FILTERS.keys()),
        default="single",
        help="FIR clutter filter to apply",
    )
    parser.add_argument("--prf", type=float, default=2000.0, help="PRF in Hz")
    parser.add_argument(
        "--sigma-v", type=float, default=SIGMA_V, help="Weather spectrum width in m/s"
    )
    parser.add_argument("--n-pulses", type=int, default=N_PULSES, help="Pulses per block (M)")
    parser.add_argument("--n-mc", type=int, default=N_MC, help="Monte-Carlo realizations")
    parser.add_argument("--n-vel", type=int, default=N_VEL, help="Velocities in the sweep")
    parser.add_argument(
        "--out", type=Path, default=None, help="Output file path; displays if omitted"
    )
    args = parser.parse_args()

    b = FILTERS[args.filter]
    v_a = WAVELENGTH * args.prf / 4.0
    width_hz = velocity_to_hz(args.sigma_v)
    v_list = np.linspace(-v_a, v_a, args.n_vel)
    notch_edge = notch_edge_3db(args.prf, b)

    # Analytic (M -> inf) reference.
    analytic = np.array(
        [analytic_velocity(args.prf, velocity_to_hz(v), width_hz, b) for v in v_list]
    )

    # Monte-Carlo bias and SD.
    bias = np.empty_like(v_list)
    sd = np.empty_like(v_list)
    for idx, v_true in enumerate(v_list):
        estimates = np.empty(args.n_mc)
        for i in range(args.n_mc):
            iq = generate_gaussian_doppler_signal(
                n_pulses=args.n_pulses,
                prf=args.prf,
                mean=velocity_to_hz(v_true),
                width=width_hz,
                seed=i,
            )
            estimates[i] = estimate_velocity(apply_fir(iq, b), args.prf)
        bias[idx] = np.mean(estimates) - v_true
        sd[idx] = np.std(estimates, ddof=1)

    fig, (ax_bias, ax_sd) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    # Bias panel.
    ax_bias.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax_bias.axvline(
        -notch_edge,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label=r"$-3$ dB notch edge",
    )
    ax_bias.axvline(notch_edge, color="tab:red", linestyle="--", linewidth=1.0)
    ax_bias.plot(
        v_list,
        analytic - v_list,
        color="tab:blue",
        linewidth=1.5,
        label=r"analytic ($M\to\infty$)",
    )
    ax_bias.plot(
        v_list,
        bias,
        marker="o",
        linestyle="none",
        markersize=4,
        color="tab:orange",
        label="Monte-Carlo",
    )
    ax_bias.set_ylabel("velocity bias [m/s]")
    ax_bias.grid(True, linestyle=":", alpha=0.6)
    ax_bias.legend(loc="upper left")
    ax_bias.set_title("Filter-induced velocity distortion (weather-only)", fontsize=12)

    # SD panel.
    ax_sd.plot(v_list, sd, marker="o", linestyle="none", markersize=4, color="tab:red")
    ax_sd.axvline(-notch_edge, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.4)
    ax_sd.axvline(notch_edge, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.4)
    ax_sd.set_ylabel("SD of velocity estimate [m/s]")
    ax_sd.set_xlabel("true radial velocity [m/s]")
    ax_sd.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        f"filter {b}, PRF = {args.prf:g} Hz, "
        f"sigma_v = {args.sigma_v:g} m/s, M = {args.n_pulses}",
        fontsize=11,
    )
    fig.tight_layout()

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=300)
        plt.close(fig)
        print(f"Plot saved to {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
