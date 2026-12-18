#!/usr/bin/env python3
"""Filter-induced velocity distortion of a weather-only signal.

Minimal clutter-filter experiment. A Gaussian weather spectrum is generated at
each true velocity on a swept grid, passed through a high-pass clutter filter,
and the pulse-pair velocity is estimated. The bias (mean estimate minus true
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

from radarsig.filters import (
    apply_filter,
    filter_names_by_kind,
    filter_power_response,
    get_filter,
    notch_edge_3db,
    step_response_settling,
)
from radarsig.processing import (
    compute_pulse_pair_mean,
    spectrum_mean_frequency,
    spectrum_mean_frequency_sd,
)
from radarsig.signal_generator import gaussian_doppler_psd, generate_gaussian_doppler_signal
from radarsig.units import hz_to_velocity, velocity_to_hz

# ==========================================
# CONFIGURATION
# ==========================================
WAVELENGTH = 0.03  # m (X-band)
SIGMA_V = 4.0  # m/s, weather spectrum width
N_PULSES = 64  # M, pulses per block
N_MC = 500  # Monte-Carlo realizations per velocity
N_VEL = 41  # velocities swept over [-v_a, +v_a]
N_FFT = 16384  # frequency grid for the analytic reference


# estimate_velocity() {{{1
def estimate_velocity(iq: np.ndarray, prf: float) -> float:
    """Pulse-pair mean velocity in m/s."""
    return hz_to_velocity(float(compute_pulse_pair_mean(iq, prf)), WAVELENGTH)


# filtered_psd() {{{1
def filtered_psd(
    prf: float, mean_hz: float, width_hz: float, b: np.ndarray, a: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Folded Gaussian spectrum shaped by the filter's power response."""
    dt = 1.0 / prf
    freqs = np.fft.fftshift(np.fft.fftfreq(N_FFT, d=dt))
    psd = gaussian_doppler_psd(freqs, prf, width_hz, mean_hz)
    return freqs, psd * filter_power_response(b, a, freqs, prf)


# main() {{{1
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Study filter-induced velocity bias of a weather-only signal."
    )
    parser.add_argument(
        "--filter",
        choices=filter_names_by_kind("clutter-highpass") + filter_names_by_kind("reference"),
        default="fir_single",
        help="clutter filter to apply (registry name)",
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

    filt = get_filter(args.filter)
    b, a = filt.b, filt.a
    if len(a) == 1:  # FIR: transient is exactly the filter length minus one
        warm_up = len(b) - 1
    else:  # IIR: drop the settling transient
        settle, _, _ = step_response_settling(b, a, suppression_db=35.0)
        if settle is None:
            raise SystemExit(f"{args.filter} never reaches 35 dB DC suppression")
        warm_up = settle

    v_a = hz_to_velocity(args.prf / 2.0, WAVELENGTH)
    width_hz = velocity_to_hz(args.sigma_v, WAVELENGTH)
    v_list = np.linspace(-v_a, v_a, args.n_vel)
    notch_edge = hz_to_velocity(notch_edge_3db(b, a, args.prf), WAVELENGTH)

    # Analytic references: the M -> inf mean and the Doviak--Zrnic SD at M_eff.
    m_eff = args.n_pulses - warm_up
    analytic = np.empty_like(v_list)
    analytic_sd = np.empty_like(v_list)
    for idx, v in enumerate(v_list):
        freqs, psd = filtered_psd(args.prf, velocity_to_hz(v, WAVELENGTH), width_hz, b, a)
        analytic[idx] = hz_to_velocity(spectrum_mean_frequency(psd, freqs, args.prf), WAVELENGTH)
        analytic_sd[idx] = hz_to_velocity(
            spectrum_mean_frequency_sd(psd, freqs, args.prf, m_eff), WAVELENGTH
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
                mean=velocity_to_hz(v_true, WAVELENGTH),
                width=width_hz,
                seed=i,
            )
            estimates[i] = estimate_velocity(apply_filter(iq, b, a, warm_up=warm_up), args.prf)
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
        label="analytic",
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
    ax_sd.plot(
        v_list,
        analytic_sd,
        color="tab:blue",
        linewidth=1.5,
        label="analytic",
    )
    ax_sd.plot(
        v_list,
        sd,
        marker="o",
        linestyle="none",
        markersize=4,
        color="tab:red",
        label="Monte-Carlo",
    )
    ax_sd.axvline(-notch_edge, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.4)
    ax_sd.axvline(notch_edge, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.4)
    ax_sd.legend(loc="upper left")
    ax_sd.set_ylabel("SD of velocity estimate [m/s]")
    ax_sd.set_xlabel("true radial velocity [m/s]")
    ax_sd.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        f"filter {args.filter}, PRF = {args.prf:g} Hz, "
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
