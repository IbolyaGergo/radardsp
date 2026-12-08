#!/usr/bin/env python3
"""Physical read-out: SD of the pulse-pair mean-velocity estimate vs PRF.

Fixes wavelength and spectrum width, sweeps PRF, and compares the Monte-Carlo
standard deviation of the mean-velocity estimate (m/s) against the capped
pulse-pair theory. A horizontal line marks the required velocity accuracy.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarsig.signal_generator import generate_gaussian_doppler_signal

# ==========================================
# CONFIGURATION
# ==========================================
WAVELENGTH = 0.03  # m (X-band)
SIGMA_V = 4.0  # m/s, spectrum width
N_PULSES = 64  # M, number of pulses
N_MC = 500  # Monte-Carlo realizations per PRF
PRF_LIST = np.logspace(np.log10(200.0), np.log10(8000.0), 40)  # Hz

SIGMA_REQ = 1.0  # m/s, required velocity accuracy
SIGMA_VN_THRESHOLD = 1.0 / (2.0 * np.pi)  # rho^2 = exp(-1)
UNIFORM_CAP = 1.0 / np.sqrt(12.0)  # SD of a uniform draw over the full interval
SNR_DB_LIST = [float("inf"), 5.0, 0.0, -5.0]  # dB, best to worst
MARKERS = ["o", "s", "^", "v", "D", "P", "*", "X"]  # one per SNR, cycled


def pulse_pair_velocity_mps(iq: np.ndarray, wavelength: float, prf: float) -> float:
    """Pulse-pair mean-velocity estimate in m/s."""
    r1 = np.sum(iq[1:] * np.conj(iq[:-1]))
    return float(np.angle(r1) / (2.0 * np.pi) * (wavelength * prf / 2.0))


def theory_sd_mps(
    prf: np.ndarray,
    sigma_v: float,
    wavelength: float,
    n_pulses: int,
    snr_db: float | None = None,
) -> np.ndarray:
    """Theoretical SD of the mean-velocity estimate (m/s), capped.

    Noise shrinks the measured lag-1 correlation to rho_m = rho * SNR/(1 + SNR).
    """
    sigma_vn = 2.0 * sigma_v / (wavelength * prf)
    rho2 = np.exp(-4.0 * np.pi**2 * sigma_vn**2)
    if snr_db is not None and np.isfinite(snr_db):
        snr = 10.0 ** (snr_db / 10.0)
        rho2 = rho2 * (snr / (1.0 + snr)) ** 2
    sd_norm = (1.0 / (2.0 * np.pi)) * np.sqrt((1.0 / rho2 - 1.0) / (2.0 * n_pulses))
    sd_norm = np.minimum(sd_norm, UNIFORM_CAP)
    return sd_norm * (wavelength * prf / 2.0)


def run_monte_carlo(
    prf: float,
    sigma_v: float,
    wavelength: float,
    n_pulses: int,
    n_mc: int,
    snr_db: float | None = None,
) -> float:
    """Estimate SD of the mean-velocity estimate (m/s) for one PRF and SNR."""
    width = 2.0 * sigma_v / wavelength  # sigma_f (Hz)
    snr_db_arg = None if snr_db is None or np.isinf(snr_db) else snr_db
    estimates = np.empty(n_mc)
    for i in range(n_mc):
        iq = generate_gaussian_doppler_signal(
            n_pulses=n_pulses, prf=prf, mean=0.0, width=width, snr_db=snr_db_arg, seed=i
        )
        estimates[i] = pulse_pair_velocity_mps(iq, wavelength, prf)
    return float(np.std(estimates, ddof=1))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Study pulse-pair velocity SD (m/s) vs PRF for fixed width and wavelength."
    )
    parser.add_argument(
        "--sigma-v",
        type=float,
        default=SIGMA_V,
        help="Spectrum width in m/s",
    )
    parser.add_argument(
        "--snr-db",
        "--snr",
        dest="snr_db",
        nargs="+",
        type=float,
        default=SNR_DB_LIST,
        help="SNR values in dB to simulate (use inf for noise-free)",
    )
    parser.add_argument(
        "--n-pulses",
        type=int,
        default=N_PULSES,
        help="Number of pulses (M)",
    )
    parser.add_argument(
        "--n-mc",
        type=int,
        default=N_MC,
        help="Monte-Carlo realizations per PRF and SNR",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output file path for the plot. If not specified, displays interactively.",
    )
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(
        SIGMA_REQ,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label=r"$\sigma_\mathrm{req} = 1$ m/s",
    )

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(args.snr_db)))
    prf_fine = np.logspace(np.log10(PRF_LIST[0]), np.log10(PRF_LIST[-1]), 400)

    for idx, (snr_db, color) in enumerate(zip(args.snr_db, colors, strict=False)):
        marker = MARKERS[idx % len(MARKERS)]
        snr_label = "Noise-Free" if np.isinf(snr_db) else f"{snr_db:g} dB"

        ax.plot(
            prf_fine,
            theory_sd_mps(prf_fine, args.sigma_v, WAVELENGTH, args.n_pulses, snr_db),
            color=color,
            linewidth=1.5,
            label=f"Theory {snr_label}",
        )

        print(f"Running Monte Carlo ({args.n_mc} x {len(PRF_LIST)} PRFs, SNR {snr_label})...")
        mc_sd = np.array(
            [
                run_monte_carlo(prf, args.sigma_v, WAVELENGTH, args.n_pulses, args.n_mc, snr_db)
                for prf in PRF_LIST
            ]
        )
        ax.plot(
            PRF_LIST,
            mc_sd,
            marker=marker,
            linestyle="none",
            color=color,
            markersize=4,
            label=f"Monte-Carlo {snr_label}",
        )

    # D&Z threshold (depends on sigma_v only).
    prf_threshold = 2.0 * args.sigma_v / (WAVELENGTH * SIGMA_VN_THRESHOLD)
    ax.axvline(prf_threshold, color="gray", linestyle=":", linewidth=1.0, label=r"$\rho^2=e^{-1}$")

    # Fixed-parameter box.
    ax.text(
        0.97,
        0.97,
        f"$\lambda$ = {WAVELENGTH * 100:g} cm, $\sigma_v$ = {args.sigma_v:g} m/s\n"
        f"M = {args.n_pulses} samples",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8),
    )

    ax.set_xscale("log")
    ax.set_xlabel("PRF [Hz]", fontsize=12)
    ax.set_ylabel("SD of mean velocity estimate [m/s]", fontsize=12)
    ax.set_title("Standard deviations of the mean velocity estimate vs PRF", fontsize=12)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")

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
