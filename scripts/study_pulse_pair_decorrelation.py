#!/usr/bin/env python3
"""Demonstrate the Doviak-Zrnic pulse-pair decorrelation statement.

Sweeps the normalized spectrum width sigma_vn = sigma_v / (2 v_a) and compares the
Monte-Carlo standard deviation of the pulse-pair mean-velocity estimate
SD(v_hat) / (2 v_a) with the theoretical curve, for a family of signal-to-noise
ratios. The theory is capped at the uniform-phase limit (1/sqrt(12)), where the
phase of the sample covariance becomes uniform and the estimate carries no
information.

Physical read-out for fixed wavelength lambda and spectrum width sigma_v:
    2 v_a = lambda * PRF / 2
    sigma_vn = sigma_v / (2 v_a)  =>  PRF = 2 sigma_v / (lambda * sigma_vn)
    SD(v_hat) [m/s] = (y-axis value) * (2 v_a)

Theory follows Doviak and Zrnic (1993), sec. 6.4, with the measured lag-1
correlation shrunk by noise: rho_m = rho * SNR / (1 + SNR).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarsig.signal_generator import generate_gaussian_doppler_signal

# ==========================================
# CONFIGURATION
# ==========================================
PRF = 1000.0  # Hz; arbitrary -- cancels out of the normalized quantities
N_PULSES = 64  # M, number of pulses
N_MC = 500  # Monte-Carlo realizations per width and SNR
SIGMA_VN = np.linspace(0.02, 0.8, 50)

THRESHOLD_SIGMA_VN = 1.0 / (2.0 * np.pi)  # rho^2 = exp(-1)
UNIFORM_CAP = 1.0 / np.sqrt(12.0)  # SD of a uniform draw over the full interval
MARKERS = ["o", "s", "^", "v", "D", "P", "*", "X"]  # one per SNR, cycled


def pulse_pair_normalized_velocity(iq: np.ndarray) -> float:
    """Pulse-pair mean-velocity estimate, normalized by the full unambiguous interval.

    v_hat / (2 v_a) = arg(R(1)) / (2 pi), independent of wavelength and PRF.
    """
    r1 = np.sum(iq[1:] * np.conj(iq[:-1]))
    return float(np.angle(r1) / (2.0 * np.pi))


def theory_normalized_sd(
    sigma_vn: np.ndarray, n_pulses: int, snr_db: float | None = None
) -> np.ndarray:
    """Theoretical SD(v_hat) / (2 v_a), capped at the uniform-phase limit.

    Noise shrinks the measured lag-1 correlation to rho_m = rho * SNR/(1 + SNR),
    so the noise-free formula applies with rho replaced by rho_m.
    """
    rho2 = np.exp(-4.0 * np.pi**2 * sigma_vn**2)  # rho2 == rho^2 or rho squared
    if snr_db is not None and np.isfinite(snr_db):
        snr = 10.0 ** (snr_db / 10.0)
        rho2 = rho2 * (snr / (1.0 + snr)) ** 2
    sd = (1.0 / (2.0 * np.pi)) * np.sqrt((1.0 / rho2 - 1.0) / (2.0 * n_pulses))
    return np.minimum(sd, UNIFORM_CAP)


def run_monte_carlo(
    sigma_vn: float, n_pulses: int, n_mc: int, snr_db: float | None = None
) -> float:
    """Estimate SD(v_hat) / (2 v_a) for one normalized width and SNR."""
    width = sigma_vn * PRF  # sigma_f (Hz) = sigma_vn * PRF
    snr_db_arg = None if snr_db is None or np.isinf(snr_db) else snr_db
    estimates = np.empty(n_mc)
    for i in range(n_mc):
        iq = generate_gaussian_doppler_signal(
            n_pulses=n_pulses, prf=PRF, mean=0.0, width=width, snr_db=snr_db_arg, seed=i
        )
        estimates[i] = pulse_pair_normalized_velocity(iq)
    return float(np.std(estimates, ddof=1))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Study pulse-pair velocity decorrelation vs normalized spectrum width."
    )
    parser.add_argument(
        "--snr_db",
        "--snr",
        dest="snr_db",
        nargs="+",
        type=float,
        default=[float("inf"), 5, 0.0, -5.0],
        help="SNR values in dB to simulate (use inf for noise-free)",
    )
    parser.add_argument(
        "--n-mc",
        type=int,
        default=N_MC,
        help="Monte-Carlo realizations per width and SNR",
    )
    parser.add_argument(
        "--n-pulses",
        type=int,
        default=N_PULSES,
        help="Number of pulses (M)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output file path for the plot. If not specified, displays interactively.",
    )
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(args.snr_db)))
    sigma_vn_fine = np.linspace(SIGMA_VN[0], SIGMA_VN[-1], 400)

    for idx, (snr_db, color) in enumerate(zip(args.snr_db, colors, strict=False)):
        snr_label = "Noise-Free" if np.isinf(snr_db) else f"{snr_db:g} dB"
        marker = MARKERS[idx % len(MARKERS)]

        ax.plot(
            sigma_vn_fine,
            theory_normalized_sd(sigma_vn_fine, args.n_pulses, snr_db),
            color=color,
            linewidth=1.5,
            label=f"Theory {snr_label}",
        )

        print(f"Running Monte Carlo ({args.n_mc} x {len(SIGMA_VN)} widths, SNR {snr_label})...")
        mc_sd = np.array(
            [run_monte_carlo(svn, args.n_pulses, args.n_mc, snr_db) for svn in SIGMA_VN]
        )
        ax.plot(
            SIGMA_VN,
            mc_sd,
            marker=marker,
            linestyle="none",
            color=color,
            markersize=4,
            label=f"Monte-Carlo {snr_label}",
        )

    # Reference lines.
    ax.axhline(
        UNIFORM_CAP,
        color="gray",
        linestyle=":",
        linewidth=1.0,
        label=r"uniform cap $1/\sqrt{12}$",
    )
    ax.axvline(
        THRESHOLD_SIGMA_VN,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label=r"$\rho^2=e^{-1}$  ($\sigma_{vn}=1/2\pi$)",
    )

    ax.set_xlabel(r"$\sigma_{vn} = \sigma_v / (2\,v_a)$", fontsize=12)
    ax.set_ylabel(r"$\mathrm{SD}(\hat{v}) / (2\,v_a)$", fontsize=12)
    ax.set_title("Standard deviations of the mean velocity estimate", fontsize=12)
    ax.text(
        0.97,
        0.97,
        f"M = {args.n_pulses} samples",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8),
    )
    ax.grid(True, linestyle=":", alpha=0.6)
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
