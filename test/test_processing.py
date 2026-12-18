import numpy as np
import pytest
from scipy.signal import get_window

from radarsig.filters import filter_power_response
from radarsig.processing import (
    compute_filter_response,
    compute_pulse_pair_mean,
    compute_pulse_pair_snr,
    compute_pulse_pair_snr_db,
    compute_pulse_pair_variance,
    compute_pulse_pair_width,
    compute_pulse_phase_difference,
    compute_signal_quality_index,
    compute_spectrum,
    spectrum_mean_frequency,
    spectrum_mean_frequency_sd,
)
from radarsig.signal_generator import gaussian_doppler_psd, generate_gaussian_doppler_signal


# test_compute_pulse_phase_difference_shape() {{{1
def test_compute_pulse_phase_difference_shape():
    n_range = 3
    n_pulse = 10
    iq_data = np.random.randn(n_range, n_pulse) + 1j * np.random.randn(n_range, n_pulse)

    delta_phi = compute_pulse_phase_difference(iq_data)
    assert delta_phi.shape == (n_range, n_pulse - 1)
    assert isinstance(delta_phi, np.ndarray)


# test_compute_pulse_phase_difference_values() {{{1
def test_compute_pulse_phase_difference_values():
    # Test with known constant phase progression (e.g. delta = pi/4 per pulse)
    n_pulse = 4
    delta = np.pi / 4
    pulses = np.array([0.0, delta, 2 * delta, 3 * delta])
    iq_data = np.exp(1j * pulses).reshape(1, -1)

    delta_phi = compute_pulse_phase_difference(iq_data)

    # iq[:, 1:] * np.conj(iq[:, :-1]) -> angle(exp(j*p_{t+1}) * exp(-j*p_t)) = p_{t+1} - p_t = +delta
    expected = np.full((1, n_pulse - 1), delta)
    np.testing.assert_allclose(delta_phi, expected, atol=1e-7)


# test_compute_pulse_pair_mean() {{{1
def test_compute_pulse_pair_mean():
    n_range = 1
    delta = np.pi / 4
    prf = 1
    pulses = np.array([0.0, delta, 2 * delta, 3 * delta, 4 * delta])
    iq_data = np.exp(1j * pulses).reshape(1, -1)

    mean_freq = compute_pulse_pair_mean(iq_data, prf=1)
    expected_mean_freq = prf / (2 * np.pi) * delta

    assert mean_freq.shape == (n_range,)
    np.testing.assert_allclose(mean_freq, expected_mean_freq, atol=1e-7)


# test_compute_signal_quality_index() {{{1
def test_compute_signal_quality_index():
    n_range = 1
    n_pulse = 5
    # Constant signal (pure tone) should have SQI = 1.0
    iq_data = np.ones((n_range, n_pulse), dtype=complex)
    sqi = compute_signal_quality_index(iq_data)
    assert sqi.shape == (n_range,)
    np.testing.assert_allclose(sqi, [1.0], atol=1e-7)

    # Zero signal should handle division by zero gracefully (SQI = 0.0)
    iq_zero = np.zeros((n_range, n_pulse), dtype=complex)
    sqi_zero = compute_signal_quality_index(iq_zero)
    np.testing.assert_allclose(sqi_zero, [0.0], atol=1e-7)


# test_compute_pulse_pair_variance() {{{1
def test_compute_pulse_pair_variance():
    n_pulses = 1024
    prf = 100.0
    true_mean = 15.0
    width = 3.0  # Hz

    # Generate signal
    iq = generate_gaussian_doppler_signal(
        n_pulses=n_pulses,
        prf=prf,
        mean=true_mean,
        width=width,
        seed=42,
    )

    # Estimate variance
    est_variance = compute_pulse_pair_variance(iq, prf=prf)
    np.testing.assert_allclose(est_variance, width**2, rtol=0.2)


# test_compute_pulse_pair_width() {{{1
def test_compute_pulse_pair_width():
    n_pulses = 1024
    prf = 100.0
    true_mean = 15.0
    width = 3.0  # Hz

    # Generate signal
    iq = generate_gaussian_doppler_signal(
        n_pulses=n_pulses,
        prf=prf,
        mean=true_mean,
        width=width,
        seed=42,
    )

    # Estimate width
    est_width = compute_pulse_pair_width(iq, prf=prf)
    assert np.all(est_width >= 0.0)
    np.testing.assert_allclose(est_width, width, rtol=0.10)


# test_compute_pulse_pair_snr() {{{1
def test_compute_pulse_pair_snr():
    n_pulses = 1024
    prf = 100.0
    true_mean = 15.0
    width = 3.0  # Hz
    true_snr_db = 20.0  # dB, equivalent to a linear SNR of 100

    # Generate signal
    iq = generate_gaussian_doppler_signal(
        n_pulses=n_pulses,
        prf=prf,
        mean=true_mean,
        width=width,
        snr_db=true_snr_db,
        seed=42,
    )

    est_snr = compute_pulse_pair_snr(iq)
    np.testing.assert_allclose(est_snr, 10 ** (true_snr_db / 10.0), rtol=0.1)

    est_snr_db = compute_pulse_pair_snr_db(iq)
    np.testing.assert_allclose(est_snr_db, true_snr_db, atol=0.5)


# test_compute_pulse_pair_nd() {{{1
def test_compute_pulse_pair_nd():
    n_range = 100
    n_pulses = 1024
    prf = 100.0
    true_mean = 15.0
    width = 3.0  # Hz
    true_snr_db = 20.0  # dB, equivalent to a linear SNR of 100

    # Generate 2D IQ data of shape (n_range, n_pulses)
    iq_2d = np.array(
        [
            generate_gaussian_doppler_signal(
                n_pulses=n_pulses,
                prf=prf,
                mean=true_mean,
                width=width,
                snr_db=true_snr_db,
                seed=42 + i,
            )
            for i in range(n_range)
        ]
    )

    est_variance = compute_pulse_pair_variance(iq_2d, prf=prf)
    assert est_variance.shape == (n_range,)
    np.testing.assert_allclose(est_variance, width**2, rtol=0.3)

    est_snr_db = compute_pulse_pair_snr_db(iq_2d)
    assert est_snr_db.shape == (n_range,)
    np.testing.assert_allclose(est_snr_db, true_snr_db, atol=2.5)


# test_compute_spectrum() {{{1
def test_compute_spectrum():
    x = np.array([1.0, 2.0, 3.0, 4.0])

    freqs, spectrum = compute_spectrum(x)

    np.testing.assert_allclose(freqs, np.fft.fftshift(np.fft.fftfreq(x.size)))
    np.testing.assert_allclose(spectrum, np.fft.fftshift(np.fft.fft(x)))


# test_compute_spectrum_window() {{{1
def test_compute_spectrum_window():
    x = np.ones(8)
    window_values = get_window("hann", x.size, fftbins=True)

    _, spectrum = compute_spectrum(x, window="hann")

    np.testing.assert_allclose(spectrum, np.fft.fftshift(np.fft.fft(x * window_values)), atol=1e-12)


# test_compute_spectrum_sample_rate() {{{1
def test_compute_spectrum_sample_rate():
    x = np.ones(8)

    freqs, _ = compute_spectrum(x, sample_rate=100.0)

    expected = np.fft.fftshift(np.fft.fftfreq(x.size, d=1.0 / 100.0))
    np.testing.assert_allclose(freqs, expected)


# test_compute_spectrum_n() {{{1
def test_compute_spectrum_n():
    x = np.arange(4.0)

    freqs, spectrum = compute_spectrum(x, n=8)

    assert freqs.size == 8
    np.testing.assert_allclose(spectrum, np.fft.fftshift(np.fft.fft(x, n=8)))

    _, truncated = compute_spectrum(x, n=2)
    np.testing.assert_allclose(truncated, np.fft.fftshift(np.fft.fft(x, n=2)))


# test_compute_spectrum_nd() {{{1
def test_compute_spectrum_nd():
    x = np.arange(12.0).reshape(2, 6)

    freqs, spectrum = compute_spectrum(x)

    expected = np.fft.fftshift(np.fft.fft(x, axis=-1), axes=-1)
    np.testing.assert_allclose(spectrum, expected)
    assert freqs.shape == (6,)


# test_compute_spectrum_window_length_mismatch() {{{1
def test_compute_spectrum_window_length_mismatch():
    with pytest.raises(ValueError, match="window must have length 8"):
        compute_spectrum(np.ones(8), window=np.ones(7))


# test_compute_filter_response() {{{1
def test_compute_filter_response():
    freqs, response = compute_filter_response([1.0], [1.0], worN=8)

    np.testing.assert_allclose(freqs, np.linspace(0.0, 0.5, 8, endpoint=False))
    np.testing.assert_allclose(response, np.ones(8))


# test_compute_filter_response_sample_rate() {{{1
def test_compute_filter_response_sample_rate():
    freqs, _ = compute_filter_response([1.0], [1.0], worN=8, sample_rate=100.0)

    np.testing.assert_allclose(freqs, np.linspace(0.0, 50.0, 8, endpoint=False))


# test_pulse_pair_mean_sign_matches_generator() {{{1
def test_pulse_pair_mean_sign_matches_generator():
    """A positive Doppler frequency in the generator must give a positive estimate.

    Pins the R(1) = E[x(n+1) x*(n)] convention across generator and estimator. A
    conjugation flip anywhere in the chain makes this test negative. Tolerance is
    ~7 sigma of the estimator SD for these parameters.
    """
    prf = 1000.0
    true_mean = 100.0  # Hz, well inside the unambiguous interval
    iq = generate_gaussian_doppler_signal(n_pulses=256, prf=prf, mean=true_mean, width=10.0, seed=0)

    est_mean = compute_pulse_pair_mean(iq, prf=prf)

    assert est_mean > 0.0
    np.testing.assert_allclose(est_mean, true_mean, atol=4.0)


# test_spectrum_mean_frequency_narrow_at_mean() {{{1
def test_spectrum_mean_frequency_narrow_at_mean():
    prf = 1000.0
    mean_hz = 100.0
    dt = 1.0 / prf
    freqs = np.fft.fftshift(np.fft.fftfreq(16384, d=dt))
    psd = gaussian_doppler_psd(freqs, prf, width=1.0, mean=mean_hz)
    assert spectrum_mean_frequency(psd, freqs, prf) == pytest.approx(mean_hz, abs=0.1)


# test_spectrum_mean_frequency_zero_mean() {{{1
def test_spectrum_mean_frequency_zero_mean():
    prf = 1000.0
    dt = 1.0 / prf
    freqs = np.fft.fftshift(np.fft.fftfreq(16384, d=dt))
    psd = gaussian_doppler_psd(freqs, prf, width=1.0)
    assert spectrum_mean_frequency(psd, freqs, prf) == pytest.approx(0.0, abs=0.1)


# test_spectrum_mean_frequency_bimodal() {{{1
def test_spectrum_mean_frequency_bimodal():
    # A symmetric bimodal spectrum (double canceller on a wide Gaussian) has a
    # negative real R(1), so the circular mean is +/-PRF/2, not the centroid 0.
    prf = 2000.0
    dt = 1.0 / prf
    freqs = np.fft.fftshift(np.fft.fftfreq(16384, d=dt))
    psd = gaussian_doppler_psd(freqs, prf, width=400.0)
    psd = psd * filter_power_response([1.0, -2.0, 1.0], [1.0], freqs, prf)
    assert abs(spectrum_mean_frequency(psd, freqs, prf)) == pytest.approx(prf / 2.0, abs=0.5)


# test_spectrum_mean_frequency_sd_narrow() {{{1
def test_spectrum_mean_frequency_sd_narrow():
    # For a narrow Gaussian, rho = exp(-2 pi^2 (sigma_f/prf)^2) exactly, so the
    # SD must match the Doviak--Zrnic formula evaluated with that analytic rho.
    prf = 1000.0
    width_hz = 10.0
    n_pulses = 64
    dt = 1.0 / prf
    freqs = np.fft.fftshift(np.fft.fftfreq(16384, d=dt))
    psd = gaussian_doppler_psd(freqs, prf, width=width_hz)

    rho = np.exp(-2.0 * np.pi**2 * (width_hz / prf) ** 2)
    expected = (prf / (2.0 * np.pi)) * np.sqrt((1.0 / rho**2 - 1.0) / (2.0 * n_pulses))

    assert spectrum_mean_frequency_sd(psd, freqs, prf, n_pulses) == pytest.approx(
        expected, rel=1e-6
    )


# test_spectrum_mean_frequency_sd_uniform_cap() {{{1
def test_spectrum_mean_frequency_sd_uniform_cap():
    # A uniform spectrum has R(1) = 0 (rho = 0), so the SD is capped at the
    # uniform-phase limit PRF/(2 sqrt(3)).
    prf = 1000.0
    n_pulses = 64
    dt = 1.0 / prf
    freqs = np.fft.fftshift(np.fft.fftfreq(16384, d=dt))
    psd = np.ones_like(freqs)

    assert spectrum_mean_frequency_sd(psd, freqs, prf, n_pulses) == pytest.approx(
        prf / (2.0 * np.sqrt(3.0)), rel=1e-6
    )

