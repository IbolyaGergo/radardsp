"""Tests for radarsig.filters filter-analysis functions."""

import numpy as np
import pytest

from radarsig.filters import (
    apply_filter,
    clutter_attenuation_db,
    filter_names_by_kind,
    filter_power_response,
    notch_edge_3db,
)


# test_filter_power_response_passthrough() {{{1
def test_filter_power_response_passthrough():
    prf = 1000.0
    freqs = np.fft.fftshift(np.fft.fftfreq(1024, d=1.0 / prf))
    power = filter_power_response([1.0], [1.0], freqs, prf)
    np.testing.assert_allclose(power, np.ones_like(freqs), atol=1e-12)


# test_filter_power_response_single_canceller() {{{1
def test_filter_power_response_single_canceller():
    # |H(f)|^2 = 4 sin^2(pi f / prf) for b = [1, -1], a = [1].
    prf = 1000.0
    freqs = np.fft.fftshift(np.fft.fftfreq(1024, d=1.0 / prf))
    power = filter_power_response([1.0, -1.0], [1.0], freqs, prf)
    expected = 4.0 * np.sin(np.pi * freqs / prf) ** 2
    np.testing.assert_allclose(power, expected, atol=1e-12)


# test_notch_edge_3db_single() {{{1
def test_notch_edge_3db_single():
    # Peak is 4 (at Nyquist); the -3 dB edge is at |H|^2 = 2, i.e. f = prf/4.
    prf = 1000.0
    assert notch_edge_3db([1.0, -1.0], [1.0], prf) == pytest.approx(prf / 4.0, abs=0.5)


# test_notch_edge_3db_double() {{{1
def test_notch_edge_3db_double():
    # |H|^2 = 16 sin^4(pi f/prf); -3 dB from the peak 16 is at 8 -> sin = 0.5^0.25.
    prf = 1000.0
    expected = np.arcsin(0.5 ** 0.25) / np.pi * prf
    assert notch_edge_3db([1.0, -2.0, 1.0], [1.0], prf) == pytest.approx(expected, abs=0.5)


# test_clutter_attenuation_db_passthrough() {{{1
def test_clutter_attenuation_db_passthrough():
    # A pass-through filter attenuates nothing: CA = 0 dB.
    prf = 1000.0
    assert clutter_attenuation_db([1.0], [1.0], prf, width_hz=10.0) == pytest.approx(0.0, abs=0.1)


# test_clutter_attenuation_db_single_canceller_narrow() {{{1
def test_clutter_attenuation_db_single_canceller_narrow():
    # For [1, -1] and width << prf, folding is negligible and the residue is
    # exactly 2 (1 - exp(-2 pi^2 (w/prf)^2)); CA = -10 log10(residue).
    prf = 1000.0
    width_hz = 1.0
    residue = 2.0 * (1.0 - np.exp(-2.0 * np.pi**2 * (width_hz / prf) ** 2))
    expected_db = -10.0 * np.log10(residue)
    assert clutter_attenuation_db([1.0, -1.0], [1.0], prf, width_hz) == pytest.approx(
        expected_db, abs=0.5
    )


# test_clutter_attenuation_db_decreases_with_width() {{{1
def test_clutter_attenuation_db_decreases_with_width():
    prf = 1000.0
    narrow = clutter_attenuation_db([1.0, -1.0], [1.0], prf, width_hz=1.0)
    wide = clutter_attenuation_db([1.0, -1.0], [1.0], prf, width_hz=10.0)
    assert narrow > wide


# test_apply_filter_drops_transient() {{{1
def test_apply_filter_drops_transient():
    iq = np.array([1.0, 2.0, 3.0, 4.0])
    expected = np.array([1.0, 1.0, 1.0])
    np.testing.assert_array_equal(apply_filter(iq, [1.0, -1.0], [1.0], warm_up=1), expected)


# test_apply_filter_no_warm_up() {{{1
def test_apply_filter_no_warm_up():
    iq = np.array([1.0, 2.0, 3.0, 4.0])
    expected = np.array([1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(apply_filter(iq, [1.0, -1.0], [1.0]), expected)


# test_filter_names_by_kind() {{{1
def test_filter_names_by_kind():
    assert set(filter_names_by_kind("clutter-highpass")) == {
        "fir_single",
        "fir_double",
        "fir_asr11_lowprf_40db",
        "iir_rvp8_widest_40db",
    }
    assert filter_names_by_kind("bandpass") == ("bp_2845_8mhz",)
    assert filter_names_by_kind("reference") == ("allpass",)
