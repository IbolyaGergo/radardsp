"""Tests for radarsig.units."""

import pytest

from radarsig.units import hz_to_velocity, velocity_to_hz


# test_velocity_to_hz() {{{1
def test_velocity_to_hz():
    assert velocity_to_hz(15.0, 0.03) == pytest.approx(1000.0)
    assert velocity_to_hz(0.0, 0.03) == 0.0


# test_hz_to_velocity() {{{1
def test_hz_to_velocity():
    assert hz_to_velocity(1000.0, 0.03) == pytest.approx(15.0)


# test_velocity_hz_roundtrip() {{{1
def test_velocity_hz_roundtrip():
    for velocity in (-30.0, 0.0, 15.0, 47.0):
        assert hz_to_velocity(velocity_to_hz(velocity, 0.03), 0.03) == pytest.approx(velocity)
