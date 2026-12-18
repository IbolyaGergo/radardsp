"""Radar unit conversions (Doppler frequency <-> radial velocity)."""


# velocity_to_hz() {{{1
def velocity_to_hz(velocity: float, wavelength: float) -> float:
    """Doppler frequency (Hz) for a radial velocity (m/s) at `wavelength` (m)."""
    return 2.0 * velocity / wavelength


# hz_to_velocity() {{{1
def hz_to_velocity(freq_hz: float, wavelength: float) -> float:
    """Radial velocity (m/s) for a Doppler frequency (Hz) at `wavelength` (m)."""
    return freq_hz * wavelength / 2.0
