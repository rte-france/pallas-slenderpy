"""Tests for the bundle forces: per-conductor forces and wake drag."""

import numpy as np
import pytest

from slenderpy.force.air import Air
from slenderpy.force.bundle import WAKE_MODELS, PerConductor, WakeDrag
from slenderpy.force.core import Constant, Gravity, PointExcitation
from slenderpy.force.wind import ConstantWind, WindDrag

D = 0.03
NS = 11


def _call(force, offsets, t=0.1, velocity=0.0):
    """Force on straight conductors at ``offsets`` (y, z), in diameters."""
    offsets = np.asarray(offsets, dtype=float) * D
    ones = np.ones((len(offsets), NS))
    x = np.linspace(0.0, 100.0, NS) * ones
    y, z = (offsets[:, [k]] * ones for k in (0, 1))
    return force(x, t, y, z, velocity * ones, 0.0 * ones)


class _Wind:
    """Uniform wind in any direction."""

    def __init__(self, wy, wz):
        self.components = wy, wz

    def velocity(self, x, t):
        return self.components


def test_per_conductor_applies_each_force_to_its_conductor():
    excitation = PointExcitation(frequency=1.0, amplitude=5.0, position=50.0)
    fy, fz = _call(
        PerConductor((None, excitation, Constant(1.0, 2.0))), [(0, 0)] * 3, t=0.25
    )
    assert fy.shape == fz.shape == (3, NS)
    assert not fz[0].any() and not fy[:2].any()
    assert fz[1, 5] == pytest.approx(5.0 / 10.0)
    assert np.all(fy[2] == 1.0) and np.all(fz[2] == 2.0)


def test_per_conductor_checks_its_input():
    with pytest.raises(ValueError, match="2 forces for 3"):
        _call(PerConductor((None, None)), [(0, 0)] * 3)
    with pytest.raises(ValueError, match="Gravity"):
        PerConductor((Gravity(1.0), None))


def test_per_conductor_composes():
    fy, _ = _call(PerConductor((Constant(1.0, 0.0), None)) + (2.0, 0.0), [(0, 0)] * 2)
    assert np.all(fy[0] == 3.0) and np.all(fy[1] == 2.0)


@pytest.mark.parametrize("model", list(WAKE_MODELS))
def test_out_of_the_wake_the_drag_is_the_one_of_a_single_cylinder(model):
    """Conductors side by side across the wind."""
    wind = ConstantWind(12.0)
    offsets = [(0.0, 0.0), (0.0, 15.0)]
    found = _call(WakeDrag(D, wind, model), offsets, velocity=1.5)
    expected = _call(WindDrag(D, wind, 1.2), offsets, velocity=1.5)
    assert found[0] == pytest.approx(expected[0])
    assert found[1] == pytest.approx(expected[1])


@pytest.mark.parametrize("model", list(WAKE_MODELS))
def test_leeward_conductor_is_shielded_and_drawn_to_the_wake_axis(model):
    speed = 10.0
    for height in (1.0, -1.0):
        fy, fz = _call(
            WakeDrag(D, ConstantWind(speed), model), [(0.0, 0.0), (12.0, height)]
        )
        single = 0.5 * Air().density * D * 1.2 * speed**2
        assert fy[0] == pytest.approx(single)
        assert np.all(fz[0] == 0.0)
        assert np.all((fy[1] > 0.0) & (fy[1] < single))
        assert np.all(fz[1] * height < 0.0)


@pytest.mark.parametrize("model", list(WAKE_MODELS))
def test_rotating_wind_and_bundle_together_rotates_the_force(model):
    angle = 0.7
    c, s = np.cos(angle), np.sin(angle)
    offsets = np.array([(0.0, 0.0), (12.0, 1.5)])
    fy, fz = _call(WakeDrag(D, _Wind(10.0, 0.0), model), offsets)
    turned = offsets @ np.array([[c, s], [-s, c]])
    gy, gz = _call(WakeDrag(D, _Wind(10.0 * c, 10.0 * s), model), turned)
    assert gy == pytest.approx(c * fy - s * fz)
    assert gz == pytest.approx(s * fy + c * fz, abs=1.0e-12)


def test_the_closest_upstream_conductor_sets_the_wake():
    drag = WakeDrag(D, ConstantWind(10.0))
    three = _call(drag, [(0.0, 0.0), (10.0, 0.0), (20.0, 0.5)])
    two = _call(drag, [(10.0, 0.0), (20.0, 0.5)])
    assert three[0][2] == pytest.approx(two[0][1])
    assert three[1][2] == pytest.approx(two[1][1])


def test_no_wind_gives_the_drag_of_the_motion():
    fy, fz = _call(WakeDrag(D, ConstantWind(0.0)), [(0, 0), (12, 0)], velocity=2.0)
    assert np.all(fy < 0.0) and np.all(fz == 0.0)


@pytest.mark.parametrize("model", list(WAKE_MODELS))
def test_coefficients_join_the_isolated_cylinder_across_the_wake(model):
    """Drag even and lift odd in the height, 1.2 and 0 far from the axis."""
    z = np.linspace(-6.0, 6.0, 241)
    for y in (4.0, 10.0, 20.0):
        cd, cl = WAKE_MODELS[model](np.full_like(z, y), z)
        assert cd == pytest.approx(cd[::-1])
        assert cl == pytest.approx(-cl[::-1], abs=1.0e-12)
        assert cd[[0, -1]] == pytest.approx(1.2, abs=2.0e-02)
        assert cl[[0, -1]] == pytest.approx(0.0, abs=1.0e-02)
        assert np.abs(np.diff(cd)).max() < 0.06
        assert np.abs(np.diff(cl)).max() < 0.06


@pytest.mark.parametrize("model", list(WAKE_MODELS))
def test_lift_does_not_grow_with_the_distance(model):
    """The polynomial fits are not extrapolated."""
    z = np.linspace(-4.0, 4.0, 81)
    lift = [
        np.abs(WAKE_MODELS[model](np.full_like(z, y), z)[1]).max()
        for y in (2.0, 4.0, 10.0, 20.0, 30.0)
    ]
    assert np.all(np.diff(lift) <= 1.0e-12)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="model"):
        WakeDrag(D, ConstantWind(1.0), "unknown")
    with pytest.raises(ValueError):
        WakeDrag(0.0, ConstantWind(1.0))
    with pytest.raises(ValueError, match="bundle"):
        zeros = np.zeros(NS)
        WakeDrag(D, ConstantWind(1.0))(zeros, 0.0, zeros, zeros, zeros, zeros)
