import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from slenderpy.boundary_condition import BoundaryCondition
from slenderpy.components import (
    Bundle,
    Conductor,
    PointMasses,
    Spacer,
    SpacerEdge,
    Span,
)


def test_conductor_minimal():
    c = Conductor(mass=1.571)
    assert c.mass == 1.571
    assert c.diameter is None
    assert c.axial_stiffness is None
    assert c.ei_min is None
    assert c.ei_max is None
    assert c.beta_flexion is None
    assert c.thermal_expansion is None


def test_conductor_full():
    c = Conductor(
        mass=1.571,
        diameter=0.0234,
        axial_stiffness=3.653e07,
        ei_min=10.0,
        ei_max=2155.0,
        beta_flexion=0.03,
        thermal_expansion=2.3e-05,
    )
    assert c.diameter == 0.0234
    assert c.axial_stiffness == 3.653e07
    assert c.ei_min == 10.0
    assert c.ei_max == 2155.0
    assert c.beta_flexion == 0.03
    assert c.thermal_expansion == 2.3e-05


def test_conductor_is_frozen():
    c = Conductor(mass=1.571)
    with pytest.raises(FrozenInstanceError):
        c.mass = 2.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mass": 0.0},
        {"mass": -1.0},
        {"mass": 1.0, "diameter": 0.0},
        {"mass": 1.0, "axial_stiffness": -1.0},
        {"mass": 1.0, "ei_min": 0.0},
        {"mass": 1.0, "ei_max": -5.0},
        {"mass": 1.0, "beta_flexion": 0.0},
        {"mass": float("nan")},
        {"mass": float("inf")},
    ],
)
def test_conductor_rejects_non_positive(kwargs):
    with pytest.raises(ValueError):
        Conductor(**kwargs)


def test_conductor_rejects_ei_max_below_ei_min():
    with pytest.raises(ValueError):
        Conductor(mass=1.0, ei_min=100.0, ei_max=50.0)


def test_conductor_allows_ei_max_equal_ei_min():
    c = Conductor(mass=1.0, ei_min=100.0, ei_max=100.0)
    assert c.ei_min == c.ei_max == 100.0


def test_conductor_allows_negative_thermal_expansion():
    c = Conductor(mass=1.0, thermal_expansion=-1e-06)
    assert c.thermal_expansion == -1e-06


def test_span_minimal():
    s = Span(length=400.0, tension=30000.0)
    assert s.length == 400.0
    assert s.tension == 30000.0
    assert s.sld == 0.0
    assert s.boundary_conditions is None


def test_span_negative_sld_allowed():
    s = Span(length=400.0, tension=30000.0, sld=-5.0)
    assert s.sld == -5.0


def test_span_with_boundary_conditions():
    bc = BoundaryCondition(order=2)
    s = Span(length=400.0, tension=30000.0, boundary_conditions=bc)
    assert s.boundary_conditions is bc


def test_span_is_frozen():
    s = Span(length=400.0, tension=30000.0)
    with pytest.raises(FrozenInstanceError):
        s.length = 500.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"length": 0.0, "tension": 30000.0},
        {"length": -1.0, "tension": 30000.0},
        {"length": 400.0, "tension": 0.0},
        {"length": 400.0, "tension": -1.0},
        {"length": 400.0, "tension": 30000.0, "sld": float("inf")},
        {"length": 400.0, "tension": 30000.0, "sld": float("nan")},
        {"length": float("nan"), "tension": 30000.0},
        {"length": float("inf"), "tension": 30000.0},
    ],
)
def test_span_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        Span(**kwargs)


def test_reexported_from_package():
    from slenderpy import Conductor as PkgConductor
    from slenderpy import Span as PkgSpan

    assert PkgConductor is Conductor
    assert PkgSpan is Span


# --- point masses -------------------------------------------------------------


def test_point_masses_are_stored_as_tuples_of_floats():
    masses = PointMasses(positions=[1, 2.5], masses=np.array([3, 4]))
    assert masses.positions == (1.0, 2.5)
    assert masses.masses == (3.0, 4.0)
    with pytest.raises(FrozenInstanceError):
        masses.positions = (0.0,)


@pytest.mark.parametrize(
    "positions, masses",
    [
        ((1.0,), (1.0, 2.0)),
        ((-1.0,), (1.0,)),
        ((float("nan"),), (1.0,)),
        ((1.0,), (-1.0,)),
        ((1.0,), (float("inf"),)),
    ],
    ids=["lengths", "negative position", "nan position", "negative", "infinite"],
)
def test_point_masses_reject_invalid(positions, masses):
    with pytest.raises(ValueError):
        PointMasses(positions, masses)


def test_point_masses_on_a_node_go_to_that_node():
    x = np.linspace(0.0, 10.0, 11)
    lineic = PointMasses((3.0,), (2.0,)).lineic(x)
    expected = np.zeros(11)
    expected[3] = 2.0 / 1.0
    np.testing.assert_allclose(lineic, expected, atol=1e-15)


def test_point_masses_between_nodes_are_shared_by_distance():
    x = np.linspace(0.0, 10.0, 11)
    lineic = PointMasses((3.25,), (4.0,)).lineic(x)
    assert lineic[3] == pytest.approx(3.0)
    assert lineic[4] == pytest.approx(1.0)
    assert np.count_nonzero(lineic) == 2


@pytest.mark.parametrize("uniform", [True, False])
def test_point_masses_keep_their_total(uniform):
    """lineic times the half-cell of each node sums to the total mass."""
    x = np.linspace(0.0, 10.0, 11) if uniform else np.linspace(0.0, 1.0, 11) ** 2 * 10
    s = x if uniform else 1.1 * x + 0.05 * x**2
    masses = PointMasses((0.0, 0.3, 5.5, 9.99, 10.0), (1.0, 2.0, 3.0, 4.0, 5.0))
    cell = np.r_[s[1] - s[0], s[2:] - s[:-2], s[-1] - s[-2]] / 2.0
    assert np.sum(masses.lineic(x, s) * cell) == pytest.approx(15.0)


def test_point_masses_past_the_span_raise():
    with pytest.raises(ValueError, match="past the span end"):
        PointMasses((10.5,), (1.0,)).lineic(np.linspace(0.0, 10.0, 11))


def test_point_masses_reexported_from_package():
    import slenderpy

    assert slenderpy.PointMasses is PointMasses


# --- spacers and bundles ---------------------------------------------------


def _edge(**kwargs):
    return SpacerEdge(**({"i": 0, "j": 1, "k_n": 1.0, "k_b": 1.0} | kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [{"j": 0}, {"i": -1}, {"i": 0.5}]
    + [{name: -1.0} for name in ("k_n", "k_b", "c_n", "c_b", "j_n", "j_b", "mass")]
    + [{"k_n": math.nan}, {"rest": (0.4, math.inf)}, {"rest": (0.4,)}],
)
def test_invalid_spacer_edge_raises(kwargs):
    with pytest.raises(ValueError):
        _edge(**kwargs)


@pytest.mark.parametrize(
    "args",
    [
        (0.0, (_edge(),)),
        (10.0, ()),
        (10.0, (_edge(),), -0.1),
        (0.1, (_edge(),), 0.4),
        # a rotational stiffness needs two clamps
        (10.0, (_edge(j_b=1.0),)),
    ],
)
def test_invalid_spacer_raises(args):
    with pytest.raises(ValueError):
        Spacer(*args)


def test_bundle_checks_its_parts():
    conductor = Conductor(mass=1.0)
    span = Span(length=100.0, tension=1.0e04)
    offsets = ((0.0, 0.0), (0.4, 0.0))
    bundle = Bundle(
        conductor, [span, span], [[0, 0], [0.4, 0]], [Spacer(50, [_edge()])]
    )
    assert bundle.offsets == offsets
    assert hash(bundle) is not None
    for args in (
        (conductor, (), ()),
        (conductor, (span, span), offsets[:1]),
        (conductor, (span, Span(length=90.0, tension=1.0e04)), offsets),
        (conductor, (span, span), offsets, (Spacer(50.0, (_edge(j=2),)),)),
        (conductor, (span, span), offsets, (Spacer(100.0, (_edge(),)),)),
        (conductor, (span, span), ((0.0, 0.0), (math.nan, 0.0))),
    ):
        with pytest.raises(ValueError):
            Bundle(*args)
