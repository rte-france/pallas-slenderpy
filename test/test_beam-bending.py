import numpy as np
import pytest

import slenderpy.beam.bending as BD
from slenderpy.components import Conductor, Span

_EI = 1500.0
_EI_MIN = 100.0
_EI_MAX = 4000.0
_BETA = 1.0e-06
_TENSION = 30000.0

_SPAN = Span(length=400.0, tension=_TENSION)
_CONSTANT_CONDUCTOR = Conductor(mass=1.6, diameter=0.03, ei_max=_EI)
_VARYING_CONDUCTOR = Conductor(
    mass=1.6, diameter=0.03, ei_min=_EI_MIN, ei_max=_EI_MAX, beta_flexion=_BETA
)


def _varying_law():
    """The varying law as :func:`create` would build it from the fixtures."""
    return BD.VaryingBending(_EI_MIN, _EI_MAX, _BETA * _TENSION)


@pytest.mark.parametrize("model", [BD.BendingModel.CONSTANT, "constant"])
def test_create_selects_the_constant_model(model):
    """Check the factory accepts the enum member and its string value."""
    law = BD.create(_CONSTANT_CONDUCTOR, _SPAN, model)

    assert type(law) is BD.ConstantBending
    assert isinstance(law, BD.Bending)
    assert law.ei_linear == _EI


@pytest.mark.parametrize("model", [BD.BendingModel.VARYING, "varying"])
def test_create_selects_the_varying_model(model):
    """Check the factory accepts the enum member and its string value."""
    law = BD.create(_VARYING_CONDUCTOR, _SPAN, model)

    assert type(law) is BD.VaryingBending
    assert isinstance(law, BD.Bending)
    assert law.ei_linear == _EI_MIN


def test_create_derives_chi0_from_the_span_tension():
    """Check the reference curvature is ``beta_flexion * tension``."""
    law = BD.create(_VARYING_CONDUCTOR, _SPAN, BD.BendingModel.VARYING)

    assert law.chi0 == _BETA * _TENSION
    assert law.chi_bar == (1.0 - _EI_MIN / _EI_MAX) * _BETA * _TENSION


def test_create_ei_overrides_the_conductor_stiffness():
    """Check the constant model prefers an explicit ``ei`` over the conductor."""
    law = BD.create(_CONSTANT_CONDUCTOR, _SPAN, BD.BendingModel.CONSTANT, ei=42.0)

    assert law.ei_linear == 42.0


def test_create_rejects_ei_with_the_varying_model():
    """Check an ``ei`` that would be silently ignored is refused instead."""
    with pytest.raises(ValueError, match="constant model"):
        BD.create(_VARYING_CONDUCTOR, _SPAN, BD.BendingModel.VARYING, ei=42.0)


def test_create_rejects_a_constant_model_without_stiffness():
    """Check a conductor with no ``ei_max`` and no override is refused."""
    with pytest.raises(ValueError, match="constant model"):
        BD.create(Conductor(mass=1.6), _SPAN, BD.BendingModel.CONSTANT)


@pytest.mark.parametrize("missing", ["ei_min", "ei_max", "beta_flexion"])
def test_create_rejects_a_varying_model_with_a_missing_field(missing):
    """Check each field the varying model needs is checked for."""
    fields = {"ei_min": _EI_MIN, "ei_max": _EI_MAX, "beta_flexion": _BETA}
    fields[missing] = None

    with pytest.raises(ValueError, match="varying model"):
        BD.create(Conductor(mass=1.6, **fields), _SPAN, BD.BendingModel.VARYING)


def test_create_rejects_an_unknown_model():
    """Check an unsupported model name does not fall through to a default."""
    with pytest.raises(ValueError):
        BD.create(_CONSTANT_CONDUCTOR, _SPAN, "quadratic")


def test_base_class_is_abstract():
    """Check the base class cannot be used as a law on its own."""
    with pytest.raises(TypeError):
        BD.Bending(_EI)


def test_constant_moment_is_linear():
    """Check the constant law is exactly ``ei * curvature``."""
    curvature = np.linspace(-1.0, 1.0, 101)
    law = BD.ConstantBending(_EI)

    assert np.array_equal(law.moment(curvature), _EI * curvature)


def test_constant_tangent_is_the_stiffness_everywhere():
    """Check the constant tangent is an array of ``ei``, whatever the curvature."""
    curvature = np.linspace(-1.0, 1.0, 101)
    law = BD.ConstantBending(_EI)
    tangent = law.tangent(curvature)

    assert tangent.shape == curvature.shape
    assert np.all(tangent == _EI)


def test_constant_rejects_a_non_positive_stiffness():
    """Check a null or negative stiffness is refused at construction."""
    for ei in (0.0, -1.0):
        with pytest.raises(ValueError, match="ei must be"):
            BD.ConstantBending(ei)


def test_varying_rejects_equal_stiffnesses():
    """Check ``ei_min == ei_max`` is refused rather than yielding ``nan``.

    ``Conductor`` allows it, but it collapses ``chi_bar`` to zero, and the law
    then evaluates ``0 * (1 - exp(-0/0))`` at zero curvature. Zero curvature is
    not an edge case here: the second-derivative scheme leaves its first and
    last rows empty, so it happens at both ends on every single call.
    """
    with pytest.raises(ValueError, match="ei_min < ei_max"):
        BD.VaryingBending(_EI_MAX, _EI_MAX, _BETA * _TENSION)


@pytest.mark.parametrize("chi0", [0.0, -1.0e-03])
def test_varying_rejects_a_non_positive_reference_curvature(chi0):
    """Check a null or negative ``chi0`` is refused at construction."""
    with pytest.raises(ValueError, match="chi0 must be"):
        BD.VaryingBending(_EI_MIN, _EI_MAX, chi0)


def test_varying_moment_is_odd():
    """Check the moment is an odd function of the curvature, and zero at zero."""
    curvature = np.geomspace(1.0e-08, 10.0, 500)
    law = _varying_law()

    assert np.array_equal(law.moment(curvature), -law.moment(-curvature))
    assert law.moment(np.zeros(3)).tolist() == [0.0, 0.0, 0.0]


def test_varying_tangent_is_even():
    """Check the tangent is an even function, as the derivative of an odd law."""
    curvature = np.geomspace(1.0e-08, 10.0, 500)
    law = _varying_law()

    assert np.array_equal(law.tangent(curvature), law.tangent(-curvature))


def test_varying_tangent_limits():
    """Check the tangent runs from ``ei_max`` at rest down to ``ei_min``."""
    law = _varying_law()

    assert law.tangent(np.zeros(1))[0] == _EI_MAX
    assert law.tangent(np.array([1.0e04 * law.chi_bar]))[0] == pytest.approx(_EI_MIN)


def test_varying_moment_slope_at_rest():
    """Check the moment leaves the origin with the slope ``ei_max``."""
    law = _varying_law()
    curvature = 1.0e-04 * law.chi_bar

    assert law.moment(np.array([curvature]))[0] == pytest.approx(
        _EI_MAX * curvature, rel=1.0e-03
    )


def test_varying_moment_asymptote():
    """Check the softened branch is ``ei_min * c + ei_max * chi_bar``."""
    law = _varying_law()
    curvature = np.array([1.0e03, 1.0e04]) * law.chi_bar

    expected = _EI_MIN * curvature + _EI_MAX * law.chi_bar

    assert np.allclose(law.moment(curvature), expected, rtol=1.0e-12, atol=0.0)


def test_varying_tangent_against_finite_differences():
    """Check the tangent is the derivative of the moment it is paired with.

    The comparison is limited by the rounding of the difference quotient, about
    ``eps * max|M| / h`` relative to the tangent; a wrong derivative would miss
    by orders of magnitude more.
    """
    curvature = np.linspace(-1.0, 1.0, 2001)
    law = _varying_law()
    h = 1.0e-09

    numerical = (law.moment(curvature + h) - law.moment(curvature - h)) / (2.0 * h)

    assert np.allclose(numerical, law.tangent(curvature), rtol=1.0e-06, atol=0.0)


@pytest.mark.parametrize(
    "law, expected",
    [
        (BD.ConstantBending(_EI), _EI),
        (BD.VaryingBending(_EI_MIN, _EI_MAX, _BETA * _TENSION), _EI_MIN),
    ],
)
def test_ei_linear_is_the_stiffness_of_the_linear_part(law, expected):
    """Check the stiffness the ``D4`` term is assembled with."""
    assert law.ei_linear == expected


def test_branch_given_explicitly_matches_the_default():
    """update_eta and dynamic_tangent on the law's own branch are the law."""
    law = _varying_law()
    rng = np.random.default_rng(0)
    eta_old = rng.uniform(-1.0, 1.0, 200)
    dchi = rng.normal(scale=law.chi0, size=200)
    branch = law.branch(eta_old, dchi)
    eta = law.update_eta(eta_old, dchi)
    assert set(np.unique(branch)) <= {-2.0, 0.0, 2.0}
    assert law.update_eta(eta_old, dchi, branch) == pytest.approx(eta, rel=1e-15)
    assert law.dynamic_tangent(eta, dchi, branch) == pytest.approx(
        law.dynamic_tangent(eta, dchi), rel=1e-15
    )


def test_constant_law_has_a_single_branch():
    law = BD.ConstantBending(10.0)
    assert np.all(law.branch(np.zeros(5), np.linspace(-1.0, 1.0, 5)) == 0.0)


# bilinear law, the n -> inf limit of the Bouc-Wen one

_CHI0 = 0.03


def _bilinear_law():
    return BD.BilinearBending(_EI_MIN, _EI_MAX, _CHI0)


def _solve_hyst(curvature, law, m0=0.0):
    """Bending moment and ``eta`` along a curvature history, through the law.

    Steps ``eta`` with ``update_eta`` and reads the moment off
    ``dynamic_moment``, as a time-domain solver does; both laws are
    rate-independent, so no time vector is needed.
    """
    moment = np.zeros_like(curvature)
    eta = np.zeros_like(curvature)
    eta[0] = law.initial_eta(m0, curvature[0])
    moment[0] = law.dynamic_moment(curvature[0], eta[0])
    for i in range(len(curvature) - 1):
        eta[i + 1] = law.update_eta(eta[i], curvature[i + 1] - curvature[i])
        moment[i + 1] = law.dynamic_moment(curvature[i + 1], eta[i + 1])
    return moment, eta


@pytest.mark.parametrize("model", [BD.BendingModel.BILINEAR, "bilinear"])
def test_create_selects_the_bilinear_model(model):
    """Check the factory accepts the enum member and its string value."""
    law = BD.create(_VARYING_CONDUCTOR, _SPAN, model)

    assert type(law) is BD.BilinearBending
    assert law.ei_min == _EI_MIN
    assert law.ei_max == _EI_MAX
    assert law.chi0 == _BETA * _TENSION


def test_create_rejects_ei_with_the_bilinear_model():
    with pytest.raises(ValueError, match="only applies to the constant model"):
        BD.create(_VARYING_CONDUCTOR, _SPAN, BD.BendingModel.BILINEAR, ei=42.0)


def test_create_rejects_a_bilinear_model_without_beta_flexion():
    conductor = Conductor(mass=1.6, ei_min=_EI_MIN, ei_max=_EI_MAX)
    with pytest.raises(ValueError, match="bilinear model"):
        BD.create(conductor, _SPAN, BD.BendingModel.BILINEAR)


def test_bilinear_linear_part_is_the_soft_stiffness():
    law = _bilinear_law()
    assert law.ei_linear == _EI_MIN
    assert law.hysteretic is True


def test_bilinear_moment_is_the_stiff_slope_below_chi0():
    curvature = np.array([0.0, 0.25 * _CHI0, 0.5 * _CHI0, _CHI0])
    assert np.allclose(_bilinear_law().moment(curvature), _EI_MAX * curvature)


def test_bilinear_moment_is_continuous_at_chi0():
    law = _bilinear_law()
    eps = 1e-9
    below = law.moment(np.array([_CHI0 - eps]))
    above = law.moment(np.array([_CHI0 + eps]))
    assert np.allclose(below, above, atol=_EI_MAX * eps)


def test_bilinear_moment_follows_the_soft_slope_above_chi0():
    curvature = np.array([2.0 * _CHI0, 5.0 * _CHI0])
    expected = _EI_MAX * _CHI0 + _EI_MIN * (curvature - _CHI0)
    assert np.allclose(_bilinear_law().moment(curvature), expected)


def test_bilinear_moment_is_odd():
    law = _bilinear_law()
    curvature = np.array([0.3 * _CHI0, _CHI0, 4.0 * _CHI0])
    assert np.allclose(law.moment(-curvature), -law.moment(curvature))


def test_bilinear_tangent_switches_from_stiff_to_soft_at_chi0():
    curvature = np.array([-4.0, -0.5, 0.0, 0.5, 4.0]) * _CHI0
    expected = np.array([_EI_MIN, _EI_MAX, _EI_MAX, _EI_MAX, _EI_MIN])
    assert np.allclose(_bilinear_law().tangent(curvature), expected)


def test_bilinear_envelope_and_dynamic_path_agree_under_monotonic_loading():
    law = _bilinear_law()
    dchi = 0.1 * _CHI0
    eta = np.zeros(1)
    curvature = np.zeros(1)
    for _ in range(30):
        curvature = curvature + dchi
        eta = law.update_eta(eta, np.full(1, dchi))
        assert np.allclose(law.dynamic_moment(curvature, eta), law.moment(curvature))


def test_bilinear_eta_stays_bounded_by_one_over_a_huge_step():
    eta = _bilinear_law().update_eta(
        np.zeros(3), np.array([1e3 * _CHI0, -1e3 * _CHI0, 0.0])
    )
    assert np.all(np.abs(eta) <= 1.0)


def test_bilinear_dynamic_tangent_is_soft_once_the_hysteresis_saturates():
    law = _bilinear_law()
    dchi = np.array([_CHI0, -_CHI0])
    eta = law.update_eta(np.array([1.0, -1.0]), dchi)
    assert np.allclose(law.dynamic_tangent(eta, dchi), _EI_MIN)


def test_bilinear_dynamic_tangent_is_stiff_again_right_after_a_reversal():
    law = _bilinear_law()
    dchi = np.array([-0.5 * _CHI0, 0.5 * _CHI0])
    eta = law.update_eta(np.array([1.0, -1.0]), dchi)
    assert np.allclose(law.dynamic_tangent(eta, dchi), _EI_MAX)


def test_bilinear_reversal_spans_a_stiff_range_of_twice_chi0():
    eta = _bilinear_law().update_eta(np.array([1.0]), np.full(1, -2.0 * _CHI0))
    assert np.allclose(eta, -1.0)


def test_bilinear_initial_eta_inverts_dynamic_moment():
    law = _bilinear_law()
    curvature = np.array([-2.0 * _CHI0, 0.0, 0.4 * _CHI0])
    eta = np.array([-1.0, 0.0, 0.4])
    moment = law.dynamic_moment(curvature, eta)
    assert np.allclose(law.initial_eta(moment, curvature), eta)


def test_bilinear_initial_eta_is_clipped_to_the_saturated_branch():
    huge = np.array([1e6 * _EI_MAX * _CHI0])
    assert np.allclose(_bilinear_law().initial_eta(huge, np.zeros(1)), 1.0)


def test_bilinear_moment_and_tangent_keep_the_shape_of_the_curvature():
    law = _bilinear_law()
    curvature = np.zeros((4, 3))
    assert law.moment(curvature).shape == curvature.shape
    assert law.tangent(curvature).shape == curvature.shape


@pytest.mark.parametrize(
    "ei_min, ei_max", [(_EI_MAX, _EI_MIN), (0.0, _EI_MAX)], ids=["unordered", "null"]
)
def test_bilinear_rejects_bad_stiffnesses(ei_min, ei_max):
    with pytest.raises(ValueError, match="ei_min < ei_max"):
        BD.BilinearBending(ei_min, ei_max, _CHI0)


def test_bilinear_rejects_a_non_positive_chi0():
    with pytest.raises(ValueError, match="chi0 must be > 0"):
        BD.BilinearBending(_EI_MIN, _EI_MAX, 0.0)


def test_bilinear_branch_given_explicitly_matches_the_default():
    """update_eta and dynamic_tangent on the law's own branch are the law."""
    law = _bilinear_law()
    rng = np.random.default_rng(0)
    eta_old = rng.uniform(-1.0, 1.0, 200)
    dchi = rng.normal(scale=law.chi0, size=200)
    branch = law.branch(eta_old, dchi)
    eta = law.update_eta(eta_old, dchi)
    assert set(np.unique(branch)) <= {-1.0, 0.0, 1.0}
    assert law.update_eta(eta_old, dchi, branch) == pytest.approx(eta, rel=1e-15)
    assert law.dynamic_tangent(eta, dchi, branch) == pytest.approx(
        law.dynamic_tangent(eta, dchi), rel=1e-15
    )


@pytest.fixture(params=["varying", "bilinear"])
def hysteretic_law(request):
    return BD.create(_VARYING_CONDUCTOR, _SPAN, request.param)


def test_hysteresis_history_starts_from_the_given_moment(hysteretic_law):
    curvature = np.linspace(0.0, 3.0 * hysteretic_law.chi0, 51)
    m0 = 0.25 * hysteretic_law.plateau
    moment, eta = _solve_hyst(curvature, hysteretic_law, m0=m0)
    assert moment.shape == eta.shape == curvature.shape
    assert moment[0] == pytest.approx(m0)


def test_hysteresis_history_keeps_eta_bounded_by_one(hysteretic_law):
    curvature = 20.0 * hysteretic_law.chi0 * np.sin(np.linspace(0.0, 6.0 * np.pi, 301))
    _, eta = _solve_hyst(curvature, hysteretic_law)
    assert np.all(np.abs(eta) <= 1.0 + 1e-12)


def test_hysteresis_history_is_periodic_once_the_first_cycle_is_done(hysteretic_law):
    per_cycle = 200
    k = np.arange(3 * per_cycle + 1)
    curvature = 5.0 * hysteretic_law.chi0 * np.sin(2.0 * np.pi * k / per_cycle)
    moment, _ = _solve_hyst(curvature, hysteretic_law)
    assert np.allclose(moment[per_cycle : 2 * per_cycle + 1], moment[2 * per_cycle :])


def test_bilinear_history_follows_the_envelope_under_monotonic_loading():
    law = _bilinear_law()
    curvature = np.linspace(0.0, 3.0 * _CHI0, 201)
    moment, _ = _solve_hyst(curvature, law)
    assert np.allclose(moment, law.moment(curvature))


def test_varying_history_follows_the_bouc_wen_closed_form_under_monotonic_loading():
    law = _varying_law()
    curvature = np.linspace(0.0, 2.0 * law.chi0, 401)
    # exact solution of the Bouc-Wen ODE loaded monotonically from rest
    expected = law.ei_min * curvature + law.plateau * (
        1.0 - np.exp(-curvature / law.chi0)
    )
    moment, _ = _solve_hyst(curvature, law)
    assert np.allclose(moment, expected, rtol=1e-2)
