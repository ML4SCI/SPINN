"""Geometry selection validation in build_trap (supported vs. unsupported)."""

import math

import pytest

from spinn.config import Config, apply_overrides
from spinn.geometry.four_rod import FourRodTrap, build_trap


def test_build_trap_circular_four_rod():
    config = Config()
    config.experiment.geometry = "circular_four_rod"
    trap = build_trap(config)
    assert isinstance(trap, FourRodTrap)
    assert trap.center_perturb == (0.0, 0.0, 0.0, 0.0)
    assert trap.radius_perturb == (0.0, 0.0, 0.0, 0.0)
    electrodes = trap.electrodes()
    assert len(electrodes) == 4
    expected_d = config.experiment.r0 * (1.0 + config.experiment.rod_radius)
    expected_r = config.experiment.r0 * config.experiment.rod_radius
    for e in electrodes:
        assert math.isclose(math.hypot(e.cx, e.cy), expected_d)
        assert math.isclose(e.radius, expected_r)


def test_build_trap_perturbed_four_rod():
    config = Config()
    config.experiment.geometry = "perturbed_four_rod"
    trap = build_trap(config)
    assert trap.center_perturb == (0.06, -0.04, 0.03, -0.05)
    assert trap.radius_perturb == (0.05, -0.03, 0.04, -0.02)
    radii = {e.radius for e in trap.electrodes()}
    assert len(radii) == 4


def test_build_trap_hyperbolic_raises_not_implemented():
    config = Config()
    config.experiment.geometry = "hyperbolic"
    with pytest.raises(NotImplementedError, match="hyperbolic"):
        build_trap(config)


@pytest.mark.parametrize("geometry", ["", "circular", "unknown", "CIRCULAR_FOUR_ROD"])
def test_build_trap_unknown_geometry_raises_value_error(geometry):
    config = Config()
    config.experiment.geometry = geometry
    with pytest.raises(ValueError, match="unknown trap geometry"):
        build_trap(config)


def test_geometry_override_flows_to_build_trap():
    perturbed = apply_overrides(Config(), ["experiment.geometry=perturbed_four_rod"])
    assert build_trap(perturbed).center_perturb != (0.0, 0.0, 0.0, 0.0)

    invalid = apply_overrides(Config(), ["experiment.geometry=invalid_shape"])
    with pytest.raises(ValueError, match="unknown trap geometry"):
        build_trap(invalid)
