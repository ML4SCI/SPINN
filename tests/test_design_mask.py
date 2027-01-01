from __future__ import annotations

import numpy as np
import pytest

from spinn.geometry.four_rod import FourRodTrap
from spinn.geometry.masks import design_mask_np


@pytest.mark.parametrize(
    "trap",
    [
        FourRodTrap(),
        FourRodTrap(
            center_perturb=(0.03, -0.02, 0.02, -0.03),
            radius_perturb=(0.05, -0.03, 0.04, -0.02),
        ),
    ],
    ids=["circular", "perturbed"],
)
def test_mask_is_one_on_every_rod_surface(trap):
    """The collar follows each rod's own surface, whatever its radius."""
    theta = np.linspace(0.0, 2.0 * np.pi, 721)
    for rod in trap.electrodes():
        surface = np.stack(
            [rod.cx + rod.radius * np.cos(theta), rod.cy + rod.radius * np.sin(theta)],
            axis=1,
        )
        # Keep clear of the center and enclosure anchors, which pull the mask to 0.
        r = np.hypot(surface[:, 0], surface[:, 1])
        released = (r > 0.85 * trap.r0) & (r < trap.outer_radius - 0.5 * trap.r0)
        assert released.any()
        mask = design_mask_np(surface[released], trap)
        np.testing.assert_allclose(mask, 1.0, atol=1e-9, err_msg=rod.name)
