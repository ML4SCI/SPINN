"""eta_fit recovers eta=1 on a perfect normalized quadrupole, and the FD solver
recovers a clean, grid-convergent quadrupole on the circular four-rod trap."""

import numpy as np

from spinn.config import Config
from spinn.geometry.export_fem import reference_geometry
from spinn.geometry.four_rod import build_trap
from spinn.physics.eta import eta_fit, harmonic_purity
from spinn.physics.fem_reference import fem_eta


def test_eta_fit_perfect_quadrupole():
    r0, V0 = 1.0, 1.0
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.25, 0.25, size=(3000, 2))
    v = (V0 / (2 * r0**2)) * (pts[:, 0] ** 2 - pts[:, 1] ** 2)
    fit = eta_fit(pts, v, r0, V0, radius=0.25)
    assert abs(fit["eta_fit"] - 1.0) < 1e-6
    assert fit["fit_r2"] > 0.999
    purity = harmonic_purity(pts, v, radius=0.25)
    assert purity["purity_c2"] > 0.999


def test_fd_solver_recovers_clean_quadrupole():
    config = Config()
    trap = build_trap(config)
    geom = reference_geometry(trap)
    res = fem_eta(geom, r0=1.0, V0=1.0, grid=160, center_radius=0.25)
    # circular-rod field near center is a near-pure quadrupole
    assert res["fem_fit_r2"] > 0.999
    assert res["fem_purity_c2"] > 0.95
    assert res["eta_fem"] > 0.0  # positive curvature toward the +V0/2 axis


def test_mixed_harmonics_preserve_purity_across_coordinate_units():
    theta = np.arange(64) * (2 * np.pi / 64)
    z = np.concatenate([r * np.exp(1j * theta) for r in (0.1, 0.3, 0.5, 0.7)])
    points = np.column_stack((z.real, z.imag))
    # Include a constant offset and both angular components of the sixth order.
    potential = 2 + (z**2 + (0.06 + 0.08j) * z**6).real
    radius = 0.8
    expected = 1 / (1 + 0.1 * radius**4)

    for scale in (1, 10, 1e-3, 1e3):
        result = harmonic_purity(points * scale, potential, radius=radius * scale)
        np.testing.assert_allclose(result["purity_c2"], expected, rtol=1e-11)
        np.testing.assert_allclose(result["c2"] * scale**2, 1, rtol=1e-11)
        np.testing.assert_allclose(result["amplitudes"][6] * scale**6, 0.1, rtol=1e-11)


def test_harmonic_purity_requires_positive_finite_radius():
    for radius in (0, -1, np.inf, np.nan):
        with np.testing.assert_raises_regex(ValueError, "positive and finite"):
            harmonic_purity(np.zeros((1, 2)), np.zeros(1), radius=radius)


def test_zero_field_has_zero_purity():
    points = np.random.default_rng(42).uniform(-0.25, 0.25, (64, 2))
    result = harmonic_purity(points, np.zeros(len(points)), radius=0.5)
    assert result["purity_c2"] == 0.0
    assert result["amplitudes"] == {2: 0.0, 4: 0.0, 6: 0.0}
