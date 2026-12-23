from __future__ import annotations

import numpy as np
import torch


def eta_autograd(backend, r0: float, V0: float, *, device="cpu", dtype=torch.float32) -> float:
    x = torch.zeros(1, 2, device=device, dtype=dtype, requires_grad=True)
    v = backend(x)
    grad = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    d2vdx2 = torch.autograd.grad(grad[:, 0], x, torch.ones_like(grad[:, 0]), create_graph=False)[0][:, 0]
    return float((r0**2 / V0) * d2vdx2.item())


def eta_fit(
    points: np.ndarray,
    potential: np.ndarray,
    r0: float,
    V0: float,
    radius: float | None = None,
) -> dict:
    """Quadratic-fit eta on a center disk. Returns eta plus fit diagnostics."""
    points = np.asarray(points, dtype=float)
    potential = np.asarray(potential, dtype=float).reshape(-1)
    if radius is not None:
        keep = np.hypot(points[:, 0], points[:, 1]) <= radius
        points, potential = points[keep], potential[keep]
    # 5 quadratic coefficients => need >= 6 points; use a small margin for stability.
    if len(points) < 8:
        raise ValueError("at least 8 near-center samples are required for eta_fit")
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack([x**2 - y**2, x * y, x, y, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(design, potential, rcond=None)
    a, b, c, d, e = coef
    predicted = design @ coef
    rss = float(np.sum((predicted - potential) ** 2))
    tss = float(np.sum((potential - potential.mean()) ** 2)) or 1.0
    return {
        "eta_fit": float(2.0 * a * r0**2 / V0),
        "a_quadrupole": float(a),
        "b_xy": float(b),
        "fit_rmse": float(np.sqrt(np.mean((predicted - potential) ** 2))),
        "fit_r2": float(1.0 - rss / tss),
        "n_points": int(len(points)),
    }


def harmonic_purity(
    points: np.ndarray,
    potential: np.ndarray,
    radius: float,
    max_order: int = 6,
) -> dict:
    """Fit even cylindrical harmonics within a positive reference radius R.

    The basis uses (r/R)**m so fitted magnitudes are potential amplitudes
    at R. Purity is |c2| R**2 / sum_m |c_m| R**m, excluding the constant.
    The returned amplitudes and c2 retain their original coefficient units.
    """
    radius = float(radius)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    points = np.asarray(points, dtype=float)
    potential = np.asarray(potential, dtype=float).reshape(-1)
    keep = np.hypot(points[:, 0], points[:, 1]) <= radius
    points, potential = points[keep], potential[keep]
    r = np.hypot(points[:, 0], points[:, 1]) / radius
    theta = np.arctan2(points[:, 1], points[:, 0])
    orders = range(2, max_order + 1, 2)
    cols = [np.ones_like(r)]
    for m in orders:
        cols.append(r**m * np.cos(m * theta))
        cols.append(r**m * np.sin(m * theta))
    design = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(design, potential, rcond=None)
    at_radius = {
        m: float(np.hypot(a, b))
        for m, (a, b) in zip(orders, coef[1:].reshape(-1, 2))
    }
    amps = {m: value / radius**m for m, value in at_radius.items()}
    total = sum(at_radius.values()) or 1.0
    return {
        "amplitudes": amps,
        "c2": amps.get(2, 0.0),
        "purity_c2": float(at_radius.get(2, 0.0) / total),
    }


def eta_from_backend_on_grid(
    backend,
    center_grid: np.ndarray,
    r0: float,
    V0: float,
    radius: float,
    *,
    device="cpu",
    dtype=torch.float32,
) -> dict:
    """Convenience: evaluate the backend on a center grid and return all etas."""
    with torch.no_grad():
        x = torch.as_tensor(center_grid, device=device, dtype=dtype)
        v = backend(x).cpu().numpy().reshape(-1)
    fit = eta_fit(center_grid, v, r0, V0, radius=radius)
    purity = harmonic_purity(center_grid, v, radius=radius)
    auto = eta_autograd(backend, r0, V0, device=device, dtype=dtype)
    return {"eta_autograd": auto, **fit, **{"purity_c2": purity["purity_c2"], "c2": purity["c2"]}}
