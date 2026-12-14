"""Check PIXEL interpolation and its derivatives used by the Laplace loss."""

import pytest
import torch

from spinn.config import apply_overrides, load_config
from spinn.models.backends import PixelBackend, build_backend
from spinn.physics.laplace import cartesian_laplacian


def test_pixel_default_is_cosine_and_checkpoint_compatible():
    config = load_config("fixed_pixel.yaml")
    default = build_backend(config)
    assert default.interpolation == "cosine"
    quintic = build_backend(apply_overrides(config, ["physics_backend.pixel_interpolation=quintic"]))
    assert quintic.interpolation == "quintic"
    quintic.load_state_dict(default.state_dict(), strict=True)


def test_pixel_rejects_unknown_interpolation():
    with pytest.raises(ValueError, match="linear"):
        PixelBackend(outer_radius=1, interpolation="linear")


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("kernel", ["cosine", "quintic"])
def test_pixel_cell_boundary(axis, kernel):
    # Resolution 4 maps [-1, 1] to [0, 2]. Use a unit ramp across the
    # interior seam at zero, constant in the other direction.
    model = PixelBackend(
        outer_radius=1, grid_resolution=4, num_grids=1, feature_dim=1, interpolation=kernel
    ).double()
    with torch.no_grad():
        ramp = torch.arange(4).expand(4, 4)
        model.feature_grids[0, 0].copy_(ramp if axis == 0 else ramp.T)
    eps = 1e-7
    points = torch.full((6, 2), 0.2, dtype=torch.float64)
    points[:, axis] = torch.tensor([-1, -0.75, -eps, 0, eps, 1], dtype=points.dtype)
    points.requires_grad_()
    values = model.features(points)
    slope = torch.autograd.grad(values.sum(), points, create_graph=True)[0][:, axis]
    curvature = torch.autograd.grad(slope.sum(), points)[0][:, axis]

    torch.testing.assert_close(values[[0, 3, 5], 0], points.new_tensor([0, 1, 2]))
    expected = (1 - 2**-0.5) / 2 if kernel == "cosine" else 0.103515625
    assert values[1, 0].item() == pytest.approx(expected)
    assert slope[2:5].abs().max().item() < 1e-6
    if kernel == "quintic":
        assert curvature[2:5].abs().max().item() < 1e-5
    else:
        assert (curvature[4] - curvature[2]).item() == pytest.approx(torch.pi**2)


def test_quintic_laplacian_backpropagates_to_grids_and_decoder():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = PixelBackend(outer_radius=1, num_grids=3, interpolation="quintic").double()
    points = torch.tensor([[0.13, -0.45], [-0.32, 0.67]], dtype=torch.float64, requires_grad=True)
    loss = cartesian_laplacian(model(points), points).square().mean()
    loss.backward()
    for parameter in (model.feature_grids, model.decoder.net[0].weight):
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0
