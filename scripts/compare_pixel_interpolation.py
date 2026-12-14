"""Matched CPU runs on the unit-disk Dirichlet problem V=(x²-y²)/2."""

from __future__ import annotations

import argparse
import math

import torch

from spinn.models.backends import PixelBackend
from spinn.physics.laplace import cartesian_laplacian


def potential(points: torch.Tensor) -> torch.Tensor:
    return 0.5 * (points[:, :1].square() - points[:, 1:].square())


def sample_disk(count: int) -> torch.Tensor:
    angle = 2 * math.pi * torch.rand(count, 1)
    return torch.rand(count, 1).sqrt() * torch.cat([angle.cos(), angle.sin()], dim=1)


def compare(seed: int, steps: int):
    torch.manual_seed(seed)
    boundary_angles = torch.arange(64) * (2 * math.pi / 64)
    boundary = torch.stack([boundary_angles.cos(), boundary_angles.sin()], dim=1)
    targets = potential(boundary)
    interior = sample_disk(256)
    held_out = sample_disk(1024)
    settings = dict(outer_radius=1.0, grid_resolution=8, num_grids=4)
    initial = PixelBackend(**settings).state_dict()
    for kernel in ("cosine", "quintic"):
        model = PixelBackend(**settings, interpolation=kernel)
        model.load_state_dict(initial)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        for _ in range(steps):
            z = interior.detach().requires_grad_()
            residual = cartesian_laplacian(model(z), z)
            loss = residual.square().mean() + 100 * (model(boundary) - targets).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        z = held_out.detach().requires_grad_()
        prediction = model(z)
        grad = torch.autograd.grad(prediction.sum(), z, retain_graph=True)[0]
        grad_error = grad - z * z.new_tensor([1.0, -1.0])
        metrics = (
            (prediction - potential(z)).square().mean().sqrt(),
            grad_error.square().sum(dim=1).mean().sqrt(),
            cartesian_laplacian(prediction, z).square().mean().sqrt(),
            (model(boundary) - targets).square().mean().sqrt(),
        )
        print(seed, kernel, *(f"{x.item():.6g}" for x in metrics), sep=",", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    print("seed,kernel,potential_rmse,field_rms_error,laplacian_rms,boundary_rmse")
    for seed in args.seeds:
        compare(seed, args.steps)
