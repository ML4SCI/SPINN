# Comparing PIXEL interpolation kernels

PIXEL uses cosine interpolation by default. Its first derivative vanishes at
cell boundaries, but its second derivative can jump there. The Laplace loss
uses that second derivative. To try a kernel with continuous second derivatives,
set this option in the existing configuration:

```yaml
physics_backend:
  type: pixel
  pixel_interpolation: quintic
```

The quintic weight is $6t^5-15t^4+10t^3$ for a local cell coordinate
$t$ in $[0,1]$. Its first and second derivatives vanish at both endpoints.
The grid layout and decoder are unchanged. Both variants have the same
state dictionary keys. Keep the interpolation setting with the checkpoint
because changing the kernel at inference time changes the predicted field.

## Reproduce the comparison

Use a checkout named `spinn` (lowercase, as in the package imports). From its
parent directory, with PyTorch, NumPy and PyYAML installed, run:

```sh
python -m spinn.scripts.compare_pixel_interpolation --steps 200 --seeds 0 1 2
```

The test problem is a unit disk with harmonic potential $V=(x^2-y^2)/2$.
Only the boundary values and the zero-Laplacian constraint are used for
training. Each pair starts with identical weights and uses the same 256
interior points and 64 boundary points. We use four 8×8 grids, the default
decoder, and 200 full-batch Adam updates at a learning rate of 0.002. The
boundary mean squared error has weight 100 and the residual has weight 1.

For each seed the script samples 1,024 separate interior points uniformly
by area and reports potential RMSE, RMS Euclidean error of the electric
field against $(-x,y)$, and RMS Laplacian. Boundary RMSE uses the training
boundary points. The script prints one CSV row per seed and kernel.

Mean of the per-seed metrics for seeds 0, 1 and 2 on CPU with PyTorch 2.8.0:

| Kernel | Potential RMSE | Field RMS error | Laplacian RMS | Boundary RMSE |
| --- | ---: | ---: | ---: | ---: |
| Cosine | 0.029798 | 0.185717 | 3.019650 | 0.026030 |
| Quintic | 0.006697 | 0.029245 | 0.481617 | 0.002072 |

Quintic had lower errors for all three seeds here. This small fixed-domain
experiment does not measure performance on the four-rod geometry, accuracy
of shape derivatives, or convergence over longer training runs.
