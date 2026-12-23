# Numerical Mathematics

Python implementations of Broyden’s trust-region method, Gauss–Seidel iteration, natural cubic splines, Bairstow’s method, and in-place sorting utilities.

![Residual convergence for Broyden and Gauss–Seidel](docs/figures/convergence.png)

## Quick start

Requires Python 3.10 or later. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Regenerate the convergence and interpolation figures:

```sh
python -m examples.demonstrations
```

## Methods and examples

- [Nonlinear systems](docs/nonlinear-systems.md) — Broyden solver, Jacobian approximation, and transport example.
- [Numerical utilities](docs/numerical-utilities.md) — sorting, Gauss–Seidel, cubic spline interpolation, and polynomial roots.
- [Interpolation plot](docs/figures/interpolation.png) · [Transport heatmap](docs/figures/transport.png)

## Repository layout

- [`numerical_math/`](numerical_math/) — numerical algorithms.
- [`examples/`](examples/) — reproducible demonstrations.
- [`tests/`](tests/) — numerical tests.
- [`docs/`](docs/) — mathematical derivations and figures.

The original `utilities/` and `Nonlinear systems/` entry points remain available for compatibility.
