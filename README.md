# Numerical Mathematics

Educational implementations of classical numerical methods in Python, for coursework and scientific computing.

## Quick start

Python 3.10+ is recommended. From the repository root, install the dependencies:

```sh
python -m pip install numpy matplotlib seaborn
```

Run the included transport demonstration:

```sh
python "Nonlinear systems/Broyden-TrustRegion.py"
```

## Methods

| Topic | Description | Source |
| --- | --- | --- |
| [Nonlinear systems](Nonlinear%20systems/README.md) | Broyden’s rank-one Jacobian update, trust-region step scaling, finite-difference Jacobian and LU factorization | [Broyden-TrustRegion.py](Nonlinear%20systems/Broyden-TrustRegion.py) |
| [Numerical utilities](utilities/README.md) | Sorting, Gauss–Seidel, natural cubic splines and Bairstow’s method | [Utilities.py](utilities/Utilities.py) |

The linked READMEs document the actual function signatures, usage examples, mathematical formulations and known numerical limitations.
