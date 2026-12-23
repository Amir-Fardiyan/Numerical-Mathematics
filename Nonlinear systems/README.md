# Broyden Trust-Region Solver

## Abstract

This repository provides a concise implementation of a Broyden (rank‑1) quasi‑Newton method embedded in a trust‑region framework for solving square nonlinear systems $`F:\mathbb{R}^n \to \mathbb{R}^n`$ with $`F(x^*)=0`$. The solver uses NumPy; the bundled transport demonstration also uses Matplotlib and Seaborn. The implementation is intended for research and coursework.

## Contents

* `broyden_trust_region(func, grad, x0, epsilon=1e-12, rho=0.1, c=0.5, max_iter=100)` — core solver
* `calculate_jacobian(func, x, delta=1e-5)` — centered finite‑difference Jacobian (optional helper)
* Linear algebra utilities used by the solver:
  * `lu_decomposition(A)` — dense LU factorization (no pivoting)
  * `solve_lu(L, U, b)` — forward/backward substitution
* `calculate_norm(vector, order=2)` — $`\ell_1`$ and $`\ell_2`$ norms

## Requirements and Installation

- Python 3.10+ recommended
- NumPy, Matplotlib and Seaborn

```sh
python -m pip install numpy matplotlib seaborn
```

## Mathematical formulation

We seek $`x \in \mathbb{R}^n`$ such that # Broyden Trust-Region Solver

## Abstract

This repository provides a concise implementation of a Broyden (rank‑1) quasi‑Newton method embedded in a trust‑region framework for solving square nonlinear systems $`F:\mathbb{R}^n \to \mathbb{R}^n`$ with $`F(x^*)=0`$. The solver uses NumPy; the bundled transport demonstration also uses Matplotlib and Seaborn. The implementation is intended for research and coursework.

## Contents

* `broyden_trust_region(func, grad, x0, epsilon=1e-12, rho=0.1, c=0.5, max_iter=100)` — core solver
* `calculate_jacobian(func, x, delta=1e-5)` — centered finite‑difference Jacobian (optional helper)
* Linear algebra utilities used by the solver:
  * `lu_decomposition(A)` — dense LU factorization (no pivoting)
  * `solve_lu(L, U, b)` — forward/backward substitution
* `calculate_norm(vector, order=2)` — $`\ell_1`$ and $`\ell_2`$ norms

## Requirements and Installation

- Python 3.10+ recommended
- NumPy, Matplotlib and Seaborn

```sh
python -m pip install numpy matplotlib seaborn
```

## Mathematical formulation

We seek $`x \in \mathbb{R}^n`$ F(x)=0`$. At iterate $`x_k`$, the method maintains a Jacobian approximation $`B_k \approx J_F(x_k)`$ and solves the local linear model:

```math
B_k d_k=-F(x_k).
```

The initial radius is $`\Delta_0=c\Vert F(x_0)\Vert_2`$. The trial step is scaled when the direction exceeds that radius:

```math
p_k=d_k\min\!\left(1,\frac{\Delta_k}{\Vert d_k\Vert_2}\right),\qquad d_k\ne0.
```

A zero direction is left unchanged. For the trial point $`z_k=x_k+p_k`$, the actual reduction and the predicted reduction used by the implementation are

```math
A_k=\Vert F(x_k)\Vert_2^2-\Vert F(z_k)\Vert_2^2.
```

```math
P_k=-F(x_k)^\top p_k-\frac{1}{2}p_k^\top B_k p_k.
```

The ratio is $`r_k=A_k/P_k`$ if the prediction is nonzero, and $`r_k=-1`$ otherwise. The step is accepted when $`r_k\ge\rho`$; on rejection the radius is contracted and the iterate remains unchanged. A negative prediction can also pass this ratio test, so the residual need not decrease on every accepted step.

After accepting the trial point, the Jacobian approximation is updated by Broyden’s rank-one formula:

```math
s_k=p_k,\qquad y_k=F(x_{k+1})-F(x_k).
```

```math
B_{k+1}=B_k+\frac{(y_k-B_k s_k)s_k^\top}{s_k^\top s_k}.
```

The trust-region radius is reset as

```math
\Delta_{k+1}=c\Vert F(x_{k+1})\Vert_2.
```

## Algorithm (high‑level)

1. **Initialization:** set $`x_0`$, build $`B_0`$ (e.g., by finite differences).
2. **TR subproblem:** solve $`B_k d_k = -F(x_k)`$; if $`\|d_k\|_2 > \Delta_k`$, scale radially to the boundary.
3. **Acceptance:** compute $`r_k`$; accept if $`r_k \ge \rho`$, else reduce $`\Delta_k \leftarrow c\, \Delta_k`$ and retry.
4. **Update:** apply rank‑1 Broyden update to obtain $`B_{k+1}`$; set $`\Delta_{k+1} = c\,\|F(x_{k+1})\|_2`$.
5. **Termination:** stop when the residual norm is at most `epsilon` or the accepted-step count reaches `max_iter`.

## API Specification

### `broyden_trust_region(func, grad, x0, epsilon=1e-12, rho=0.1, c=0.5, max_iter=100)`

**Parameters**

* `func`: callable, returns `np.ndarray` shape `(n,)` for input `x` of shape `(n,)`.
* `grad`: callable, returns Jacobian approximation `np.ndarray` shape `(n, n)` at `x`.
* `x0`: initial guess, `np.ndarray` shape `(n,)`.
* `epsilon`: tolerance on $`\|F(x)\|_2`$ for convergence.
* `rho`: acceptance threshold for the ratio $`r_k`$.
* `c`: trust‑region radius scaling factor.
* `max_iter`: maximum number of accepted steps (rejected trials do not increment this count).

**Returns**

* `x`: final iterate, `np.ndarray` shape `(n,)`.
* `iter_count`: number of accepted iterations (`int`).

### `calculate_jacobian(func, x, delta=1e-5)`

Centered finite‑difference estimate of the Jacobian. Useful to initialize $`B_0`$ when an analytic Jacobian is unavailable.

## Usage

Run the included 500-cell transport demonstration from the repository root:

```sh
python "Nonlinear systems/Broyden-TrustRegion.py"
```

The script runs its example at module level and is not an import-safe library. The following illustrative 2-D example assumes the two solver functions have already been defined in your Python session or notebook; no import from a nonexistent module is needed.

```python
import numpy as np

# Define F: R^2 -> R^2
def F(x):
    return np.array([
        x[0]**2 + x[1]**2 - 1.0,  # unit circle
        x[0] - x[1]                # line x = y
    ])

def J(x):
    return calculate_jacobian(F, x)

x0 = np.array([0.8, 0.3])
sol, iters = broyden_trust_region(F, J, x0, epsilon=1e-10, rho=0.1, c=0.5, max_iter=100)
print("Solution:", sol)
print("Iterations:", iters)
```

## Practical Considerations

* **Scaling:** rescale variables/equations to comparable magnitudes to improve conditioning.
* **Linear algebra:** current LU is dense and without pivoting. For ill‑conditioned problems, add partial pivoting or use a robust factorization.
* **Large‑scale use:** complexity is $`\mathcal{O}(n^3)`$ per factorization. For large $`n`$, employ sparse/banded structures and solvers.
* **Refresh strategy (not implemented):** periodically reinitialize $`B_k`$ with a finite‑difference Jacobian if progress stalls.
* **Additional stopping criteria (not implemented):** besides $`\|F(x)\|_2`$, one may also monitor step norm and relative decrease of $`\|F\|_2^2`$.

## Troubleshooting

Repeated trial rejection can continue indefinitely because only accepted steps count toward `max_iter`. Unpivoted LU and a zero Broyden-update denominator can also produce numerical failures. The current function does not return a separate convergence flag.

* **Stagnation or frequent rejection:** decrease $`c`$ to reduce step size; relax $`\rho`$; or rebuild $`B_k`$ from FD Jacobian.
* **Singular model:** if solving $`B_k d = -F`$ fails, refresh $`B_k`$ or add regularization (e.g., $`B_k + \lambda I`$).
* **Non‑smooth systems:** Broyden may struggle with kinks; consider smoothing or using safeguarded methods.

## References

* Broyden, C. G. (1965). *A class of methods for solving nonlinear simultaneous equations*. Mathematics of Computation, 19(92), 577–593.
* Zeng, M. L., & Fu, H. W. (2019). *A Broyden trust‑region quasi‑Newton method for nonlinear equations*. IAENG International Journal of Computer Science, 46(3).
* Dennis, J. E., & Schnabel, R. B. (1996). *Numerical Methods for Unconstrained Optimization and Nonlinear Equations*. SIAM.
* Conn, A. R., Gould, N. I. M., & Toint, Ph. L. (2000). *Trust‑Region Methods*. SIAM.
* Kelley, C. T. (1995). *Iterative Methods for Linear and Nonlinear Equations*. SIAM.
* Nocedal, J., & Wright, S. J. (2006, 2nd ed.). *Numerical Optimization*. Springer.
