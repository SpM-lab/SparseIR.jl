# [From v1 to v2](@id migration)

SparseIR.jl v2 wraps the `libsparseir` C library instead of computing the basis
in Julia. The SVE and polynomial internals of v1 are no longer accessible, and
several fields and functions were removed or renamed. This page lists them and
their replacements. In the table, `basis` is a `FiniteTempBasis`, `β =
SparseIR.β(basis)`, and `sampling` is a `TauSampling` or `MatsubaraSampling`.

## Removed fields and their replacements

| v1 | v2 |
|----|----|
| `basis.sve_result.u`, `basis.sve_result.v` | not available: an `SVEResult` holds only the singular values `s`. Use `basis.u` and `basis.v` (functions of `τ` and `ω`) |
| `basis.uhat_full` | removed; use `basis.uhat`, or `SparseIR.default_matsubara_sampling_points(basis; positive_only)` |
| `basis.β` | `SparseIR.β(basis)` |
| `basis.accuracy` (field) | `SparseIR.accuracy(basis)` |
| `sampling.matrix` | `SparseIR.eval_matrix(TauSampling, basis, sampling_points(sampling))` for a `TauSampling`, and `SparseIR.eval_matrix(MatsubaraSampling, basis, sampling_points(sampling))` for a `MatsubaraSampling` |
| `sampling.matrix_svd` | `fit_matrix(sampling)` returns the (pseudo-)inverse of the evaluation matrix, not its SVD; for the conditioning of the sampling problem use `cond(sampling)` (see below) |
| `dlr.matrix`, `dlr.fitmat` (fields of `DiscreteLehmannRepresentation`) | removed; use `from_IR(dlr, gl)` and `to_IR(dlr, g_dlr)` |
| `TauSampling(basis).τ` | `TauSampling(basis).tau` or `sampling_points(sampling)` |

## Removed functions, keywords and types

| v1 | v2 |
|----|----|
| `FiniteTempBasis{S}(β, ωmax)`, `FiniteTempBasis(S(), β, ωmax)` (`ε` optional) | `FiniteTempBasis{S}(β, ωmax, ε)`: `ε` is required |
| `SparseIR.finite_temp_bases(β, ωmax)` | `SparseIR.finite_temp_bases(β, ωmax, ε)`: `ε` is required |
| `SVEResult(kernel; ε)` | `SparseIR.SVEResult(kernel, ε)` |
| `SVEResult(kernel; Twork=Float64x2)` | `SparseIR.SVEResult(kernel, ε; Twork=SparseIR.SPIR_TWORK_FLOAT64X2)` |
| `SparseIR.sve_result(basis)`, `SparseIR.kernel(basis)` | the fields `basis.sve_result`, `basis.kernel` |
| `SparseIR.default_sampling_points(basis.sve_result.u, length(basis))` | `2 .* SparseIR.default_tau_sampling_points(basis) ./ β .- 1` (the same points in `x ∈ (-1, 1)`) |
| `SparseIR.default_sampling_points(basis.sve_result.u, L)` | the same expression with `basis[1:L]` (for `L ≤ length(basis)`), or a basis of size `L` built with `max_size=L` and a smaller `ε` |
| `SparseIR.default_sampling_points(basis.sve_result.v, L)` | `default_omega_sampling_points(b) ./ SparseIR.ωmax(b)` with a basis `b` of size `L` |
| `SparseIR.default_matsubara_sampling_points(basis.uhat_full, L; positive_only)` | `SparseIR.default_matsubara_sampling_points(basis[1:L]; positive_only)` (for `L ≤ length(basis)`) |
| `fence` keyword of `default_matsubara_sampling_points` | removed; libsparseir chooses the default Matsubara sampling points |
| `SparseIR.roots`, `SparseIR.sign_changes`, `SparseIR.find_extrema` | removed; the default sampling points are computed by libsparseir |
| `factorize` keyword of `TauSampling`/`MatsubaraSampling` | removed |
| `SparseIR.TauSampling64` | `SparseIR.TauSampling64F` (fermions) or `SparseIR.TauSampling64B` (bosons) |
| user-defined subtypes of `SparseIR.AbstractKernel` | not supported; use `LogisticKernel` or `RegularizedBoseKernel` |

## Fit matrix

`fit_matrix(sampling)` returns the matrix of the linear map applied by
[`fit`](@ref). For `TauSampling` and `MatsubaraSampling` with
`positive_only = false` it has size `(length(basis), npoints(sampling))` and
`fit(sampling, y; dim=1) ≈ A * y` for real and complex `y`.

With `positive_only = true` the map is real-linear only (the coefficients are
real), so real and imaginary parts have separate matrices. `fit_matrix` then
returns the real matrix of size `(length(basis), 2 * npoints(sampling))`, whose
first `n` columns map `real(y)` and last `n` columns map `imag(y)`:

```julia
n = npoints(sampling)
A = fit_matrix(sampling)
fit(sampling, y; dim=1) ≈ A[:, 1:n] * real(y) + A[:, n+1:2n] * imag(y)
```

The real-data map alone is `A[:, 1:n]`, which equals the manual workaround
`real(fit(sampling, Matrix{ComplexF64}(LinearAlgebra.I, n, n); dim=1))`.

## Conditioning

`cond(sampling)` returns the condition number of the sampling problem. `cond`
comes from `LinearAlgebra` (SparseIR extends it but does not export it), so
import it with `using LinearAlgebra: cond`. For `MatsubaraSampling` with
`positive_only = true`, it returns the condition number of the real
least-squares matrix `[Re A; Im A]`, not that of the complex matrix `A`.

## Other behavior changes

- `MatsubaraSampling(basis; sampling_points=ωn)` keeps the order of `ωn` (v1
  sorted it); `evaluate` returns and `fit` expects the values in that order.
- `basis.u(τ)` also accepts `τ ∈ [-β, 0)`, continued with the (anti-)periodicity
  of the statistics; v1 was defined on `[0, β]` only.
- `SparseIR.default_tau_sampling_points(basis)`,
  `SparseIR.default_matsubara_sampling_points(basis)` and
  `default_omega_sampling_points(basis)` return the same points as in v1.
- `size(basis.u, 1)` (and the same for `basis.v` and `basis.uhat`) works again.
