# Precompile the sampling workflow, so that the first `TauSampling`,
# `MatsubaraSampling`, `evaluate` and `fit` of a session do not pay Julia's
# compilation of the wrappers (SpM-lab/SparseIR.jl#183). What is compiled here
# is the Julia side of the `ccall` wrappers; the work itself is done by
# `libsparseir`, so the sizes only have to reach every method, not be useful.
#
# Covered: a small basis of both statistics, the default sampling points, real
# and complex coefficients, and `evaluate`/`fit` on a vector and on a matrix
# along `dim = 1` (the matrix-valued data path, e.g. a Green's function with a
# spin or orbital index). The real and the complex coefficient paths reach
# different `ccall`s.
@compile_workload begin
    # This block runs while the package is precompiled, before `__init__()`, so
    # the state `__init__` sets up has to be set up here: the FMA check (without
    # it, a library built with FMA would crash with SIGILL on a CPU without it
    # instead of reporting the error `__init__` reports), and the BLAS backend
    # the sampling calls hand to `libsparseir` (without it the C library fails
    # with "no BLAS/LAPACK library loaded", and only compilation is measured).
    _spir_default_backend[] == C_NULL && __init__()

    let β = 10.0, ωmax = 10.0, ε = 1e-6
        for S in (Fermionic(), Bosonic())
            basis = FiniteTempBasis(S, β, ωmax, ε)
            τ_sampling = TauSampling(basis)
            iω_sampling = MatsubaraSampling(basis)

            for gl in (ones(length(basis)), ones(ComplexF64, length(basis)))
                Gτ = evaluate(τ_sampling, gl)
                Giω = evaluate(iω_sampling, gl)
                fit(τ_sampling, Gτ)
                fit(iω_sampling, Giω)

                # Matrix-valued data: the basis-coefficient / sampling-point
                # axis is the first one.
                evaluate(τ_sampling, hcat(gl, gl); dim=1)
                evaluate(iω_sampling, hcat(gl, gl); dim=1)
                fit(τ_sampling, hcat(Gτ, Gτ); dim=1)
                fit(iω_sampling, hcat(Giω, Giω); dim=1)
            end
        end
    end
end
