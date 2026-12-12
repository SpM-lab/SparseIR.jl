# JET checks for runtime dispatch in SparseIR's own code. Base/LinearAlgebra internals
# are excluded: on Julia 1.10 the generic real-complex matmul dispatches inside them.

@testitem "matsubara" tags=[:jet_tests] begin
    using JET

    beta = 2.0
    wmax = 3.0
    rtol = 1e-8
    basis = FiniteTempBasis{Fermionic}(beta, wmax, rtol)

    sampling = MatsubaraSampling(basis)
    wsample = sampling_points(sampling)
    G_matsubara = rand(ComplexF64, length(wsample))
    @test_opt target_modules=(SparseIR,) fit(sampling, G_matsubara)

    G_l = fit(sampling, G_matsubara)
    @test_opt target_modules=(SparseIR,) fit!(G_l, sampling, G_matsubara)

    workarr = Vector{eltype(G_l)}(
        undef, SparseIR.workarrlength(sampling, G_matsubara))
    @test_opt target_modules=(SparseIR,) fit!(G_l, sampling, G_matsubara; workarr)

    @test_opt target_modules=(SparseIR,) evaluate(sampling, G_l)

    @test_opt target_modules=(SparseIR,) evaluate!(G_matsubara, sampling, G_l)
end

@testitem "imaginary time" tags=[:jet_tests] begin
    using JET

    beta = 2.0
    wmax = 3.0
    rtol = 1e-8
    basis = FiniteTempBasis{Fermionic}(beta, wmax, rtol)

    sampling = TauSampling(basis)
    wsample = sampling_points(sampling)
    G_tau = rand(ComplexF64, length(wsample))
    @test_opt target_modules=(SparseIR,) fit(sampling, G_tau)

    G_l = fit(sampling, G_tau)
    @test_opt target_modules=(SparseIR,) fit!(G_l, sampling, G_tau)

    workarr = Vector{eltype(G_l)}(undef, SparseIR.workarrlength(sampling, G_tau))
    @test_opt target_modules=(SparseIR,) fit!(G_l, sampling, G_tau; workarr)

    @test_opt target_modules=(SparseIR,) evaluate(sampling, G_l)
    @test_opt target_modules=(SparseIR,) evaluate!(G_tau, sampling, G_l)
end
