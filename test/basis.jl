@testitem "consistency" begin
    β = 2.0
    ωmax = 5.0
    ε = 1e-5
    basis_f, basis_b = SparseIR.finite_temp_bases(β, ωmax, ε)
    bs = FiniteTempBasisSet(β, ωmax, ε)

    @test length(bs.basis_f) == length(basis_f)
    @test length(bs.basis_b) == length(basis_b)
end

@testitem "consistency2" setup=[CommonTestData] begin
    β = 2.0
    ωmax = 5.0
    ε = 1e-5

    sve_result = CommonTestData.sve_logistic[β * ωmax]
    basis_f, basis_b = SparseIR.finite_temp_bases(β, ωmax, ε; sve_result)
    smpl_τ_f = TauSampling(basis_f)
    smpl_τ_b = TauSampling(basis_b)
    smpl_wn_f = MatsubaraSampling(basis_f)
    smpl_wn_b = MatsubaraSampling(basis_b)

    bs = FiniteTempBasisSet(β, ωmax, ε; sve_result)
    @test smpl_τ_f.sampling_points == smpl_τ_b.sampling_points
    @test bs.smpl_tau_f.matrix == smpl_τ_f.matrix
    @test bs.smpl_tau_b.matrix == smpl_τ_b.matrix

    @test bs.smpl_wn_f.matrix == smpl_wn_f.matrix
    @test bs.smpl_wn_b.matrix == smpl_wn_b.matrix
end

@testitem "FiniteTempBasis" begin
    using Logging: with_logger, NullLogger

    with_logger(NullLogger()) do
        basis = FiniteTempBasis{Fermionic}(1e-3, 1e-3, 1e-100)
        @test SparseIR.sve_result(basis).s * sqrt(1e-3 / 2 * 1e-3) ≈ basis.s
        @test SparseIR.accuracy(basis) ≈ last(basis.s) / first(basis.s)
    end
    basis = FiniteTempBasis{Fermionic}(3, 4, 1e-6)

    @test SparseIR.ωmax(SparseIR.rescale(basis, 2)) ≈ 6

    sve = SparseIR.sve_result(basis)

    @test_logs (:warn, r"""
    Expecting to get 100 sampling points for corresponding basis function,
    instead got \d+\. This may happen if not enough precision is
    left in the polynomial\.
    """) SparseIR.default_sampling_points(sve.u, 100)

    basis = FiniteTempBasis{Bosonic}(3, 4, 1e-6)

    @test_logs (:warn, r"""
    Requesting 13 SparseIR.Bosonic\(\) sampling frequencies for basis size
    L = \d+, but \d+ were returned\. This may indicate a problem with precision\.
    """) SparseIR.default_matsubara_sampling_points(
        basis.uhat, 12; fence=true)
end

@testitem "unit tests LogisticKernel" begin
    β = 23
    ωmax = 3e-2
    ε = 1e-5

    bset = FiniteTempBasisSet(β, ωmax, ε)

    basis_f = FiniteTempBasis{Fermionic}(β, ωmax, ε)
    basis_b = FiniteTempBasis{Bosonic}(β, ωmax, ε)
    @test SparseIR.β(bset) == β
    @test SparseIR.ωmax(bset) == ωmax
    @test bset.tau == SparseIR.sampling_points(TauSampling(basis_f))
    @test bset.wn_f == SparseIR.sampling_points(MatsubaraSampling(basis_f))
    @test bset.wn_b == SparseIR.sampling_points(MatsubaraSampling(basis_b))
    @test bset.sve_result.s ≈ SparseIR.SVEResult(LogisticKernel(β * ωmax); ε).s
    @test :tau ∈ propertynames(bset)
    SparseIR.finite_temp_bases(0.1, 0.2, 1e-3; kernel=RegularizedBoseKernel(0.1 * 0.2))

    Λ = 10.0
    kernel = RegularizedBoseKernel(Λ)
    SparseIR.SVEResult(kernel; ε=1e-10)
end

@testitem "RegularizedBoseKernel basis scale at ωmax ≠ 1" begin
    # The basis expands K(τ, ω) = ω e^{-τω} / (1 - e^{-βω}), so a single bosonic pole
    # at ωp, G(τ) = -K(τ, ωp)/ωp, has G_l = -S_l V_l(ωp)/ωp and Ĝ(iν) = 1/(iν - ωp).
    for (β, ωmax) in ((10.0, 1.0), (10.0, 2.0), (5.0, 4.0))
        basis = FiniteTempBasis(Bosonic(), β, ωmax, 1e-10; kernel=RegularizedBoseKernel(β * ωmax))
        ωp = 0.3ωmax
        gl = -basis.s .* basis.v(ωp) ./ ωp
        for n in BosonicFreq.([0, 2, 10, 40])
            @test sum(gl .* basis.uhat(n)) ≈ 1 / (SparseIR.valueim(n, β) - ωp) rtol=1e-8
        end
        τ, ω = 0.3β, -0.5ωmax
        @test sum(basis.u(τ) .* basis.s .* basis.v(ω)) ≈ ω * exp(-τ * ω) / (1 - exp(-β * ω)) rtol=1e-8
    end
end

@testitem "default sampling points at small Λ" begin
    using LinearAlgebra
    # Few SVE segments for Λ ≲ 1.5: the root search must still find all L points
    for Λ in (0.1, 0.5, 1.0, 1.5), ε in (nothing, 1e-6, 1e-10), stat in (Fermionic(), Bosonic())
        basis = FiniteTempBasis(stat, 1.0, Λ, ε)
        L = length(basis)
        @test length(SparseIR.default_tau_sampling_points(basis)) == L
        @test length(SparseIR.default_omega_sampling_points(basis)) == L
        smpl = TauSampling(basis)
        @test cond(smpl) < 10
        gl = basis.s .* (-1) .^ (0:(L - 1))
        @test fit(smpl, evaluate(smpl, gl)) ≈ gl rtol=1e-10
    end
end
