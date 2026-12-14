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
        basis = FiniteTempBasis(
            Bosonic(), β, ωmax, 1e-10; kernel=RegularizedBoseKernel(β * ωmax))
        ωp = 0.3ωmax
        gl = -basis.s .* basis.v(ωp) ./ ωp
        for n in BosonicFreq.([0, 2, 10, 40])
            @test sum(gl .* basis.uhat(n))≈1 / (SparseIR.valueim(n, β) - ωp) rtol=1e-8
        end
    end
end

@testitem "default sampling points at small Λ" begin
    using LinearAlgebra
    # Few SVE segments for Λ ≲ 1.5: the root search must still find all L points
    for Λ in (0.1, 0.5, 1.0, 1.5), ε in (nothing, 1e-6, 1e-10),
        stat in (Fermionic(), Bosonic())

        basis = FiniteTempBasis(stat, 1.0, Λ, ε)
        L = length(basis)
        @test length(SparseIR.default_tau_sampling_points(basis)) == L
        @test length(SparseIR.default_omega_sampling_points(basis)) == L
        @test cond(TauSampling(basis)) < 10
    end
end

@testitem "Matsubara functions at small Λ" begin
    # û_l(iν) = ∫₀^β e^{iντ} u_l(τ) dτ, below and above the switch to the asymptotic model
    for (stat, K) in ((Fermionic(), LogisticKernel), (Bosonic(), LogisticKernel),
            (Bosonic(), RegularizedBoseKernel)), Λ in (0.01, 1.0)
        basis = FiniteTempBasis(stat, 1.0, Λ; kernel=K(Λ))
        ζ = stat isa Fermionic ? 1 : 0
        for l in 1:length(basis)
            u = basis.u[l]
            ns = (ζ, 2 + ζ, 10 + ζ, 100 + ζ, 2000 + ζ)
            ref = [SparseIR.quadgk(
                       τ -> cis(π * n * τ) * u(τ), SparseIR.knots(u)...; rtol=1e-13)[1]
                   for n in ns]
            ours = [basis.uhat[l](MatsubaraFreq(n)) for n in ns]
            @test maximum(abs.(ours .- ref)) ≤ 1e-12 * maximum(abs, ref)
        end
    end

    # default Matsubara points of RegularizedBoseKernel bases were unstable or too few
    using LinearAlgebra
    for Λ in (1e-3, 0.03, 1.7)
        basis = FiniteTempBasis(Bosonic(), 1.0, Λ; kernel=RegularizedBoseKernel(Λ))
        smpl = MatsubaraSampling(basis)
        @test length(smpl.ωn) ≥ length(basis)
        @test cond(smpl) < 100
    end
end

@testitem "PiecewiseLegendrePoly with tiny segments far from 0" begin
    # knots next to a large value: their difference is only accurate to eps(knot),
    # so the accurate widths Δx must be accepted (RegularizedBoseKernel at Λ ≳ 1e7)
    β = 1e3
    δ = 1e-10 * β
    knots = [0.0, β - δ, β]
    Δx = [β - δ, δ]  # accurate widths; diff(knots) is off by ~eps(β)/δ ≈ 1e-6 relative
    poly = SparseIR.PiecewiseLegendrePoly(ones(4, 2), knots, 0; Δx)
    @test poly(β) isa Float64
end

@testitem "Matsubara switch to the asymptotic model" begin
    # at the first frequency that uses the asymptotic model, it must agree with the
    # exact transform (RegularizedBoseKernel at Λ = 1e4 was off by 3e-5 at n = 40Λ)
    for K in (LogisticKernel, RegularizedBoseKernel), Λ in (1e2, 1e4)
        basis = FiniteTempBasis(Bosonic(), 1.0, Λ; kernel=K(Λ))
        for l in (1, length(basis) ÷ 2, length(basis) + 1)
            ft = basis.uhat_full[l]
            n = 2 * ceil(Int, SparseIR.n_asymp(ft) / 2)
            exact = SparseIR.compute_unl_inner(SparseIR.poly(ft), n)
            # on the 1/n scale of the transform: even functions are a tiny 1/n² remainder
            @test abs(SparseIR.giw(ft, n) - exact) ≤ 1e-9 * (abs(exact) + 1 / n)
        end
    end
end

@testitem "invalid parameters" begin
    # a kernel or SVE for another Λ than β ωmax used to change ωmax silently
    @test_throws ArgumentError FiniteTempBasis(Fermionic(), 10, 1, 1e-6;
        kernel=LogisticKernel(100))
    @test_throws ArgumentError FiniteTempBasis(Fermionic(), 10, 1, 1e-6;
        sve_result=SparseIR.SVEResult(LogisticKernel(100); ε=1e-6))
    @test_throws DomainError FiniteTempBasis(Fermionic(), Inf, 1, 1e-6)
    @test_throws DomainError LogisticKernel(0)
    for ε in (0, 1, -1e-6, NaN)
        @test_throws DomainError FiniteTempBasis(Fermionic(), 1, 1, ε)
    end
end
