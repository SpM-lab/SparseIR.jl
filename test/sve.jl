@testsnippet SVETestsFunctions begin
    function check_smooth(u, s, uscale, fudge_factor)
        ε = eps(eltype(s))
        x = SparseIR.knots(u)[(begin + 1):(end - 1)]

        jump = abs.(u(x .+ ε) - u(x .- ε))
        compare_below = abs.(u(x .- ε) - u(x .- 3ε))
        compare_above = abs.(u(x .+ 3ε) - u(x .+ ε))
        compare = min.(compare_below, compare_above)
        compare = max.(compare, uscale * ε)

        # loss of precision
        compare .*= fudge_factor .* (first(s) ./ s)
        @test all(jump .< compare)
    end

    leaq(a, b; kwargs...) = (a <= b) || isapprox(a, b; kwargs...)
    a ⪅ b = leaq(a, b)
end

@testitem "smooth" setup=[SVETestsFunctions, CommonTestData] begin
    for Λ in (10, 42, 10_000)
        basis = FiniteTempBasis{Fermionic}(1, Λ; sve_result=CommonTestData.sve_logistic[Λ])
        check_smooth(basis.u, basis.s, 2 * maximum(basis.u(1)), 24)
        check_smooth(basis.v, basis.s, 50, 200)
    end
end

@testitem "num roots u" setup=[CommonTestData] begin
    for Λ in (10, 42, 10_000)
        basis = FiniteTempBasis{Fermionic}(1, Λ; sve_result=CommonTestData.sve_logistic[Λ])
        for ui in basis.u
            ui_roots = SparseIR.roots(ui)
            @test length(ui_roots) == ui.l
        end
    end
end

@testitem "num roots û" setup=[CommonTestData] begin
    for stat in (Fermionic(), Bosonic()),
        Λ in (10, 42, 10_000)

        basis = FiniteTempBasis(stat, 1, Λ; sve_result=CommonTestData.sve_logistic[Λ])
        for i in [1, 2, 8, 11]
            x₀ = SparseIR.find_extrema(basis.uhat[i])
            @test i ≤ length(x₀) ≤ i + 1
        end
    end
end

@testitem "accuracy" setup=[SVETestsFunctions, CommonTestData] begin
    for stat in (Fermionic(), Bosonic()),
        Λ in (10, 42, 10_000)

        basis = FiniteTempBasis(stat, 4, Λ / 4; sve_result=CommonTestData.sve_logistic[Λ])
        @test 0 < SparseIR.accuracy(basis) ⪅ last(SparseIR.significance(basis))
        @test isone(first(SparseIR.significance(basis)))
        @test SparseIR.accuracy(basis) ⪅ last(basis.s) / first(basis.s)
    end
end

@testitem "choose_accuracy" begin
    using Logging: with_logger, NullLogger

    with_logger(NullLogger()) do # suppress output of warnings
        @test SparseIR.choose_accuracy(nothing, nothing) ==
              (2.2204460492503131e-16, SparseIR.Float64x2, :default)
        @test SparseIR.choose_accuracy(nothing, Float64) ==
              (1.4901161193847656e-8, Float64, :default)
        @test SparseIR.choose_accuracy(nothing, SparseIR.Float64x2) ==
              (2.2204460492503131e-16, SparseIR.Float64x2, :default)
        @test SparseIR.choose_accuracy(1e-6, nothing) == (1.0e-6, Float64, :default)
        @test SparseIR.choose_accuracy(1e-8, nothing) ==
              (1.0e-8, SparseIR.Float64x2, :default)
        @test SparseIR.choose_accuracy(5e-8, nothing) ==
              (5.0e-8, SparseIR.Float64x2, :default)

        @test SparseIR.choose_accuracy(1e-20, nothing) ==
              (1.0e-20, SparseIR.Float64x2, :default)
        @test_logs (:warn,
            """Basis cutoff is 1.0e-20, which is below √ε with ε = 4.930380657631324e-32.
Expect singular values and basis functions for large l to have lower precision
than the cutoff.""") SparseIR.choose_accuracy(1e-20, nothing)

        @test SparseIR.choose_accuracy(1e-10, Float64) == (1.0e-10, Float64, :accurate)
        @test_logs (:warn,
            """Basis cutoff is 1.0e-10, which is below √ε with ε = 2.220446049250313e-16.
Expect singular values and basis functions for large l to have lower precision
than the cutoff.""") SparseIR.choose_accuracy(1e-10, Float64)

        @test SparseIR.choose_accuracy(1e-6, Float64) == (1.0e-6, Float64, :default)

        # only the warning: the strategy does not apply to Float64x2, and eps prints short
        @test_logs (:warn, r"below √ε with ε = 4.930380657631324e-32\.") SparseIR.SVEResult(
            LogisticKernel(1.0); ε=1e-20, Twork=SparseIR.Float64x2)

        @test SparseIR.choose_accuracy(1e-6, Float64, :auto) ==
              (1.0e-6, Float64, :default)
        @test SparseIR.choose_accuracy(1e-6, Float64, :accurate) ==
              (1.0e-6, Float64, :accurate)
    end
end

@testitem "Float64x2 where Float64 segments are too narrow" begin
    # RegularizedBoseKernel at large Λ has segments of width ~3e-9 in y: Float64 would be off
    # by ~0.2ε near ω = 0, so the SVE is done in Float64x2 although ε ≥ 1e-7
    k, ε = RegularizedBoseKernel(3e5), 1e-7
    @test SparseIR.SVEResult(k; ε).s == SparseIR.SVEResult(k; ε, Twork=SparseIR.Float64x2).s
end

@testitem "truncate" begin
    sve = SparseIR.CentrosymmSVE(LogisticKernel(5), 1e-6, Float64)

    svds = SparseIR.compute_svd.(SparseIR.matrices(sve))
    u_, s_, v_ = zip(svds...)

    for lmax in 3:20
        u, s, v = SparseIR.truncate(u_, s_, v_; lmax)
        u, s, v = SparseIR.postprocess(sve, u, s, v)
        @test length(u) == length(s) == length(v)
        # strictly below the lmax-th singular value, unless there are no more than lmax
        @test length(s) < lmax || length(s) == sum(length, s_)
    end
end
