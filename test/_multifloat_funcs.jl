@testsnippet MultiFloatSetup begin
    logrange(x1, x2, length) = (exp10(y) for y in range(log10(x1), log10(x2); length))

    xx = collect(logrange(floatmin(Float64), 20.0, 1000))
    xx = [0.0] ∪ xx ∪ [Inf]
    xx = -xx ∪ xx
    xx = SparseIR.Float64x2.(xx)

    # Native implementations on top of MultiFloats' exp: a few eps (≤ 5.1 measured
    # for |x| ≤ 20), rather than the correctly rounded BigFloat results of before.
    rtol = 8eps(SparseIR.Float64x2)
end

@testitem "type inference and stability" setup=[MultiFloatSetup] begin
    x = rand(xx)
    @inferred SparseIR._sinh(x)
    @inferred SparseIR._cosh(x)

    @test SparseIR._sinh(x) isa SparseIR.Float64x2
    @test SparseIR._cosh(x) isa SparseIR.Float64x2
end

@testitem "SparseIR._sinh(x)" setup=[MultiFloatSetup] begin
    for x in xx
        @test SparseIR._sinh(x)≈sinh(big(x)) rtol=rtol
    end
end

@testitem "SparseIR._cosh(x)" setup=[MultiFloatSetup] begin
    for x in xx
        @test SparseIR._cosh(x)≈cosh(big(x)) rtol=rtol
    end
end

@testitem "SparseIR._expm1(x)" setup=[MultiFloatSetup] begin
    for x in xx
        @test SparseIR._expm1(x)≈expm1(big(x)) rtol=rtol
    end
end

@testitem "Float64x2(NaN) sinh/cosh" setup=[MultiFloatSetup] begin
    @test isnan(SparseIR._sinh(SparseIR.Float64x2(NaN)))
    @test isnan(SparseIR._cosh(SparseIR.Float64x2(NaN)))
end
