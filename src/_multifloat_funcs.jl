# sinh, cosh and expm1 of the kernels. For Float64x2, which MultiFloats does not provide
# them for natively, they are defined here as private functions rather than as methods of
# Base's (which would be type piracy). They build on MultiFloats' native exp, so their
# accuracy follows it: a few
# eps(Float64x2), growing roughly like |x| * eps(Float64x2) / 3 for large |x|.
# The kernels only take large arguments where the result is exponentially small,
# so the absolute error of the kernel matrices stays at the eps(Float64x2) level.

# 1/k! for the Taylor series of expm1, correctly rounded from BigFloat
const EXPM1_COEFFS = ntuple(k -> Float64x2(inv(factorial(big(k)))), 30)

_expm1(x) = expm1(x)
_sinh(x) = sinh(x)
_cosh(x) = cosh(x)

function _expm1(x::Float64x2)
    isinf(x) && return x > 0 ? x : -one(x)  # MultiFloats' exp(±Inf) is NaN
    # outside |x| < 1, exp(x) - 1 loses at most a factor e/(e - 1) to cancellation
    abs(x) < 1 || return exp(x) - 1
    # Taylor series; 30 terms reach full precision for |x| < 1
    return x * evalpoly(x, EXPM1_COEFFS)
end

function _sinh(x::Float64x2)
    isinf(x) && return x
    if abs(x) < 1
        # e^x - e^-x == em1 + em1 / (1 + em1) with em1 = e^x - 1: no cancellation
        em1 = _expm1(x)
        return (em1 + em1 / (1 + em1)) / 2
    end
    e = exp(abs(x))
    return copysign((e - inv(e)) / 2, x)
end

function _cosh(x::Float64x2)
    isinf(x) && return abs(x)
    e = exp(abs(x))
    return (e + inv(e)) / 2
end
