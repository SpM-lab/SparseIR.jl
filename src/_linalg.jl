module _LinAlg

using GenericLinearAlgebra: svd!
using LinearAlgebra: norm, lmul!, rmul!, triu!, Givens, I, SVD, reflector!,
                     reflectorApply!, QRPivoted, QRPackedQ, qr, dot

export tsvd, tsvd!, tsvd_aca, svd_jacobi, svd_jacobi!, rrqr, rrqr!

"""
Truncated rank-revealing QR decomposition with full column pivoting.

Decomposes a `(m, n)` matrix `A` into the product:

    A[:,piv] == Q * R

where `Q` is an `(m, k)` isometric matrix, `R` is a `(k, n)` upper
triangular matrix, `piv` is a permutation vector, and `k` is chosen such
that the relative tolerance `tol` is met in the equality above.
"""
function rrqr!(A::AbstractMatrix{T}; rtol=eps(T)) where {T<:AbstractFloat}
    # DGEQPF
    m, n = size(A)
    k = min(m, n)
    Base.require_one_based_indexing(A)

    jpvt = collect(1:n)
    taus = Vector{T}(undef, k)

    xnorms = sqrt.(dropdims(sum(abs2, A; dims=1); dims=1))
    pnorms = copy(xnorms)
    sqrteps = sqrt(eps(T))

    @inbounds for i in 1:k
        pvt = argmax(@view pnorms[i:end]) + i - 1
        if i ≠ pvt
            jpvt[i], jpvt[pvt] = jpvt[pvt], jpvt[i]
            xnorms[pvt] = xnorms[i]
            pnorms[pvt] = pnorms[i]

            swapcols!(A, i, pvt)
        end

        tau_i = reflector!(@view A[i:end, i])
        taus[i] = tau_i
        reflectorApply!((@view A[i:end, i]), tau_i, @view A[i:end, (i + 1):end])

        # Lapack Working Note 176.
        for j in (i + 1):n
            temp = abs(A[i, j]) / pnorms[j]
            temp = max(zero(T), (one(T) + temp) * (one(T) - temp))
            temp2 = temp * abs2(pnorms[j] / xnorms[j])
            if temp2 < sqrteps
                recomputed = norm(@view A[(i + 1):end, j])
                pnorms[j] = recomputed
                xnorms[j] = recomputed
            else
                pnorms[j] *= sqrt(temp)
            end
        end

        # Since we did pivoting, R[i,:] is bounded by R[i,i], so we can
        # simply ignore all the other rows
        if abs(A[i, i]) < rtol * abs(A[1, 1])
            A[i:end, i:end] .= zero(T)
            taus[i:end] .= zero(T)
            k = i - 1
            break
        end
    end
    return QRPivoted(A, taus, jpvt), k
end

"""
Truncated rank-revealing QR decomposition with full column pivoting.
"""
rrqr(A::AbstractMatrix{T}; rtol=eps(T)) where {T<:AbstractFloat} = rrqr!(copy(A); rtol)

function swapcols!(A::Matrix, i::Integer, j::Integer)
    i == j && return A
    @inbounds @simd ivdep for k in axes(A, 1)
        A[k, i], A[k, j] = A[k, j], A[k, i]
    end
    return A
end

"""
Truncate RRQR result low-rank
"""
function truncate_qr_result(qr::QRPivoted{T}, k::Integer) where {T}
    m, n = size(qr)
    0 ≤ k ≤ min(m, n) || throw(DomainError(k, "Invalid rank, must be in [0, $(min(m, n))]"))
    Qfull = QRPackedQ(view(qr.factors, :, 1:k), qr.τ[1:k])

    Q = lmul!(Qfull, Matrix{T}(I, m, k))
    R = triu!(qr.factors[1:k, :])
    return Q, R
end

"""
Truncated singular value decomposition.

Decomposes an `(m, n)` matrix `A` into the product:

    A == U * (s .* VT)

where `U` is a `(m, k)` matrix with orthogonal columns, `VT` is a `(k, n)`
matrix with orthogonal rows and `s` are the singular values, a set of `k`
nonnegative numbers in non-ascending order. The SVD is truncated in the
sense that singular values below `tol` are discarded.
"""
function tsvd!(A::AbstractMatrix{T}; rtol=eps(T)) where {T<:AbstractFloat}
    # Perform RRQR of the m x n matrix at a cost of O(m*n*k), where k is
    # the QR rank (a mild upper bound for the true rank)
    A_qr, k = rrqr!(A; rtol)
    Q, R = truncate_qr_result(A_qr, k)

    # RRQR is an excellent preconditioner for Jacobi. One should then perform
    # Jacobi on RT
    RT_svd = svd!(copy(R'))

    # Reconstruct A from QR
    U = Q * RT_svd.V
    V = @view RT_svd.U[invperm(A_qr.p), :]
    s = RT_svd.S
    return SVD(U, s, V')
end

"""
Truncated singular value decomposition.
"""
tsvd(A::AbstractMatrix{T}; rtol=eps(T)) where {T<:AbstractFloat} = tsvd!(copy(A); rtol)

"""
    tsvd_aca(entry, ::Type{T}, m, n; rtol) -> (U, s, V)

Truncated SVD of the `m × n` matrix with entries `entry(i, j)::T` by adaptive
cross approximation (ACA), as in sparse-ir-rs (sparse-ir-sve/src/aca.rs).

Partial-pivot ACA builds `A ≈ U_a V_aᵀ` from `O(k)` rows and columns of `A`, in
`O(k²(m + n))` instead of the `O(k m n)` of [`tsvd`](@ref) on the formed matrix,
which suits the smooth kernel matrices of the SVE. The factors are recompressed
by two thin QRs and the SVD of the small `k × k` middle matrix, and singular
values below `rtol * s[1]` are dropped. ACA has no a-priori error bound, so
`rtol` must be well below the accuracy needed. If ACA does not converge, the
result is that of [`tsvd`](@ref) on the formed matrix.
"""
function tsvd_aca(entry, ::Type{T}, m::Integer, n::Integer; rtol=2eps(T)) where {T}
    factors = aca(entry, T, m, n, rtol, false)
    if !isnothing(factors)
        U, s, V = recompress(factors.u, factors.v, rtol)
        # The stopping test used a norm estimate without cross terms; redo with
        # the exact norm if it stopped too early for the norm of the result.
        if !isnothing(factors.trigger) && factors.trigger > rtol * norm(s)
            factors = aca(entry, T, m, n, rtol, true)
            isnothing(factors) || return recompress(factors.u, factors.v, rtol)
        else
            return U, s, V
        end
    end
    A = T[entry(i, j) for i in 1:m, j in 1:n]
    # rare fallback: the barrier keeps it from being compiled with the ACA path
    F = Base.inferencebarrier(tsvd)(A; rtol)
    return Matrix{T}(F.U)::Matrix{T}, Vector{T}(F.S)::Vector{T}, Matrix{T}(F.V)::Matrix{T}
end

# Number of consecutive pivots that must pass the stopping test, the trigger included
const ACA_OVERSAMPLE = 3

# Partial-pivot ACA; `exact_norm` selects the exact Frobenius norm of the
# approximation for the stopping test (instead of the sum of the rank-1 norms).
# Returns `nothing` if it does not converge.
function aca(entry, ::Type{T}, m, n, rtol, exact_norm) where {T}
    us, vs = Vector{T}[], Vector{T}[]
    used = falses(m)
    istar = 1
    normsq = zero(T)
    trigger = nothing  # largest pivot norm of the last consecutive passing pivots
    npassed = 0
    converged = false
    while true
        if length(us) == min(m, n)
            converged = !isnothing(trigger)
            break
        end
        used[istar] = true

        # residual of row istar and its pivot column, then the residual of that column
        a = T[entry(istar, j) for j in 1:n]
        for (u, v) in zip(us, vs)
            a .-= u[istar] .* v
        end
        jstar = argmax(abs.(a))
        δ = a[jstar]
        b = T[entry(i, jstar) for i in 1:m]
        for (u, v) in zip(us, vs)
            b .-= u .* v[jstar]
        end

        if iszero(δ)
            # this row adds nothing; try another one unless the test already passed
            next = next_pivot_row(used, isempty(us) ? nothing : last(us))
            if isnothing(trigger) && !isnothing(next)
                istar = next
                continue
            end
            converged = true
            break
        end

        v = a ./ δ
        u = b
        self = sum(abs2, u) * sum(abs2, v)
        cross = exact_norm ? sum(dot(us[s], u) * dot(vs[s], v) for s in eachindex(us); init=zero(T)) :
                zero(T)
        normsq += self + 2cross
        push!(us, u)
        push!(vs, v)

        # stop after ACA_OVERSAMPLE consecutive small pivots; a large one resets
        term = sqrt(self)
        if term ≤ rtol * sqrt(normsq)
            trigger = isnothing(trigger) ? term : max(trigger, term)
            npassed += 1
            if npassed ≥ ACA_OVERSAMPLE
                converged = true
                break
            end
        else
            trigger = nothing
            npassed = 0
        end

        next = next_pivot_row(used, u)
        if isnothing(next)
            converged = true
            break
        end
        istar = next
    end
    converged && !isempty(us) || return nothing
    return (u=reduce(hcat, us), v=reduce(hcat, vs), trigger)
end

# The unused row with the largest |u[i]|, the first unused one without `u`
function next_pivot_row(used, u)
    free = findall(!, used)
    isempty(free) && return nothing
    isnothing(u) && return first(free)
    return free[argmax(abs.(u[free]))]
end

# SVD of U_a V_aᵀ = Q_u (R_u R_vᵀ) Q_vᵀ from the SVD of the small middle matrix
function recompress(Ua, Va, rtol)
    Fu, Fv = qr(Ua), qr(Va)
    F = svd!(Fu.R * Fv.R')
    rank = count(>(rtol * first(F.S)), F.S)
    U = Matrix(Fu.Q) * F.U[:, 1:rank]
    V = Matrix(Fv.Q) * F.V[:, 1:rank]
    return U, F.S[1:rank], V
end

#################################################################
###      Everything below is currently not used in tsvd.      ###
### (GenericLinearAlgebra.svd! is used instead of svd_jacobi) ###
#################################################################

"""
Compute Givens rotation `R` matrix that satisfies:

    [  c  s ] [ f ]     [ r ]
    [ -s  c ] [ g ]  =  [ 0 ]
"""
function givens_params(f::T, g::T) where {T<:AbstractFloat}
    # ACM Trans. Math. Softw. 28(2), 206, Alg 1
    if iszero(g)
        c, s = one(T), zero(T)
        r = f
    elseif iszero(f)
        c, s = zero(T), T(sign(g))
        r = abs(g)
    else
        r = copysign(hypot(f, g), f)
        c = f / r
        s = g / r
    end
    return (c, s), r
end

"""
Apply Givens rotation to vector:

      [ a ]  =  [  c   s ] [ x ]
      [ b ]     [ -s   c ] [ y ]
"""
function givens_lmul((c, s)::Tuple{T,T}, (x, y)) where {T}
    a = c * x + s * y
    b = c * y - s * x
    return a, b
end

"""
Perform the SVD of upper triangular two-by-two matrix:

      [ f    g   ]  =  [  cu  -su ] [ smax     0 ] [  cv   sv ]
      [ 0    h   ]     [  su   cu ] [    0  smin ] [ -sv   cv ]

Note that smax and smin can be negative.
"""
function svd2x2(f::T, g::T, h::T) where {T<:AbstractFloat}
    # Code taken from LAPACK xSLAV2:
    fa = abs(f)
    ga = abs(g)
    ha = abs(h)
    if fa < ha
        # switch h <-> f, cu <-> sv, cv <-> su
        (sv, cv), (smax, smin), (su, cu) = svd2x2(h, g, f)
    elseif iszero(ga)
        # already diagonal, fa > ha
        smax, smin = fa, ha
        cv, sv = cu, su = one(T), zero(T)
    elseif fa < eps(T) * ga
        # ga is very large
        smax = ga
        if ha > one(T)
            smin = fa / (ga / ha)
        else
            smin = (fa / ga) * ha
        end
        cv, sv = f / g, one(T)
        cu, su = one(T), h / g
    else
        # normal case
        fmh = fa - ha
        d = fmh / fa
        q = g / f
        s = T(2) - d
        spq = hypot(q, s)
        dpq = hypot(d, q)
        a = (spq + dpq) / T(2)
        smax, smin = abs(fa * a), abs(ha / a)

        tmp = (q / (spq + s) + q / (dpq + d)) * (one(T) + a)
        tt = hypot(tmp, T(2))
        cv = T(2) / tt
        sv = tmp / tt
        cu = (cv + sv * q) / a
        su = ((h / f) * sv) / a
    end
    return (cu, su), (smax, smin), (cv, sv)
end

"""
Perform the SVD of an arbitrary two-by-two matrix:

      [ a11  a12 ]  =  [  cu  -su ] [ smax     0 ] [  cv   sv ]
      [ a21  a22 ]     [  su   cu ] [    0  smin ] [ -sv   cv ]

Note that smax and smin can be negative.
"""
function svd2x2(a11::T, a12::T, a21::T, a22::T) where {T}
    abs_a12 = abs(a12)
    abs_a21 = abs(a21)
    if iszero(a21)
        # upper triangular case
        (cu, su), (smax, smin), (cv, sv) = svd2x2(a11, a12, a22)
    elseif abs_a12 < abs_a21
        # closer to lower triangular - transpose matrix
        (cv, sv), (smax, smin), (cu, su) = svd2x2(a11, a21, a12, a22)
    else
        # First, we use a givens rotation  Rx
        # [  cx   sx ] [ a11  a12 ] = [ rx  a12' ]
        # [ -sx   cx ] [ a21  a22 ]   [ 0   a22' ]
        (cx, sx), rx = givens_params(a11, a21)
        a11, a21 = rx, zero(rx)
        a12, a22 = givens_lmul((cx, sx), (a12, a22))

        # Next, use the triangular routine
        # [ f  g ]  =  [  cu  -su ] [ smax     0 ] [  cv   sv ]
        # [ 0  h ]     [  su   cu ] [    0  smin ] [ -sv   cv ]
        (cu, su), (smax, smin), (cv, sv) = svd2x2(a11, a12, a22)

        # Finally, update the LHS (U) transform as follows:
        # [  cx  -sx ] [  cu  -su ] = [  cu'  -su' ]
        # [  sx   cx ] [  su   cu ]   [  su'   cu' ]
        cu, su = givens_lmul((cx, -sx), (cu, su))
    end
    return (cu, su), (smax, smin), (cv, sv)
end

function jacobi_sweep!(U::AbstractMatrix, VT::AbstractMatrix)
    ii, jj = size(U)
    ii ≥ jj || throw(ArgumentError("matrix must be 'tall'"))
    size(VT, 1) == jj || throw(ArgumentError("U and VT must be compatible"))
    Base.require_one_based_indexing(U)
    Base.require_one_based_indexing(VT)

    offd = zero(eltype(U))
    @inbounds for i in 1:ii
        for j in (i + 1):jj
            # Construct the 2x2 matrix to be diagonalized
            Hii = sum(abs2, @view U[:, i])
            Hij = sum(k -> @inbounds(U[k, i]*U[k, j]), 1:ii)
            Hjj = sum(abs2, @view U[:, j])
            offd += abs2(Hij)

            # diagonalize
            (_, _), (_, _), (cv, sv) = svd2x2(Hii, Hij, Hij, Hjj)

            # apply rotation to VT
            rot = Givens(i, j, cv, sv)
            lmul!(rot, VT)
            rmul!(U, adjoint(rot))
        end
    end
    return sqrt(offd)
end

"""
Singular value decomposition using Jacobi rotations.
"""
function svd_jacobi!(U::AbstractMatrix{T}; rtol=eps(T), maxiter=20) where {T}
    m, n = size(U)
    m ≥ n || throw(ArgumentError("matrix must be 'tall'"))
    Base.require_one_based_indexing(U)

    VT = Matrix(one(T) * I, n, n)
    Unorm = norm(@view U[1:n, 1:n])
    for _ in 1:maxiter
        offd = jacobi_sweep!(U, VT)
        offd < rtol * Unorm && break
    end

    s = norm.(eachcol(U))
    U ./= reshape(s, (1, :))
    return SVD(U, s, VT)
end

"""
Singular value decomposition using Jacobi rotations.
"""
function svd_jacobi(U::AbstractMatrix{T}; rtol=eps(T), maxiter=20) where {T}
    return svd_jacobi!(copy(U); rtol, maxiter)
end

end # module _LinAlg
