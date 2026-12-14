module _LinAlg

using GenericLinearAlgebra: svd!
using LinearAlgebra: norm, lmul!, triu!, I, SVD, reflector!, reflectorApply!, QRPivoted,
                     QRPackedQ, qr, dot, Diagonal, Symmetric, cholesky!, issuccess, svdvals

export tsvd, tsvd!, tsvd_aca, rrqr, rrqr!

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
        cross = exact_norm ?
                sum(dot(us[s], u) * dot(vs[s], v) for s in eachindex(us); init=zero(T)) :
                zero(T)
        normsq += self + 2cross
        push!(us, u)
        push!(vs, v)

        # stop after 3 consecutive small pivots; a large one resets the count
        term = sqrt(self)
        if term ≤ rtol * sqrt(normsq)
            trigger = isnothing(trigger) ? term : max(trigger, term)
            npassed += 1
            if npassed ≥ 3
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
# SVD of Ua * Va' (the ACA factors), as in sparse-ir-rs (sparse-ir-sve src/aca.rs): by Cholesky QR of
# the factors where that keeps orthogonality to MAX_CHOLESKY_QR_LOSS (only in Float64x2), else by
# Householder QR. With the columns scaled to unit norm, Ua = Ũ Du and Va = Ṽ Dv, and the Cholesky
# factors Ũ'Ũ = Ru'Ru, Ṽ'Ṽ = Rv'Rv, Qu = Ũ Ru⁻¹ is orthonormal to κ(Ũ)² eps (Yamamoto et al., ETNA 44,
# 2015) and Ua Va' = Qu (Ru Du Dv Rv') Qv': matrix products instead of two Householder QRs.
const MAX_CHOLESKY_QR_LOSS = 1e-20

function recompress(Ua, Va, rtol)
    fu, fv = cholesky_factor(Ua), cholesky_factor(Va)
    if !isnothing(fu) && !isnothing(fv)
        (Ũ, du, Ru), (Ṽ, dv, Rv) = fu, fv
        F = svd!(Ru * (Diagonal(du .* dv) * Rv'))
        rank = count(>(rtol * first(F.S)), F.S)
        return Ũ * (Ru \ F.U[:, 1:rank]), F.S[1:rank], Ṽ * (Rv \ F.V[:, 1:rank])
    end
    Fu, Fv = qr(Ua), qr(Va)
    F = svd!(Fu.R * Fv.R')
    rank = count(>(rtol * first(F.S)), F.S)
    U = Matrix(Fu.Q) * F.U[:, 1:rank]
    V = Matrix(Fv.Q) * F.V[:, 1:rank]
    return U, F.S[1:rank], V
end


# Unit-norm columns Ũ = A D⁻¹ and the Cholesky factor R of Ũ'Ũ, if κ(R)² eps ≤ MAX_CHOLESKY_QR_LOSS
function cholesky_factor(A::AbstractMatrix{T}) where {T}
    d = [norm(c) for c in eachcol(A)]
    any(iszero, d) && return nothing
    Ũ = A ./ permutedims(d)
    C = cholesky!(Symmetric(Ũ' * Ũ); check=false)
    issuccess(C) || return nothing
    R = C.U
    sv = svdvals(Float64.(Matrix(R)))
    all(isfinite, sv) && (sv[1] / sv[end])^2 * Float64(eps(T)) ≤ MAX_CHOLESKY_QR_LOSS || return nothing
    return Ũ, d, R
end

end # module _LinAlg
