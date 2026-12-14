@testitem "rrqr with T = $T" begin
    using LinearAlgebra

    for T in (Float64, SparseIR.Float64x2)
        A = T.(randn(40, 30))
        A_eps = norm(A) * eps(eltype(A))
        A_qr, A_rank = SparseIR._LinAlg.rrqr(A)
        A_rec = A_qr.Q * A_qr.R * A_qr.P'
        @test isapprox(A_rec, A; rtol=0, atol=4 * A_eps)
        @test A_rank == 30
    end
end

@testitem "rrqr_trunc with T = $T" begin
    using LinearAlgebra

    for T in (Float64, SparseIR.Float64x2)
        # Vandermonde matrix
        A = Vector{T}(-1:0.02:1) .^ Vector(0:20)'
        m, n = size(A)
        A_qr, k = SparseIR._LinAlg.rrqr(A; rtol=1e-5)
        @test k < min(m, n)

        Q, R = SparseIR._LinAlg.truncate_qr_result(A_qr, k)
        A_rec = Q * R * A_qr.P'
        @test isapprox(A, A_rec, rtol=0, atol=1e-5 * norm(A))
    end
end

@testitem "tsvd with T = $T" begin
    using LinearAlgebra

    for T in (Float64, SparseIR.Float64x2), tol in (1e-14, 1e-13)
        A = Vector{T}(-1:0.01:1) .^ Vector(0:50)'
        U, S, V = SparseIR._LinAlg.tsvd(A; rtol=tol)
        k = length(S)

        @test U * Diagonal(S) * V'≈A rtol=0 atol=tol * norm(A)
        @test U'U ≈ I
        @test V'V ≈ I
        @test issorted(S; rev=true)
        @test k < minimum(size(A))

        A_svd = svd(Float64.(A))
        @test S ≈ A_svd.S[1:k]
    end
end

@testitem "tsvd_aca" begin
    using LinearAlgebra
    for T in (Float64, SparseIR.Float64x2)
        # smooth kernel matrix with rapidly decaying singular values
        x, y = range(-1, 1; length=60), range(-1, 1; length=80)
        entry(i, j) = T(exp(-3 * (1 + x[i]) * y[j]) / (1 + exp(-6 * y[j])))
        A = [entry(i, j) for i in eachindex(x), j in eachindex(y)]
        rtol = 2eps(T)
        U, s, V = SparseIR._LinAlg.tsvd_aca(entry, T, length(x), length(y); rtol)
        dense = SparseIR._LinAlg.tsvd(A; rtol)
        n = count(≥(sqrt(eps(T)) * first(s)), s)
        @test s[1:n]≈dense.S[1:n] rtol=10eps(T)
        @test norm(U * Diagonal(s) * V' - A) ≤ 100eps(T) * norm(A)
        # Householder: ~m·eps(T); Cholesky QR (Float64x2): κ²·eps(T), bounded by MAX_CHOLESKY_QR_LOSS
        ortho = T == Float64 ? 1000eps(T) : SparseIR._LinAlg.MAX_CHOLESKY_QR_LOSS
        @test U' * U≈I atol=ortho
        @test V' * V≈I atol=ortho
    end

    # full rank: ACA cannot stop early and the result comes from the dense tsvd
    U, s, V = SparseIR._LinAlg.tsvd_aca(
        (i, j) -> Float64(i == j), Float64, 5, 5; rtol=2eps())
    @test s ≈ ones(5)
    @test U * Diagonal(s) * V' ≈ I
end
