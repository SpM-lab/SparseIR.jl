@testitem "svd.jl" begin
    using LinearAlgebra

    mat = rand(5, 6)
    for strategy in (:default, :accurate)
        u, s, v = SparseIR.compute_svd(mat; strategy)
        @test u * Diagonal(s) * v' ≈ mat
    end
    @test_throws DomainError SparseIR.compute_svd(mat; strategy=:fast)
end
