@testitem "sampling" tags=[:julia, :spir] begin
    using Test
    using Random
    using SparseIR
    using LinearAlgebra: norm
    import SparseIR as SparseIR

    function getperm(N, src, dst)
        perm = collect(1:N)
        deleteat!(perm, src)
        insert!(perm, dst, src)
        return perm
    end

    """
        movedim(arr::AbstractArray, src => dst)

    Move `arr`'s dimension at `src` to `dst` while keeping the order of the remaining
    dimensions unchanged.
    """
    function movedim(arr::AbstractArray{T,N}, src, dst) where {T,N}
        src == dst && return arr
        return permutedims(arr, getperm(N, src, dst))
    end

    @testset "fit from tau with stat = $stat, Λ = $Λ" for stat in (Bosonic(), Fermionic()),
        Λ in (10, 42)

        sve_logistic = SparseIR.SVEResult(LogisticKernel(Λ), 1e-10)
        basis = FiniteTempBasis(stat, 1, Λ, 1e-10; sve_result=sve_logistic)
        smpl = TauSampling(basis)
        @test issorted(smpl.sampling_points)
        Random.seed!(5318008)

        shape = (2, 3, 4)
        rhol = randn(ComplexF64, (length(basis), shape...))
        originalgl = -basis.s .* rhol
        for dim in 1:ndims(rhol)
            gl = movedim(originalgl, 1, dim)
            gtau = evaluate(smpl, gl; dim)
            @test size(gtau) == (size(gl)[1:(dim - 1)]...,
                length(smpl.sampling_points),
                size(gl)[(dim + 1):end]...)

            gl_from_tau = fit(smpl, gtau; dim)
            @test gl_from_tau ≈ gl

            gl_from_tau2 = similar(gl_from_tau)
            fit!(gl_from_tau2, smpl, gtau; dim)
            @test gl_from_tau2 ≈ gl
        end
    end

    @testset "τ noise with stat = $stat, Λ = $Λ" for stat in (Bosonic(), Fermionic()),
        Λ in (10, 42)

        sve_logistic = SparseIR.SVEResult(LogisticKernel(Λ), 1e-10)
        basis = FiniteTempBasis(stat, 1, Λ, 1e-10; sve_result=sve_logistic)
        smpl = TauSampling(basis)
        @test basis === SparseIR.basis(smpl)
        @test issorted(smpl.sampling_points)
        Random.seed!(5318008)

        ρℓ = basis.v([-0.999, -0.01, 0.5]) * [0.8, -0.2, 0.5]
        Gℓ = basis.s .* ρℓ
        Gℓ_magn = norm(Gℓ)
        @inferred evaluate(smpl, Gℓ)
        @inferred evaluate(smpl, Gℓ, dim=1)
        Gτ = evaluate(smpl, Gℓ)

        Gτ_inplace = similar(Gτ)
        evaluate!(Gτ_inplace, smpl, Gℓ)
        @test Gτ == Gτ_inplace

        noise = 1e-5
        Gτ_n = Gτ + noise * norm(Gτ) * randn(size(Gτ)...)
        @inferred fit(smpl, Gτ_n)
        @inferred fit(smpl, Gτ_n, dim=1)
        Gℓ_n = fit(smpl, Gτ_n)

        Gℓ_n_inplace = similar(Gℓ_n)
        fit!(Gℓ_n_inplace, smpl, Gτ_n)
        @test Gℓ_n == Gℓ_n_inplace

        @test isapprox(Gℓ, Gℓ_n, atol=12 * noise * Gℓ_magn, rtol=0)
    end

    @testset "iω noise with stat = $stat, Λ = $Λ" for stat in (Bosonic(), Fermionic()),
        Λ in (10, 42),
        positive_only in (false, true)

        sve_logistic = SparseIR.SVEResult(LogisticKernel(Λ), 1e-10)
        basis = FiniteTempBasis(stat, 1, Λ, 1e-10; sve_result=sve_logistic)
        smpl = MatsubaraSampling(basis; positive_only)
        @test basis === SparseIR.basis(smpl)
        @test issorted(smpl.sampling_points)
        Random.seed!(1312 + 161)

        ρℓ = basis.v([-0.999, -0.01, 0.5]) * [0.8, -0.2, 0.5]
        Gℓ = basis.s .* ρℓ
        Gℓ_magn = norm(Gℓ)
        @inferred evaluate(smpl, Gℓ)
        @inferred evaluate(smpl, Gℓ, dim=1)
        Giw = evaluate(smpl, Gℓ)

        Giw_inplace = similar(Giw)
        evaluate!(Giw_inplace, smpl, Gℓ)
        @test Giw == Giw_inplace

        noise = 1e-5
        Giwn_n = Giw + noise * norm(Giw) * randn(size(Giw)...)
        @inferred fit(smpl, Giwn_n)
        @inferred fit(smpl, Giwn_n, dim=1)
        Gℓ_n = fit(smpl, Giwn_n)
        @test isapprox(Gℓ, Gℓ_n, atol=40 * sqrt(1 + positive_only) * noise * Gℓ_magn,
            rtol=0)

        Gℓ_n_inplace = similar(Gℓ_n)
        fit!(Gℓ_n_inplace, smpl, Giwn_n)
        @test Gℓ_n == Gℓ_n_inplace
    end

    @testset "complex coefficients roundtrip with stat = $stat" for stat in (
        Bosonic(), Fermionic())
        # Regression test: the imaginary part of complex expansion coefficients
        # (e.g. off-diagonal Green's functions) must survive fit().
        basis = FiniteTempBasis(stat, 10.0, 10.0, 1e-8)
        Random.seed!(42)
        gl = randn(length(basis)) + im * randn(length(basis))

        τ_smpl = TauSampling(basis)
        gtau = evaluate(τ_smpl, gl)
        @test eltype(gtau) == ComplexF64
        gl_tau = fit(τ_smpl, gtau)
        @test eltype(gl_tau) == ComplexF64
        @test gl_tau ≈ gl
        @test imag(gl_tau) ≈ imag(gl)

        iw_smpl = MatsubaraSampling(basis)
        giw = evaluate(iw_smpl, gl)
        gl_iw = fit(iw_smpl, giw)
        @test eltype(gl_iw) == ComplexF64
        @test gl_iw ≈ gl
        @test imag(gl_iw) ≈ imag(gl)
    end

    @testset "errors with stat = $stat, $sampling" for stat in (Bosonic(), Fermionic()),
        sampling in (TauSampling, MatsubaraSampling)

        basis = FiniteTempBasis(stat, 3, 3, 1e-6)
        smpl = sampling(basis)
        out = sampling === TauSampling ? rand(100) : rand(ComplexF64, 100)
        @test_throws DimensionMismatch evaluate(smpl, rand(100))
        @test_throws DimensionMismatch evaluate!(out, smpl, rand(100))
        @test_throws DimensionMismatch fit(smpl, rand(100))
        @test_throws DimensionMismatch fit!(out, smpl, rand(100))
    end

    @testset "frequency range" begin
        basis = FiniteTempBasis{Fermionic}(3, 3, 1e-6)
        freqrange = SparseIR.frequency_range(12)
        smpl = MatsubaraSampling(basis; sampling_points=freqrange)
        @test sampling_points(smpl) !== freqrange
        @test sampling_points(smpl) == freqrange
    end

    @testset "default_matsubara_sampling_points with stat = $stat" for stat in (
        Fermionic(),
        Bosonic())
        β = 10.0
        ωmax = 1.0
        ε = 1e-10
        basis = FiniteTempBasis(stat, β, ωmax, ε; kernel=LogisticKernel(β * ωmax))
        points = SparseIR.default_matsubara_sampling_points(basis)
        @test length(points) >= length(basis)
        @test all(n -> mod(n, 2) == SparseIR.zeta(stat), points)
        @test sort(points) == sort(-points)
    end
end

@testitem "fit_matrix" tags=[:julia, :spir] setup=[SIRTestSetup] begin
    using Test
    using Random
    using SparseIR
    using LinearAlgebra: I, pinv

    β, ωmax, ε = 10.0, 4.0, 1e-10
    @testset "TauSampling with stat = $stat" for stat in (Bosonic(), Fermionic())
        basis = get_basis(stat, β, ωmax, ε)
        smpl = TauSampling(basis)
        n = npoints(smpl)
        Id = Matrix{ComplexF64}(I, n, n)
        A = fit_matrix(smpl)
        @test size(A) == (length(basis), n)
        @test eltype(A) == Float64
        @test A * real(Id) ≈ fit(smpl, real(Id); dim=1)
        @test A * (im * Id) ≈ fit(smpl, im * Id; dim=1)
        Random.seed!(187)
        y = randn(ComplexF64, n)
        yr = randn(n)
        @test fit(smpl, y) ≈ A * y
        @test fit(smpl, yr) ≈ A * yr
        @test fit(smpl, im * yr) ≈ A * (im * yr)
        E = SparseIR.eval_matrix(TauSampling, basis, sampling_points(smpl))
        @test A ≈ pinv(E)
    end

    @testset "MatsubaraSampling positive_only = $positive_only with stat = $stat" for stat in (
            Bosonic(), Fermionic()),
        positive_only in (false, true)

        basis = get_basis(stat, β, ωmax, ε)
        smpl = MatsubaraSampling(basis; positive_only)
        n = npoints(smpl)
        Id = Matrix{ComplexF64}(I, n, n)
        A = fit_matrix(smpl)
        Random.seed!(187)
        y = randn(ComplexF64, n)
        yr = randn(n)
        if positive_only
            @test size(A) == (length(basis), 2n)
            @test eltype(A) == Float64
            @test A[:, 1:n] ≈ real.(fit(smpl, real(Id); dim=1))
            @test A[:, (n + 1):2n] ≈ real.(fit(smpl, im * Id; dim=1))
            @test fit(smpl, y) ≈ A[:, 1:n] * real(y) + A[:, (n + 1):2n] * imag(y)
            @test fit(smpl, yr) ≈ A[:, 1:n] * yr
            @test fit(smpl, im * yr) ≈ A[:, (n + 1):2n] * yr
            E = SparseIR.eval_matrix(MatsubaraSampling, basis, sampling_points(smpl))
            @test A ≈ pinv(vcat(real(E), imag(E)))
        else
            @test size(A) == (length(basis), n)
            @test eltype(A) == ComplexF64
            @test A * real(Id) ≈ fit(smpl, real(Id); dim=1)
            @test A * (im * Id) ≈ fit(smpl, im * Id; dim=1)
            @test fit(smpl, y) ≈ A * y
            @test fit(smpl, yr) ≈ A * yr
            @test fit(smpl, im * yr) ≈ A * (im * yr)
            E = SparseIR.eval_matrix(MatsubaraSampling, basis, sampling_points(smpl))
            @test A ≈ pinv(E)
        end
    end

    @testset "unsorted sampling_points, positive_only = $positive_only" for positive_only in (
            false, true)
        basis = get_basis(Fermionic(), β, ωmax, ε)
        points = SparseIR.default_matsubara_sampling_points(basis; positive_only)
        unsorted = reverse(points)
        smpl = MatsubaraSampling(basis; positive_only, sampling_points=unsorted)
        @test Int.(sampling_points(smpl)) == Int.(unsorted)
        n = npoints(smpl)
        A = fit_matrix(smpl)
        E = SparseIR.eval_matrix(MatsubaraSampling, basis, sampling_points(smpl))
        Random.seed!(187)
        y = randn(ComplexF64, n)
        if positive_only
            @test A ≈ pinv(vcat(real(E), imag(E)))
            @test fit(smpl, y) ≈ A[:, 1:n] * real(y) + A[:, (n + 1):2n] * imag(y)
        else
            @test A ≈ pinv(E)
            @test fit(smpl, y) ≈ A * y
        end
    end
end
