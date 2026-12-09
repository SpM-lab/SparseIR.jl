@testitem "Aqua.jl" begin
    using Aqua

    Aqua.test_all(SparseIR; piracies=false, ambiguities=false)
end

@testitem "method ambiguities" begin
    # MultiFloats 3 defines `(::Type{T})(x::MultiFloat{T,N}) where {T,N}`, which is
    # formally ambiguous with every untyped one-argument constructor here, but can
    # never be called that way. Ignore only that method.
    catchall(m) = m.module === SparseIR.MultiFloats &&
                  m.sig <: Tuple{Type,SparseIR.MultiFloats.MultiFloat}
    ambiguities = filter(Test.detect_ambiguities(SparseIR; recursive=true)) do (m1, m2)
        !catchall(m1) && !catchall(m2)
    end
    @test isempty(ambiguities)
end
