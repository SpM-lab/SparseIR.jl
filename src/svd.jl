const T_MAX = Float64x2

# SVD of an SVE block in Float64 (Float64x2 blocks go through tsvd_aca)
function compute_svd(A::AbstractMatrix; strategy=:default)
    if strategy === :default
        u, s, v = tsvd(A)  # only the numerical rank is kept anyway
    elseif strategy === :accurate
        u, s, v = svd(A; alg=QRIteration())
    else
        throw(DomainError(strategy, "unknown strategy"))
    end

    return u, s, v
end
