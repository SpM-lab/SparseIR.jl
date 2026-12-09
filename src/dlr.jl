# The DLR function of a pole ω is u(τ) = -K(τ, ω) for the kernel K the basis expands,
# and its transform û(iν) = pole_weight(K, stat, β, ω) / (iν - ω).
pole_weight(::LogisticKernel, ::Fermionic, β, ω) = one(ω)
pole_weight(::LogisticKernel, ::Bosonic, β, ω) = tanh(β / 2 * ω)
pole_weight(::RegularizedBoseKernel, ::Bosonic, β, ω) = ω
function pole_weight(kernel::AbstractKernel, stat::Statistics, β, ω)
    throw(ArgumentError("DLR is not implemented for $(typeof(kernel)) and $(typeof(stat))"))
end

# û(0) of a pole at ω = 0, where pole_weight / (iν - ω) is 0/0
zero_pole_limit(::AbstractKernel, ::Fermionic, β) = NaN  # iν ≠ 0 for fermions
zero_pole_limit(::LogisticKernel, ::Bosonic, β) = -β / 2
zero_pole_limit(::RegularizedBoseKernel, ::Bosonic, β) = -1.0

struct MatsubaraPoles{S<:Statistics}
    β::Float64
    poles::Vector{Float64}
    weights::Vector{Float64}
    zero_limit::Float64
    function MatsubaraPoles{S}(β::Real, poles::Vector{<:Real},
            kernel::AbstractKernel=LogisticKernel(β * maximum(abs, poles; init=0.0))
    ) where {S<:Statistics}
        weights = [pole_weight(kernel, S(), β, ω) for ω in poles]
        new{S}(β, poles, weights, zero_pole_limit(kernel, S(), β))
    end
end

function MatsubaraPoles(stats::Statistics, β::Real, poles::Vector{<:Real}, kernel...)
    MatsubaraPoles{typeof(stats)}(β, poles, kernel...)
end

function (mp::MatsubaraPoles{S})(n::MatsubaraFreq{S}) where {S}
    iν = valueim(n, mp.β)
    return [iszero(Int(n)) && iszero(ω) ? complex(mp.zero_limit) : w / (iν - ω)
            for (w, ω) in zip(mp.weights, mp.poles)]
end

function (mp::MatsubaraPoles{S})(n::AbstractVector{MatsubaraFreq{S}}) where {S}
    mapreduce(mp, hcat, n)
end
(mp::MatsubaraPoles)(n::AbstractVector{<:Integer}) = mp(MatsubaraFreq.(n))

struct TauPoles{S<:Statistics,K<:AbstractKernel}
    β::Float64
    poles::Vector{Float64}
    ωmax::Float64
    kernel::K  # the basis kernel, reduced to Λ = β ωmax with ωmax = max |poles|
    function TauPoles{S}(β::Real, poles::Vector{<:Real},
            kernel::AbstractKernel=LogisticKernel(0.0)) where {S<:Statistics}
        ωmax = maximum(abs, poles)
        reduced = typeof(kernel)(β * ωmax)
        new{S,typeof(reduced)}(β, poles, ωmax, reduced)
    end
end

function TauPoles(stats::Statistics, β::Real, poles::Vector{<:Real}, kernel...)
    TauPoles{typeof(stats)}(β, poles, kernel...)
end

function (tp::TauPoles)(τ::Vector{<:Real})
    for τ in τ
        0 ≤ τ ≤ tp.β ||
            throw(DomainError(τ, "τ must be in [0, β], found $τ outside of [0, $(tp.β)]]"))
    end

    x = reshape(2τ ./ tp.β .- 1, (1, :))
    y = tp.poles ./ tp.ωmax

    # the reduced kernel is K(τ, ω) / ωmax^ypower
    .-(tp.ωmax^ypower(tp.kernel) .* tp.kernel.(x, y))
end

"""
    DiscreteLehmannRepresentation <: AbstractBasis

Discrete Lehmann representation (DLR) with poles selected according to extrema of IR.

This class implements a variant of the discrete Lehmann representation (`DLR`) [1](https://doi.org/10.48550/arXiv.2110.06765). Instead
of a truncated singular value expansion of the analytic continuation kernel ``K`` like the IR,
the discrete Lehmann representation is based on a "sketching" of ``K``. The resulting basis
is a linear combination of discrete set of poles on the real-frequency axis, continued to the
imaginary-frequency axis:

     G(iv) == sum(a[i] / (iv - w[i]) for i in range(L))

Warning
The poles on the real-frequency axis selected for the DLR are based on a rank-revealing
decomposition, which offers accuracy guarantees. Here, we instead select the pole locations
based on the zeros of the IR basis functions on the real axis, which is a heuristic. We do not
expect that difference to matter, but please don't blame the DLR authors if we were wrong :-)
"""
struct DiscreteLehmannRepresentation{S<:Statistics,B<:AbstractBasis{S},T<:AbstractFloat,
    FMAT<:SVD} <: AbstractBasis{S}
    basis  :: B
    poles  :: Vector{T}
    u      :: TauPoles{S}
    uhat   :: MatsubaraPoles{S}
    fitmat :: Matrix{Float64}
    matrix :: FMAT
end

function DiscreteLehmannRepresentation(b::AbstractBasis,
        poles=default_omega_sampling_points(b))
    u = TauPoles(statistics(b), β(b), poles, kernel(b))
    uhat = MatsubaraPoles(statistics(b), β(b), poles, kernel(b))

    # Fitting matrix from IR
    fitmat = -b.s .* b.v(poles)

    # Now, here we *know* that fitmat is ill-conditioned in very particular way:
    # it is a product A * B * C, where B is well conditioned and A, C are scalings.
    DiscreteLehmannRepresentation(b, poles, u, uhat, fitmat, svd(fitmat; alg=QRIteration()))
end

function Base.show(io::IO, ::MIME"text/plain", dlr::DiscreteLehmannRepresentation)
    print(io, "DiscreteLehmannRepresentation for $(dlr.basis) with poles at $(dlr.poles)")
end

Base.length(dlr::DiscreteLehmannRepresentation) = length(dlr.poles)
Base.size(dlr::DiscreteLehmannRepresentation) = (length(dlr),)

β(dlr::DiscreteLehmannRepresentation) = β(dlr.basis)
ωmax(dlr::DiscreteLehmannRepresentation) = ωmax(dlr.basis)
Λ(dlr::DiscreteLehmannRepresentation) = Λ(dlr.basis)

sampling_points(dlr::DiscreteLehmannRepresentation) = dlr.poles
significance(dlr::DiscreteLehmannRepresentation) = ones(size(dlr))
accuracy(dlr::DiscreteLehmannRepresentation) = accuracy(dlr.basis)

function default_tau_sampling_points(dlr::DiscreteLehmannRepresentation)
    default_tau_sampling_points(dlr.basis)
end
function default_matsubara_sampling_points(dlr::DiscreteLehmannRepresentation; kwargs...)
    default_matsubara_sampling_points(dlr.basis; kwargs...)
end
iswellconditioned(::DiscreteLehmannRepresentation) = false

"""
    from_IR(dlr::DiscreteLehmannRepresentation, gl::AbstractArray, dims=1)

From IR to DLR. `gl``: Expansion coefficients in IR.
"""
function from_IR(dlr::DiscreteLehmannRepresentation, gl::AbstractArray, dims=1)
    mapslices(sl -> dlr.matrix \ sl, gl; dims)
end

"""
    to_IR(dlr::DiscreteLehmannRepresentation, g_dlr::AbstractArray, dims=1)

From DLR to IR. `g_dlr``: Expansion coefficients in DLR.
"""
function to_IR(dlr::DiscreteLehmannRepresentation, g_dlr::AbstractArray, dims=1)
    mapslices(sl -> dlr.fitmat * sl, g_dlr; dims)
end
