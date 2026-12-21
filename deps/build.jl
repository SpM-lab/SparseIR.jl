using Pkg
using Libdl: dlext
using RustToolChain: cargo

const DEV_DIR::String = joinpath(dirname(dirname(@__DIR__)), "sparse-ir-rs")

# Check if the sparse-ir-rs directory exists locally; if not, do nothing.
# If it exists, build sparse-gf-capi and copy its library to deps/ as
# libsparse_ir_capi.<ext>, the legacy name the local loader expects.
if isdir(DEV_DIR)
    cd(DEV_DIR) do
        run(`$(cargo()) build --release -p sparse-gf-capi --features system-blas`)
    end
    libsparseir_path = joinpath(DEV_DIR, "target", "release", "libsparse_gf_capi.$(dlext)")
    # Keep the filename expected by the local library loader.
    cp(libsparseir_path, joinpath(@__DIR__, "libsparse_ir_capi.$(dlext)"); force=true)

    cd(joinpath(dirname(@__DIR__), "utils")) do
        run(`$(Base.julia_cmd()) --project generate_C_API.jl`)
    end
end
