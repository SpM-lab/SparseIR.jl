# deps

The `build.jl` script provides developer-focused support for building the Rust backend required by `SparseIR.jl`. It assumes that the Rust crate `sparse-ir-rs` is located in the same parent directory as the `SparseIR.jl` package.

After making changes to the Rust code, it is assumed that you will rebuild the Julia package as follows:

```
$ cd path/to/SparseIR.jl
$ ls
src/ utils/ test/ ...
$ julia -e 'using Pkg; Pkg.build()'
```

This process generates `deps/C_API.jl` and copies `libsparse_gf_capi.[dylib|so]` to `deps/libsparse_ir_capi.[dylib|so]`, the filename the local loader expects during `Pkg.test()`.

If `Pkg.build()` finishes successfully but Julia still loads the artifact-provided
library instead of `deps/libsparse_ir_capi.[dylib|so]`, the cause may be Julia's
precompile cache. In that case, remove the compiled cache for `SparseIR` under
`~/.julia/compiled/.../SparseIR` and start a fresh Julia process before testing again.
