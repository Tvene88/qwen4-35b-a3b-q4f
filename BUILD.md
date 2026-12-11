# Building

This replaces the local build scripts of the fork. It is a standard llama.cpp CMake build; the options below are
the ones the released engine was built with. Adjust `CMAKE_CUDA_ARCHITECTURES` to your GPU.

Reference build of the released engine: Windows 11, Visual Studio 2022 Build Tools (MSVC 14.44, x64), CUDA 13.0,
Ninja, `CMAKE_CUDA_ARCHITECTURES=120a-real` (RTX 50-series / Blackwell consumer), shared libraries.

## Windows (CUDA)

Requirements: Visual Studio 2022 (Desktop C++ workload or Build Tools), CUDA Toolkit 12.x or 13.x, CMake >= 3.21,
Ninja (shipped with Visual Studio), Git.

Open an **x64 Native Tools Command Prompt for VS 2022** (or run `vcvars64.bat`), make sure `nvcc` is on `PATH`,
then from the repository root:

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DBUILD_SHARED_LIBS=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real ^
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON ^
  "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" ^
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON ^
  -DGGML_BMI2=ON -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_SSE42=ON -DGGML_OPENMP=ON ^
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build -j 6 --target llama-server llama-perplexity test-backend-ops
```

Binaries and DLLs end up in `build\bin`. Notes:

- If your CPU lacks AVX-512, drop the `GGML_AVX512*` options (or use `-DGGML_NATIVE=ON` for a build that only
  runs on the build machine).
- `GGML_CUDA_FA_QUANTS` must include `q4_0-q4_0` for the `-ctk q4_0 -ctv q4_0` cache used with Q4F.
- The CUDA kernels take long on the first build; set `-j` to what your RAM allows (nvcc jobs are memory-hungry).
- `GGML_LARGE_PAGES` (optional, runtime) needs the "Lock pages in memory" user right (`secpol.msc` > Local
  Policies > User Rights Assignment), then a new logon.
- To run the binaries on another machine without the CUDA Toolkit, ship the CUDA runtime DLLs it needs
  (`cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll`) under the NVIDIA CUDA EULA redistribution terms.
- Set `-DLLAMA_BUILD_NUMBER=<n>` if you want a fixed build number in `--version`.

## Linux (CUDA)

Requirements: GCC >= 11 or Clang, CMake >= 3.21, Ninja (optional), CUDA Toolkit 12.x or 13.x.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_CUDA_ARCHITECTURES=native \
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" \
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build -j "$(nproc)" --target llama-server llama-perplexity test-backend-ops
```

`CMAKE_CUDA_ARCHITECTURES=native` builds for the GPU in the machine; use an explicit list (e.g. `89-real;120a-real`)
to build for other GPUs. The large-page option is Windows-only; on Linux use transparent huge pages as usual.

## CPU only

Leave out the `GGML_CUDA*` options. Q4F needs about 34.7 GB (32.3 GiB) for the two weight shards plus the KV cache, so a CPU build is
practical only with a small `-c` and enough RAM.

## Tests

```sh
build/bin/test-backend-ops -o TOP_K          # needs a CUDA build; includes the tied-key indexer shapes of the deterministic top-k
ctest --test-dir build -R chip               # fork unit tests of the chip hook parser/stream, no model needed
```

The opt-in self-checks (`LLAMA_KPOOL_VERIFY=1`, `LLAMA_MTP_STORE_ONLY_VERIFY=1`) run inside `llama-server` with
a model loaded; see README.md.

## Web UI

`-DLLAMA_BUILD_UI=OFF` builds the server without the embedded web UI (the API works as usual). With
`LLAMA_BUILD_UI=ON` the build downloads the prebuilt UI assets that match the build number from the upstream
Hugging Face bucket, as in upstream llama.cpp.
