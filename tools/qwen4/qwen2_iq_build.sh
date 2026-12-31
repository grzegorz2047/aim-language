#!/bin/sh
# Linux x86-64. Build clean, from an existing, pinned llama.cpp source tree.
# No downloads, network access or changes to the caller's checkout.
set -eu
[ "$#" -eq 2 ] || { echo "usage: $0 llama.cpp-source new-directory" >&2; exit 2; }
src=$(realpath "$1")
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir "$2"
out=$(realpath "$2")
cd "$out"
cmake -S "$src" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=ON
cmake --build build --parallel "${JOBS:-4}" --target llama
"${CXX:-g++}" -O3 -std=c++17 -I"$src/include" -I"$src/ggml/include" "$here/qwen2_llama32.cpp" \
    -Lbuild/bin -Wl,-rpath,'$ORIGIN/build/bin' -lllama -lggml -lggml-base -o ref
"${CXX:-g++}" -O3 -std=c++17 -march=native -I"$src/ggml/src" -I"$src/ggml/include" \
    "$here/qwen2_iq32.cpp" -Lbuild/bin -Wl,-rpath,'$ORIGIN/build/bin' -lggml-cpu -lggml-base -o native
"${CXX:-g++}" -O3 -std=c++17 -march=native -I"$src/ggml/src" -I"$src/ggml/include" \
    "$here/qwen2_iq_test.cpp" -Lbuild/bin -Wl,-rpath,'$ORIGIN/build/bin' -lggml-cpu -lggml-base -o iq-test
