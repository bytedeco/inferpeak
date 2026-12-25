#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
JAVA_HOME=${JAVA_HOME:-$HOME/.jdks/graalvm-jdk-25}
NVCC=${NVCC:-$HOME/cuda-local/usr/local/cuda-13.2/bin/nvcc}
export PATH=/usr/bin:/bin:$PATH
CCBIN=${CCBIN:-/usr/bin/g++-13}
CUDA_HOME=$HOME/cuda-local/usr/local/cuda-13.2
mkdir -p src/main/resources/native target/native
$NVCC -ccbin "$CCBIN" -O3 -std=c++17 -arch=sm_89 --use_fast_math -Xcompiler -fPIC -shared \
  -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I"$CUDA_HOME/include" \
  src/main/native/fused_decode.cu -o src/main/resources/native/libinferpeak_fused.so \
  -L"$CUDA_HOME/lib64/stubs" -lcuda -L"$CUDA_HOME/lib64" -lcudart
cp src/main/resources/native/libinferpeak_fused.so target/native/
echo "NATIVE_OK src/main/resources/native/libinferpeak_fused.so"
