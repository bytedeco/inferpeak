#!/bin/bash
# Usage: ./scripts/run-example.sh <ChatExample|BatchExample|SchedulerQuantExample> [args...]
set -euo pipefail
cd "$(dirname "$0")/.."
export JAVA_HOME=${JAVA_HOME:-$HOME/.jdks/graalvm-jdk-25}
export PATH=$JAVA_HOME/bin:$HOME/.sdkman/candidates/scala/current/bin:$PATH
NAME=${1:?usage: run-example.sh <ChatExample|BatchExample|SchedulerQuantExample> [args...]}; shift || true
./scripts/build.sh >/dev/null
mkdir -p target/example-classes
scalac -classpath "target/classes:$(cat target/cp.txt)" -d target/example-classes examples/*.scala
CP=$(cat target/cp.txt)
RT=$HOME/.sdkman/candidates/scala/3.8.3/maven2/org/scala-lang/scala3-library_3/3.8.3/scala3-library_3-3.8.3.jar:$HOME/.sdkman/candidates/scala/3.8.3/maven2/org/scala-lang/scala-library/3.8.3/scala-library-3.8.3.jar:$HOME/.sdkman/candidates/scala/3.8.3/maven2/org/scala-lang/tasty-core_3/3.8.3/tasty-core_3-3.8.3.jar
if [ "$NAME" = "SchedulerQuantExample" ]; then
  exec java --enable-native-access=ALL-UNNAMED -Xmx8g -cp "target/example-classes:target/classes:$RT:$CP" org.bytedeco.inferpeak.examples.$NAME "$@"
fi
L=$HOME/.javacpp/cache/pytorch-2.16.0-1.5.14-linux-x86_64-gpu.jar/org/bytedeco/pytorch/linux-x86_64-gpu
[ -f "$L/libcupti.so.13" ] && export LD_PRELOAD="$L/libcupti.so.13:/usr/lib/x86_64-linux-gnu/libmpi.so.40"
CUDA_DIRS=""
for a in cuda-redist-cudnn cuda-redist-cublas cuda-redist cuda-redist-cusolver cuda-redist-cusparse cuda-redist-nccl cuda-redist-npp cuda-redist-nvcomp cuda; do
  for d in "$HOME"/.javacpp/cache/${a}-13.3-9.25-1.5.14-*-linux-x86_64.jar "$HOME"/.javacpp/cache/${a}-13.3-9.25-1.5.14-linux-x86_64.jar; do
    [ -d "$d/org/bytedeco/cuda/linux-x86_64" ] && CUDA_DIRS="$CUDA_DIRS:$d/org/bytedeco/cuda/linux-x86_64"
  done
done
export LD_LIBRARY_PATH=$L:$CUDA_DIRS:/usr/lib/x86_64-linux-gnu/openmpi/lib:$HOME/.javacpp/cache/tokenizers-0.22.1-1.5.14-linux-x86_64.jar/org/bytedeco/tokenizers/linux-x86_64
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
exec java --enable-native-access=ALL-UNNAMED -Xmx8g -Djava.library.path="$LD_LIBRARY_PATH" -cp "target/example-classes:target/classes:$RT:$CP" org.bytedeco.inferpeak.examples.$NAME "$@"
