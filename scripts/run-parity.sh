#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export JAVA_HOME=${JAVA_HOME:-$HOME/.jdks/graalvm-jdk-25}
export PATH=$JAVA_HOME/bin:$PATH
./scripts/build.sh >/dev/null
CP=$(cat target/cp.txt)
RT=$HOME/.sdkman/candidates/scala/3.8.3/maven2/org/scala-lang/scala3-library_3/3.8.3/scala3-library_3-3.8.3.jar:$HOME/.sdkman/candidates/scala/3.8.3/maven2/org/scala-lang/scala-library/3.8.3/scala-library-3.8.3.jar:$HOME/.sdkman/candidates/scala/3.8.3/maven2/org/scala-lang/tasty-core_3/3.8.3/tasty-core_3-3.8.3.jar
exec java --enable-native-access=ALL-UNNAMED -Xmx8g -cp "target/classes:$RT:$CP" org.bytedeco.inferpeak.app.main parity
