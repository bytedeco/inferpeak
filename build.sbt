ThisBuild / organization := "org.bytedeco"
ThisBuild / version := "0.1.0-1.5.14"
ThisBuild / scalaVersion := "3.8.4"

lazy val root = (project in file(".")).settings(
  name := "inferpeak",
  scalacOptions ++= Seq("-deprecation", "-feature", "-unchecked"),
  resolvers ++= Seq(Resolver.mavenLocal),
  libraryDependencies ++= Seq(
    // nativebridge hand-transpiled Rust crates (NO inferrax Rust .so)
    "org.bytedeco" % "tokenizers" % "0.22.1-1.5.14",
    "org.bytedeco" % "tokenizers-native" % "0.22.1-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "sentencepiece" % "0.2.3-1.5.14",
    "org.bytedeco" % "sentencepiece-native" % "0.2.3-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "safetensors" % "0.9.0-1.5.14",
    "org.bytedeco" % "safetensors-native" % "0.9.0-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "hf-hub" % "1.1.0-1.5.14",
    "org.bytedeco" % "hf-hub-native" % "1.1.0-1.5.14" classifier "linux-x86_64",
    // JavaCPP family (tensor/model backend only)
    "org.bytedeco" % "pytorch" % "2.16.0-1.5.14",
    // 2.16: cpu classifier duplicates libtorch_cpu/libc10 -> omit; gpu jar is a superset.
    // onnx/onnxruntime transitive classifiers use a literal ${javacpp.platform.custom}
    // placeholder that can never resolve -> prune at resolution level below.
    ("org.bytedeco" % "pytorch" % "2.16.0-1.5.14").classifier("linux-x86_64-gpu"),
    "org.bytedeco" % "javacpp" % "1.5.14",
    "org.bytedeco" % "javacpp" % "1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "openblas" % "0.3.34-1.5.14",
    "org.bytedeco" % "openblas" % "0.3.34-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "numpy" % "2.5.1-1.5.14",
    "org.bytedeco" % "numpy" % "2.5.1-1.5.14" classifier "linux-x86_64",
    // JavaCPP CUDA presets + redist runtime libs (CUDA 13.3 / cuDNN 9.25, javacpp 1.5.14).
    // These supply libcudart/libcublas/libcudnn/libcusolver/libcusparse/libnccl/libcupti
    // that the PyTorch linux-x86_64-gpu classifier links against on CUDA hosts.
    "org.bytedeco" % "cuda" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "cuda-platform" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "cuda-redist-cublas" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist-cublas" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "cuda-redist-cudnn" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist-cudnn" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "cuda-redist-cusolver" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist-cusolver" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "cuda-redist-cusparse" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist-cusparse" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "cuda-redist-nccl" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist-nccl" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "cuda-redist-npp" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist-npp" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.bytedeco" % "cuda-redist-nvcomp" % "13.3-9.25-1.5.14",
    "org.bytedeco" % "cuda-redist-nvcomp" % "13.3-9.25-1.5.14" classifier "linux-x86_64",
    "org.json" % "json" % "20260814"
  ),
  excludeDependencies ++= Seq(
    ExclusionRule("org.bytedeco", "onnx"),
    ExclusionRule("org.bytedeco", "onnxruntime"),
    ExclusionRule("org.bytedeco", "tritonserver"),
    ExclusionRule("org.bytedeco", "opencv"),
    ExclusionRule("org.bytedeco", "cpython")
  ),
  Compile / run / fork := true,
  Compile / run / connectInput := true,
  javaOptions ++= Seq("--enable-native-access=ALL-UNNAMED", "-Xmx8g")
)

// --- publishLocal (Maven style -> ~/.m2/repository/org/bytedeco/inferpeak/) ---
publishMavenStyle := true
licenses := Seq("MIT" -> url("https://opensource.org/licenses/MIT"))
homepage := Some(url("https://github.com/mullerhai/inferpeak"))
scmInfo := Some(ScmInfo(url("https://github.com/mullerhai/inferpeak"), "https://github.com/mullerhai/inferpeak.git"))
developers := List(Developer(id = "mullerhai", name = "mullerhai", email = "hai710459649@foxmail.com", url = url("https://github.com/mullerhai")))
pomIncludeRepository := { _ => false }
publishTo := Some(Resolver.mavenLocal)
