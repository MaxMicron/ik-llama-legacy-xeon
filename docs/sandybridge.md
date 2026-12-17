# AVX1 inference on a dual Xeon E5-2667

This profile targets the first-generation E5-2667, 6 cores per socket, 2 sockets and 24 logical CPUs. It assumes Linux x86-64, AVX with OS support, SSSE3, SSE4.1 and the rest of the Sandy Bridge instruction set. The tested configuration has 192 GB of DDR3 and one NUMA node per socket. Verify CPU numbering with `lscpu -e=CPU,CORE,SOCKET,NODE` before using the masks below.

## Build on Unraid

Use a dedicated directory on a cache pool with space for a 32.9 GB model, build context and logs. Check Docker image storage separately. Run from the repository root. Building uses the local Docker daemon and BuildKit. No registry login is needed for the public base image.

```bash
git clone --depth 1 https://github.com/MaxMicron/ik-llama-legacy-xeon.git
cd ik-llama-legacy-xeon
rev=$(git rev-parse --short HEAD)
docker build --build-arg JOBS=3 --build-arg IK_XEON_REVISION="$rev" \
    -f docker/Dockerfile.sandybridge -t ik-llama-legacy-xeon:sandybridge .
```

The image builds the CLI, server, benchmark and numerical test. Its build runs five tests and scans all four binaries. The runtime uses UID 99, GID 100. It includes the [MIT license](../LICENSE) and [original credits](../AUTHORS). It has no model weights. There is no automatic pull of a prebuilt application image.

### Model

Use the first shard of [ggml-org/Qwen4-35B-A3B-GGUF at 3491e7c](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06). All three files must be together. Check the model publisher's terms for your use. The following optional command downloads the Q4_K_M variant, resumes partial files, and checks SHA-256 against pinned hashes. The default transfer limit is 9 MiB/s. Reuse an existing verified copy by setting `dir` and `model` directly.

```bash
dir="$(cd .. && pwd)/models"
RATE=9M scripts/xeon/fetch-qwen4.sh "$dir"
model="$dir/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
```

Only mount a dedicated model directory. The image user needs directory search permission and read access to each shard. Never mount the Docker socket or all of appdata in the inference container.

### Check the server without opening a port

This starts one disposable container, checks health on its own loopback interface, asks a one-word question through the chat API, and exits. The optional `jq` check expects “Paris”. This checks the request path. It cannot establish model quality. The server log goes to stderr.

```bash
set -o pipefail
docker run --rm -i --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=128m \
    --cpuset-cpus 0-11 --cpu-shares 128 --memory 80g \
    --mount "type=bind,src=$dir,dst=/models,readonly" \
    --entrypoint timeout ik-llama-legacy-xeon:sandybridge 300 \
    bash -s -- "/models/${model##*/}" 12 < scripts/xeon/smoke-server.sh \
    | jq -er '.choices[0].message.content | select(test("Paris"; "i"))'
```

### Compare CPU placement

```bash
scripts/xeon/bench-unraid.sh "$model" ../results
CASES=smt scripts/xeon/bench-unraid.sh "$model" ../results-smt
```

The script requires Bash, Docker, `lscpu` and `jq`. Each run needs a new output directory. It uses the caller's allowed online CPUs. To reserve cores, start the script under `taskset -c` with the CPUs you want to use. CPU shares and nice level 15 favour other workloads under contention. A benchmark can still compete for memory bandwidth and power. Choose a quiet period.

| Case | CPU selection on this host | Inference workers |
| --- | --- | --- |
| `socket` | 0–5, one thread per core on the first available node | 6 pinned |
| `pinned` | 0–11, one thread per core | 12 pinned with `-cr` |
| `distribute` | 0–11, same physical cores | 12 using `--numa distribute` |
| `smt` | 0–23, both siblings per core | 24 pinned, opt-in |

The default runs the first three cases sequentially with `PP=64 TG=32 REPS=3 FA=1 MMAP=1 MEMORY=80g`. Each case uses `-ngl 0 -b 128 -ub 64` and warm-up. Prompt processing and generation are separate synthetic workloads. Generation starts at an empty context. Longer conversations will differ. Change `MMAP=0` to compare loading into anonymous memory if you have enough free RAM. Results include per-case JSON, diagnostic logs, a topology snapshot and `summary.tsv`. Review raw samples and standard deviations before drawing conclusions.

`--numa distribute` controls worker affinity. It does not guarantee interleaved pages. The page cache, first touch and automatic NUMA balancing affect results. The script leaves kernel parameters, process priorities of other services, page caches and Docker configuration alone.

### Compare the two kernel pairs

Keep the source, weights, CPU masks and context fixed. The reference option reuses the compatibility work with scalar Q8_K conversion and the old AVX Q4_K dot. It isolates this pair of changes. Unmodified [upstream 131e317](https://github.com/ikawrakow/ik_llama.cpp/commit/131e3178fdcb123f0a7239ad09824fc3478df549) fails to compile for this target.

```bash
docker build -f docker/Dockerfile.sandybridge --build-arg REFERENCE=ON \
    --build-arg IK_XEON_REVISION="$rev" -t ik-llama-legacy-xeon:reference .
CASES=pinned IMAGE=ik-llama-legacy-xeon:reference scripts/xeon/bench-unraid.sh "$model" ../ref
CASES=pinned scripts/xeon/bench-unraid.sh "$model" ../opt
docker run --rm --network none --read-only --tmpfs /tmp --memory 1g \
    --cpuset-cpus 3 --entrypoint nice ik-llama-legacy-xeon:sandybridge -n 15 test-sandybridge --bench
```

The kernel test alternates the implementations on 16 cached rows of 2,048 values, discards one warm-up and reports the median of nine rounds of 16,384 calls. A faster dot product only accelerates part of a token step.

## Native development

Install GCC, CMake, Ninja and binutils. Use a fresh build directory since the profile overrides cached ISA and backend flags. The helper builds the same release targets as Docker and optionally runs the numerical test under QEMU's SandyBridge CPU model.

```bash
JOBS=3 scripts/xeon/build-test.sh build-sandybridge
cmake -S . -B build-snb-san -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_SANDYBRIDGE=ON -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_SANITIZE_ADDRESS=ON -DLLAMA_SANITIZE_UNDEFINED=ON
cmake --build build-snb-san --parallel 3 --target test-sandybridge
UBSAN_OPTIONS=halt_on_error=1 build-snb-san/bin/test-sandybridge
```

## Compatibility audit

- The CMake profile disables native tuning, AVX2, FMA, F16C, BMI1/2, AVX-512 and GPU paths. The full upstream IQK matrix and flash-attention implementations assume newer instructions. This build keeps the expert scheduler and replaces the matrix backend. The generic CPU attention path remains available. A disassembly screen catches common incompatible instructions including optional sampling functions that use per-function target attributes. The screen is a supplement to real CPU testing.
- Standard Q2_K through Q6_K use ordinary Q8_K activation rows. The AVX1 conversion preserves signed extrema, handles zeros and packs in 128-bit halves. Q4_K combines bounded partial sums before scaling. Q3_K reads packed scales through `memcpy` to avoid alignment faults in the C abstract machine. Q8_K tails are bounded to the compact layout.
- Dense and expert matrix products reuse each weight row across up to four prompt tokens. Tests compare dot products against double-precision accumulations of decoded inputs. They cover non-monotonic expert mappings, merged gates, ties, padded strides, 1- and 4-worker graphs, sigmoid tails and recurrent state updates. IQ4_NL table lookups and BF16 projections have dedicated SIMD paths for this model.
- Qwen4 uses the upstream `qwen4exp` graph. This profile uses the explicit sparse indexer, an AVX1 DeltaNet kernel for 64- and 128-wide heads and pre-normalized queries and keys. Worker placement respects the inherited CPU mask and restores it after execution.
- Standard F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K–Q6_K and IQ4_NL are the intended matrix layouts. Unsupported quantized weights are rejected at load. Leave `-rtr` off. Interleaved quants, trellis encoding, IQK flash attention, `--numa shard`, GPU offload, speculative decoding, long contexts, multiple users and multimodal inputs are outside this validation.

This work builds on Iwan Kawrakow and the ik_llama.cpp, llama.cpp and ggml contributors. The original MIT notices and author list are unchanged.
