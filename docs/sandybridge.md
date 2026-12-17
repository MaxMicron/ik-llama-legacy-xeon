# AVX1 inference on a dual Xeon E5-2667

This profile targets the first-generation E5-2667 with 6 cores per socket, 2 sockets and 24 logical CPUs. It assumes Linux x86-64, AVX with OS support, SSSE3, SSE4.1 and the rest of the Sandy Bridge instruction set. The tested configuration has 192 GB of DDR3 and one NUMA node per socket. Verify CPU numbering with `lscpu -e=CPU,CORE,SOCKET,NODE` before using the masks below.

See [measured results](#measured-results) for per-socket throughput, kernel comparisons and remaining issues.

## Build on Unraid

Use a dedicated directory on a cache pool with space for a 32.9 GB model, build context and logs. Check Docker image storage separately. Start in the directory where you want to keep the repository and its sibling `models` directory. Building uses the local Docker daemon and BuildKit.

```bash
git clone --depth 1 https://github.com/MaxMicron/ik-llama-legacy-xeon.git
cd ik-llama-legacy-xeon
rev=$(git rev-parse --short HEAD)
docker build --build-arg JOBS=3 --build-arg IK_XEON_REVISION="$rev" \
    -f docker/Dockerfile.sandybridge -t ik-llama-legacy-xeon:sandybridge .
```

The image builds the CLI, server, benchmark and numerical test. Its build runs five tests and scans all four binaries. The runtime uses UID 99, GID 100. It includes the [MIT license](../LICENSE) and [original credits](../AUTHORS). Model weights stay outside the image.

### Model

Use the first shard of [ggml-org/Qwen4-35B-A3B-GGUF at 3491e7c](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06). All three files must be together. Check the model publisher's terms for your use. The following optional command downloads the Q4_K_M variant, resumes partial files, and checks SHA-256 against pinned hashes. The default transfer limit is 9 MiB/s. Reuse an existing verified copy by setting `dir` and `model` directly.

```bash
dir="$(cd .. && pwd)/models"
RATE=9M scripts/xeon/fetch-qwen4.sh "$dir"
model="$dir/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
```

Only mount a dedicated model directory. The image user needs directory search permission and read access to each shard. Never mount the Docker socket or all of appdata in the inference container.

### Check the server without opening a port

The launcher looks for `models` beside the repository. To override it, pass a dedicated model directory as the second argument. Each check starts a disposable container with networking disabled, waits for a healthy server on its internal loopback interface, makes a chat request and exits. It uses `jq` to check the answer and writes the response JSON to stdout. Diagnostics go to stderr. Run one check at a time.

```bash
scripts/xeon/run-unraid.sh check
scripts/xeon/run-unraid.sh primes
scripts/xeon/run-unraid.sh recall
```

`check` expects Paris and `primes` checks the first eight prime numbers. The longer `recall` test places an inspection code near the start, adds 140 unrelated log entries, then asks the model to retrieve the code. It verifies the answer and the prompt length. These checks exercise the inference path without establishing general model quality.

### Run the server on demand

The command below stays in the foreground and publishes the API only on the Unraid host at `http://127.0.0.1:18080/v1`. To change the host port, prefix the command with `PORT=18081`. Stop with Ctrl+C. The image expects the Q4_K_M shard names above. It uses a single 4,096-token slot, 12 workers, CPU inference, Jinja chat formatting and reasoning disabled.

```bash
scripts/xeon/run-unraid.sh serve
```

The [launcher](../scripts/xeon/run-unraid.sh) uses `CPUS=0-11`, `MEMORY=80g`, CPU shares of 128, a read-only root filesystem, no added privileges and no automatic restart. On a host with different CPU numbering, set `CPUS` to the 12 physical CPU IDs from `lscpu`. In the Unraid Docker editor use the local image, a read-only path to `/models`, bridge networking, the CPU selection and a loopback-only port mapping in Extra Parameters. Leave privileged mode and automatic updates off for this locally built image. The image has no API key configured. Keep it local unless you provision authentication and access controls.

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

The default runs the first three cases sequentially with `PP=64 TG=32 REPS=3 FA=1 MMAP=0 MEMORY=80g`. Each case uses `-ngl 0 -b 128 -ub 64` and warm-up. Prompt processing and generation are separate synthetic workloads. Generation starts at an empty context. Longer conversations will differ. Results include per-case JSON, diagnostic logs, a topology snapshot and `summary.tsv`. Review raw samples and standard deviations before drawing conclusions.

With `--no-mmap --numa distribute`, the loader uses two temporary threads on the allowed nodes to fault in opposite halves of large, contiguous CPU matrices. Each half of an even-sized worker team reads the matching rows. This uses Linux `MADV_POPULATE_WRITE` where available. Look for `Sandy Bridge dense prefault` in server logs. The reported bytes count requests accepted by the kernel. Linux retains control over actual placement. Dynamic expert tensors and the indexed embedding table use normal loading. Mapping, locked buffers, direct I/O, single-node CPU masks and unsupported kernels bypass this placement pass.

The default copies the model into RAM during startup. Allow room for the weights, KV cache, working buffers, file cache and other services. With less free memory, compare `MMAP=1` in the benchmark or remove `--no-mmap` from the server arguments. Memory-mapped files can reside mostly on one NUMA node. The script does not change kernel parameters, drop caches, or change other containers.

The GCC image sets `OMP_WAIT_POLICY=PASSIVE` with `GOMP_SPINCOUNT=30000` to bound waiting at short barriers. To measure immediate sleep, set `GOMP_SPINCOUNT=0`. To try libgomp's active default in the benchmark, set `OMP_WAIT_POLICY=ACTIVE` and leave `GOMP_SPINCOUNT` unset. Active waiting can keep CPU usage high after a request.

### Compare the optimized kernels with their references

Keep the source, weights, CPU masks and context fixed. The reference option retains the compatibility work and uses scalar Q8_K conversion plus the original AVX Q4_K and Q8_0 dots. It isolates the effect of these three kernels. Unmodified [upstream 131e317](https://github.com/ikawrakow/ik_llama.cpp/commit/131e3178fdcb123f0a7239ad09824fc3478df549) fails to compile for this target.

```bash
docker build -f docker/Dockerfile.sandybridge --build-arg REFERENCE=ON \
    --build-arg IK_XEON_REVISION="$rev" -t ik-llama-legacy-xeon:reference .
CASES=distribute IMAGE=ik-llama-legacy-xeon:reference scripts/xeon/bench-unraid.sh "$model" ../ref
CASES=distribute scripts/xeon/bench-unraid.sh "$model" ../opt
docker run --rm --network none --read-only --tmpfs /tmp --memory 1g \
    --cpuset-cpus 3 --entrypoint nice ik-llama-legacy-xeon:sandybridge -n 15 test-sandybridge --bench
```

The kernel test alternates the implementations on 16 cached rows of 2,048 values, discards one warm-up and reports the median of nine rounds of 16,384 calls. A faster dot product only accelerates part of a token step.

## Measured results

On December 17, 2026, the tests ran on an HP DL380p Gen8 with two Xeon E5-2667 CPUs at 2.90 GHz, 192 GB of DDR3, two NUMA nodes, Unraid 7.4.0 and Docker 29.8.2. The [tested code](https://github.com/MaxMicron/ik-llama-legacy-xeon/commit/2ad6b63eb98600435fd738fec36bcbdfe5adda5b) ran CPU-only with the three SHA-256-verified Qwen4-35B-A3B Q4_K_M shards above. The loader identified `qwen4exp` with 40 layers and 8 of 256 experts selected per token. It counted the large per-layer embedding table in the 55.52 billion stored parameters. The tensor data occupied 30.63 GiB.

The table shows mean tokens/s ± sample standard deviation across three runs after warm-up. [Individual samples and settings](sandybridge-results.json) include elapsed times in nanoseconds. These were sequential, synthetic `llama-bench` tests with normal background services running. They exclude model loading. PP64 measures a 64-token prompt and TG32 measures 32 successive single-token decodes from an empty context. The tests used a batch of 128, microbatch of 64, F16 KV, CPU attention, no memory mapping, and the bounded OpenMP wait settings above. The benchmark process peaked at about 30.82 GiB resident. File cache and other processes need additional RAM.

| Workers and placement | PP64 tokens/s | TG32 tokens/s |
| --- | ---: | ---: |
| 6 pinned, one socket | 14.10 ± 0.06 | 2.2521 ± 0.0001 |
| 12 pinned, both sockets | 24.46 ± 1.00 | 2.81 ± 0.25 |
| 12 distributed, both sockets | 24.40 ± 1.20 | 2.85 ± 0.10 |
| 12 distributed, reference kernels | 22.89 ± 0.67 | 2.85 ± 0.10 |

**Start with 12 physical cores and `--numa distribute --no-mmap`.** This processed prompts 73% faster and generated 26% faster than six pinned workers on one socket. The two 12-core placement results overlap. Three runs give too little evidence to declare a winner between them. Use the six-core mask when reserving the second socket matters more than speed.

The optimized distributed build processed prompts 6.6% faster than the matched reference. Generation was essentially unchanged at 2.847 versus 2.851 tokens/s. These are comparisons within the AVX1 port. There is no stock upstream performance baseline on these CPUs. The original AVX-only build failed at compile time, including missing SIMD sigmoid helpers and incompatible trellis code.

### Chat and longer inputs

An uncached **2,753-token** prompt took **193.54 seconds** to process at 14.22 tokens/s in the 4,096-token server slot. The model returned the correct inspection code, `MAPLE-731`, after 140 unrelated entries. This exercised the sparse attention path above the model's 2,048-token selection budget. The server reported 2.82 tokens/s for the seven completion tokens. This is a single recall check. For a 27-token answer listing prime numbers, the optimized server reported 3.05 tokens/s and the reference reported 2.98. Both requests used temperature zero with reasoning disabled. Use the repeated TG32 results to compare builds.

### Kernel timings

| One core, 2,048 values | Reference ns/row | Optimized ns/row | Speedup |
| --- | ---: | ---: | ---: |
| Q8_K conversion | 3,868.60 | 1,026.06 | 3.77× |
| Q4_K × Q8_K | 193.05 | 156.09 | 1.24× |
| Q8_0 × Q8_0 | 285.26 | 218.21 | 1.31× |

### Why these defaults

In an [earlier run](https://github.com/MaxMicron/ik-llama-legacy-xeon/commit/a523e42ea5c3f88a82e9f4325e2f9cb35e4609f3), 12 pinned workers generated 1.79 tokens/s with mapped weights and immediate sleep. Active waiting raised this to 2.28 tokens/s. Loading weights into RAM with active waiting brought it to 2.52 tokens/s. These tuning runs preceded the Q8_0 and loader changes. A mapped run had over 99% of the observed model pages on one node. The container could not request memory interleaving with `numactl`. The final loader logged 1,543.1 MiB of successful dense prefault requests on each node. We left Linux automatic NUMA balancing enabled and kept Docker's normal security restrictions.

### Correctness and limits

- The optimized server answered the capital question with “Paris”. Both default image commands returned the same first eight primes in order. Their server processes accumulated zero additional CPU ticks during a two-second idle check after the response.
- Both Docker builds passed five targeted tests covering the AVX1 backend, Mamba2, CPU affinity, sampling history and the n-gram cache. Both passed the disassembly screen for all four executables. The numerical test also passed on the physical Xeons, under QEMU's SandyBridge CPU and locally with ASan and UBSan. Leak detection was disabled for the sanitizer run.
- A local release build passed 34 of 35 non-curl CTests. The Phi-4 case in `test-chat-template` expected `<|im_sep|>` and received ChatML line breaks. This also failed on unmodified upstream at 131e317. A separate curl-enabled callback test could not fetch its fixture due to a TLS certificate error. The callback executable passed with the same fixture supplied locally.
- No formal perplexity, sustained-load, power, multi-user, GPU or multimodal measurements were taken. Treat the short benchmark as a starting point for this machine. Check representative prompts and context lengths before sizing a service.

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
- Standard Q2_K through Q6_K use ordinary Q8_K activation rows. The AVX1 conversion preserves signed extrema, handles zeros and packs in 128-bit halves. Q4_K combines bounded partial sums before scaling. Q8_0 combines 32-bit partial sums from two 128-bit halves of each block. Q3_K reads packed scales through `memcpy` to avoid misaligned integer loads. Q8_K tails are bounded to the compact layout.
- Dense and expert matrix products reuse each weight row across up to four prompt tokens. Tests compare dot products against double-precision accumulations of decoded inputs. They cover non-monotonic expert mappings, merged gates, ties, padded strides, 1- and 4-worker graphs, sigmoid tails and recurrent state updates. IQ4_NL table lookups and BF16 projections have dedicated SIMD paths for this model.
- Qwen4 uses the upstream `qwen4exp` graph. This profile uses the explicit sparse indexer, an AVX1 DeltaNet kernel for 64- and 128-wide heads and pre-normalized queries and keys. Worker placement respects the inherited CPU mask and restores it after execution.
- Standard F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K–Q6_K and IQ4_NL are the intended matrix layouts. Unsupported quantized weights are rejected at load. Leave `-rtr` off. Interleaved quants, trellis encoding, IQK flash attention, `--numa shard`, GPU offload, speculative decoding, long contexts, multiple users and multimodal inputs are outside this validation.

This work builds on Iwan Kawrakow and the ik_llama.cpp, llama.cpp and ggml contributors. The original MIT notices and author list are unchanged.
