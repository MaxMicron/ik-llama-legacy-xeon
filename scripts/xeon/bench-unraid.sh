#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run one short CPU-only test at a time. No host policy or service changes.
set -euo pipefail
export LC_ALL=C
umask 077
fail() { echo "$*" >&2; exit 2; }
(( $# == 1 || $# == 2 )) || fail "usage: $0 first-shard.gguf [new-results-directory]"
for bin in docker lscpu jq realpath awk; do
    command -v "$bin" >/dev/null || fail "missing $bin"
done
model=$(realpath -e -- "$1")
[[ -s "$model" && -f "$model" && "$model" == *.gguf && "$model" != *,* ]] ||
    fail "expected a nonempty GGUF file in a path without commas"
dir=$(dirname -- "$model")
[[ $dir != / ]] || fail "use a dedicated model directory"
out=${2:-xeon-$(date -u +%Y%m%dT%H%M%SZ)}
image=${IMAGE:-ik-llama-legacy-xeon:sandybridge}
pp=${PP:-64}
tg=${TG:-32}
reps=${REPS:-3}
fa=${FA:-1}
mmap=${MMAP:-0}
wait_policy=${OMP_WAIT_POLICY:-PASSIVE}
[[ $wait_policy == PASSIVE || $wait_policy == ACTIVE ]] || fail "OMP_WAIT_POLICY must be PASSIVE or ACTIVE"
spin=${GOMP_SPINCOUNT:-30000}
[[ $spin =~ ^[0-9]+$ ]] || fail "GOMP_SPINCOUNT must be a nonnegative integer"
wait_args=(--env "OMP_WAIT_POLICY=$wait_policy" --env "GOMP_SPINCOUNT=$spin")
if [[ $wait_policy == ACTIVE && -z ${GOMP_SPINCOUNT:-} ]]; then
    # Remove the image's bounded spin count when testing libgomp's ACTIVE policy.
    wait_args=(--env OMP_WAIT_POLICY=ACTIVE --env GOMP_SPINCOUNT)
    spin=runtime-default
fi
read -ra cases <<< "${CASES:-socket pinned distribute}"
for value in "$pp" "$tg" "$reps"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || fail "PP, TG and REPS must be positive integers"
done
[[ $fa =~ ^[01]$ && $mmap =~ ^[01]$ ]] || fail "FA and MMAP must be 0 or 1"
(( ${#cases[@]} )) || fail "no cases"
for name in "${cases[@]}"; do
    case $name in socket|pinned|distribute|smt) ;; *) fail "unknown case $name" ;; esac
done

# Use only online CPUs allowed to the caller. Core IDs can repeat on another node.
allowed=$(awk '/^Cpus_allowed_list:/ { print $2 }' /proc/self/status)
topology=$(lscpu -b -p=CPU,CORE,NODE | awk -F, -v allowed="$allowed" '
    BEGIN {
        n=split(allowed, ranges, ",")
        for (i=1; i<=n; i++) {
            size=split(ranges[i], r, "-")
            for (j=r[1]+0; j<=r[size]+0; j++) ok[j]=1
        }
    }
    /^[0-9]/ && ($1 in ok) && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ {
        print $1, $2, $3
    }
')
[[ -n $topology ]] || fail "no usable NUMA topology"
declare -A seen=() nodes=()
first=
socket=() physical=() logical=()
while read -r cpu core node; do
    logical+=("$cpu")
    nodes[$node]=1
    first=${first:-$node}
    if [[ ! -v seen[$node,$core] ]]; then
        seen[$node,$core]=1
        physical+=("$cpu")
        if [[ $node == "$first" ]]; then socket+=("$cpu"); fi
    fi
done <<< "$topology"
if [[ " ${cases[*]} " == *" distribute "* ]] && (( ${#nodes[@]} < 2 )); then
    fail "distribute needs multiple allowed NUMA nodes. Try CASES=pinned"
fi
id=$(docker image inspect -f '{{.Id}}' "$image")
mkdir -- "$out"
printf 'omp_wait_policy=%s\ngomp_spincount=%s\n' "$wait_policy" "$spin" > "$out/config.txt"
printf 'image=%s\nid=%s\nmodel=%s\nallowed=%s\npp=%d tg=%d reps=%d fa=%d mmap=%d\n' \
    "$image" "$id" "${model##*/}" "$allowed" "$pp" "$tg" "$reps" "$fa" "$mmap" >> "$out/config.txt"
printf '%s\n' "$topology" > "$out/cpu-core-node.txt"
printf 'case\tcpus\ttest\tthreads\tmean_tok_s\tstddev_tok_s\n' > "$out/summary.tsv"
for name in "${cases[@]}"; do
    case $name in
        socket) cpus=("${socket[@]}") ;;
        pinned|distribute) cpus=("${physical[@]}") ;;
        smt) cpus=("${logical[@]}") ;;
    esac
    mask=$(IFS=,; echo "${cpus[*]}")
    threads=${#cpus[@]}
    binding=(-cr "$mask")
    if [[ $name == distribute ]]; then binding=(--numa distribute); fi
    json="$out/$name.json"
    [[ ! -e $json ]] || fail "duplicate case $name"
    printf 'Running %s on CPUs %s\n' "$name" "$mask"
    docker run --rm --pull never --network none --read-only --cap-drop ALL \
        "${wait_args[@]}" \
        --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=128m \
        --cpuset-cpus "$mask" --cpu-shares 128 --memory "${MEMORY:-80g}" \
        --mount "type=bind,src=$dir,dst=/models,readonly" \
        --entrypoint nice "$id" -n 15 llama-bench -m "/models/${model##*/}" \
        -ngl 0 -t "$threads" -tb "$threads" -p "$pp" -n "$tg" -b 128 -ub 64 \
        -fa "$fa" -mmp "$mmap" -w 1 -r "$reps" "${binding[@]}" --sweep-memory -o json \
        > "$json" 2> "$out/$name.log" || fail "benchmark failed, see $out/$name.log"
    jq -e --argjson reps "$reps" --argjson nt "$threads" --argjson pp "$pp" --argjson tg "$tg" '
        length == 2 and .[0].n_prompt == $pp and .[1].n_gen == $tg and
        all(.[]; .n_gpu_layers == 0 and .n_threads == $nt and .avg_ts > 0 and
            (.samples_ts | length == $reps and all(.[]; . > 0)))
    ' "$json" >/dev/null || fail "invalid results, see $json and $out/$name.log"
    jq -r --arg name "$name" --arg cpus "$mask" '
        .[] | [$name,$cpus,.test,.n_threads,.avg_ts,.stddev_ts] | @tsv
    ' "$json" | tee -a "$out/summary.tsv"
done
printf 'Saved %s/summary.tsv\n' "$out"
