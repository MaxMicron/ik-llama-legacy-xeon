#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Explicit foreground launch or an isolated smoke test. No persistent service.
set -euo pipefail
fail() { echo "$*" >&2; exit 2; }
(( $# == 1 || $# == 2 )) || fail "usage: $0 {check|primes|recall|serve} [model-directory]"
mode=$1
case $mode in
    serve|check|primes|recall) ;;
    *) fail "choose check, primes, recall or serve" ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
dir=$(realpath -e -- "${2:-$here/../../../models}")
[[ -d $dir && $dir != / && $dir != *,* ]] || fail "use a dedicated model directory without commas"
for part in 1 2 3; do
    shard="$dir/Qwen4-35B-A3B-Q4_K_M-0000$part-of-00003.gguf"
    [[ -f $shard && -s $shard ]] || fail "missing or empty shard $shard"
done
image=${IMAGE:-ik-llama-legacy-xeon:sandybridge}
options=(--rm --pull never --read-only --cap-drop ALL --security-opt no-new-privileges
    --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=128m
    --cpuset-cpus "${CPUS:-0-11}" --cpu-shares 128 --memory "${MEMORY:-80g}"
    --mount "type=bind,src=$dir,dst=/models,readonly")

if [[ $mode == serve ]]; then
    port=${PORT:-18080}
    [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || fail "invalid PORT"
    exec docker run "${options[@]}" -p "127.0.0.1:$port:8080" "$image"
fi

command -v jq >/dev/null || fail "jq is required to check the answer"
case $mode in
    check) mode=capital; expect='.choices[0].message.content | test("Paris"; "i")' ;;
    primes) expect='[.choices[0].message.content | scan("[0-9]+") | tonumber] == [2,3,5,7,11,13,17,19]' ;;
    recall) expect='.usage.prompt_tokens > 2048 and .usage.total_tokens < 4096 and (.choices[0].message.content | contains("MAPLE-731"))' ;;
esac
response=$(docker run -i "${options[@]}" --network none --entrypoint timeout "$image" 480 \
    bash -s -- /models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 12 "$mode" < "$here/smoke-server.sh")
printf '%s\n' "$response"
jq -e "$expect" <<< "$response" >/dev/null || fail "unexpected $mode response"
