#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run INSIDE a disposable --network none container. Loopback only.
# Write the chat response body to stdout. Keep the server diagnostics on stderr.
set -euo pipefail
model=${1:?first GGUF shard required}
threads=${2:-12}
port=${PORT:-8080}
[[ $threads =~ ^[1-9][0-9]*$ && -r $model ]] || exit 2
nice -n 15 llama-server -m "$model" -ngl 0 -c 4096 -np 1 -b 128 -ub 64 \
    -t "$threads" -tb "$threads" --numa distribute --no-mmap --threads-http 2 \
    --host 127.0.0.1 --port "$port" --jinja --reasoning off >&2 &
child=$!
cleanup() {
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" || true
}
trap cleanup EXIT
request() (
    exec 3<>"/dev/tcp/127.0.0.1/$port" || exit 1
    printf '%s HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n' "$1" >&3
    printf 'Content-Type: application/json\r\nContent-Length: %s\r\n\r\n%s' "${#2}" "$2" >&3
    IFS= read -r status <&3
    [[ $status == HTTP/*" 200 "* ]] || exit 1
    while IFS= read -r line <&3 && [[ $line != $'\r' ]]; do :; done
    cat <&3
)
for ((i=0;i<240;i++)); do
    kill -0 "$child" || exit 1
    if request 'GET /health' '' >/dev/null 2>&1; then
        request 'POST /v1/chat/completions' '{"messages":[{"role":"user","content":"What is the capital of France? Reply with one word only."}],"temperature":0,"seed":1,"max_tokens":32,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
        exit
    fi
    sleep 1
done
echo "server did not become ready" >&2
exit 1
