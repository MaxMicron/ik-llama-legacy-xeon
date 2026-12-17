#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run INSIDE a disposable --network none container. Loopback only.
# Write the chat response body to stdout. Keep the server diagnostics on stderr.
set -euo pipefail
model=${1:?first GGUF shard required}
threads=${2:-12}
port=${PORT:-8080}
[[ $threads =~ ^[1-9][0-9]*$ && -r $model ]] || exit 2
# Only use the fixed JSON-safe prompts below. No user text is interpolated.
case ${3:-capital} in
    capital) prompt='What is the capital of France? Reply with one word only.' ;;
    primes) prompt='List the first eight prime numbers in ascending order, separated by commas. Give only the numbers.' ;;
    recall)
        prompt='The inspection code for the south bridge is MAPLE-731. Remember it for the final question.'
        for ((i=1;i<=140;i++)); do
            prompt+=" Log $i: The equipment on the north bridge was inspected and no repair was needed."
        done
        prompt+=' What is the inspection code for the south bridge? Reply with the code only.'
        ;;
    *) echo "choose capital, primes or recall" >&2; exit 2 ;;
esac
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
        request 'POST /v1/chat/completions' '{"messages":[{"role":"user","content":"'"$prompt"'"}],"temperature":0,"seed":1,"max_tokens":32,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
        exit
    fi
    sleep 1
done
echo "server did not become ready" >&2
exit 1
