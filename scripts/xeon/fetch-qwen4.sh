#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Optional, resumable 32.9 GB download. No credentials or model weights in Git.
set -euo pipefail
(( $# == 1 )) || { echo "usage: $0 dedicated-model-directory" >&2; exit 2; }
rev=3491e7cd686ae33d406931faf76db98fc6cb9c06
url=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/$rev
sums=(3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c
      5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634
      70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7)
mkdir -p -- "$1"
cd -- "$1"
for i in 1 2 3; do
    name="Qwen4-35B-A3B-Q4_K_M-0000$i-of-00003.gguf"
    file=$name
    if [[ ! -e $file ]]; then
        file=$name.part
        nice -n 15 curl --proto '=https' --proto-redir '=https' --retry 4 --retry-delay 5 \
            -fLSs -C - --limit-rate "${RATE:-9M}" --speed-limit 10000 --speed-time 90 \
            -o "$file" "$url/$name"
    fi
    printf '%s  %s\n' "${sums[i-1]}" "$file" | nice -n 15 sha256sum -c -
    if [[ $file != "$name" ]]; then mv -n -- "$file" "$name"; fi
done
