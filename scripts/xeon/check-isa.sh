#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Screen all executable sections, including optional per-function targets.
# Use in addition to real hardware and/or qemu-x86_64 -cpu SandyBridge.
set -euo pipefail
export LC_ALL=C
if (( $# == 0 )); then echo "usage: $0 executable [...]" >&2; exit 2; fi
for binary in "$@"; do
    objdump -d -w -M intel "$binary" | awk -v binary="$binary" '
      /^[[:xdigit:]]+ <.*>:$/ { fn = $0 }
      /^[[:space:]]*[[:xdigit:]]+:/ && $2 ~ /^[[:xdigit:]][[:xdigit:]]$/ {
        i=2
        while ($i ~ /^[[:xdigit:]][[:xdigit:]]$/) i++
        op=$i
        if (op == "") next
        n++
        # EVEX, FMA, F16C, AVX2-only operations (including XMM forms),
        # BMI1/2, LZCNT and other instructions introduced after Sandy Bridge.
        # REP BSF is also printed as tzcnt. GCC emits it for nonzero ctz
        # inputs even with -mno-bmi and it has BSF semantics on Sandy Bridge.
        bad = $2 == "62" || op ~ /^v(fm|fnm|cvtph2ps|cvtps2ph|gather|pgather|pbroadcast|extracti|inserti|perm2i|permd|permq|permps|permpd|pmaskmov|psllv|psrlv|psrav|pblendd|pdp|broadcasti)/ ||
              op ~ /^(andn|bextr|blsi|blsmsk|blsr|bzhi|lzcnt|mulx|pdep|pext|rorx|sarx|shlx|shrx|rdrand|rdseed|adcx|adox|movbe|clflushopt|clwb)$/ ||
              (op ~ /^vp/ && op !~ /^v(permilp[sd]|perm2f128|ptest)$/ && $0 ~ /ymm/) ||
              (op ~ /^vbroadcast/ && $0 ~ /,[xy]mm/)
        if (bad && ++fails <= 5) print fn "\n" $0 > "/dev/stderr"
      }
      END {
        if (n == 0 || fails) {
          print binary ": " n+0 " instructions scanned, " fails+0 " suspect instructions" > "/dev/stderr"
          exit 1
        }
        print binary ": passed (" n " instructions scanned)"
      }'
done
