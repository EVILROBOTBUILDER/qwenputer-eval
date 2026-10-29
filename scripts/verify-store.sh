#!/usr/bin/env bash
# Re-verify the GDN store on the executor path + new kernels.
# Output is filtered to metrics only -- never echoes raw model text.
set -u
MEM=/tmp/opencode/qwen-store-verify2.npz
rm -f "$MEM"
cd /home/mark/projects/inference/qwenputer-rv-store/experimental/riscv || exit 1

run() {  # run <label> <ask> ; writes /tmp/opencode/store-$1.log
  uv run python -m chipformer.rv.chat /home/mark/models/qwenputer/qwenputer-fs \
    --executor --memory "$MEM" --max-new 12000 --ask "$2" > "/tmp/opencode/store-$1.log" 2>&1
  echo "$1 exit=$?"
  grep -oE "\[[0-9]+ text \+ [0-9]+ chip tokens in [0-9.]+s, head mismatches [0-9]+, lock error [A-Za-z]+\]" \
    "/tmp/opencode/store-$1.log" | tail -1
  echo "$1 store_results:"
  grep -oE "^(ok|not found|full)$|'(ok|not found|full)'" "/tmp/opencode/store-$1.log" | sort | uniq -c
  echo "$1 mem_bytes=$(stat -c%s "$MEM" 2>/dev/null || echo none)"
}

echo "=== S1: put 3 facts ==="
run s1 'Please remember this about me: my name is Mark, and I run the Jumex AI fleet. Use the put tool to save each fact under a short name.'
sha256sum "$MEM"

echo
echo "=== S2: recall from a FRESH process ==="
run s2 'What is my name and what do I run? Use list and get to read your memory.'
sha256sum "$MEM"

echo
echo "=== exact-string recall check ==="
for s in Mark "Jumex AI fleet"; do
  if grep -qF "$s" /tmp/opencode/store-s2.log; then echo "RECALLED: $s"; else echo "MISSING : $s"; fi
done

echo
echo "=== determinism: repeat S1 into a second file, compare ==="
M2=/tmp/opencode/qwen-store-verify3.npz
rm -f "$M2"
uv run python -m chipformer.rv.chat /home/mark/models/qwenputer/qwenputer-fs \
  --executor --memory "$M2" --max-new 12000 \
  --ask 'Please remember this about me: my name is Mark, and I run the Jumex AI fleet. Use the put tool to save each fact under a short name.' \
  > /tmp/opencode/store-s3.log 2>&1
echo "s3 exit=$?"
a=$(sha256sum "$MEM" | cut -d' ' -f1); b=$(sha256sum "$M2" | cut -d' ' -f1)
echo "run_A=$a"
echo "run_B=$b"
[ "$a" = "$b" ] && echo "DETERMINISTIC: store state byte-identical" || echo "DIFFERS: store state not byte-identical"
