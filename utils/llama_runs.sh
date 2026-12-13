#!/bin/bash
# llama.cpp on the 12 prompts of step 0.1: plain greedy generation, then lookup decoding (n-gram
# drafts from the context), 512 tokens at most, stopping at the end token. Then llama-bench tg.
M=~/models/gguf/Qwen3-Coder-30B-A3B-Instruct-Q4_0.gguf
D=/private/tmp/claude-501/-Users-adityak-go-Vx/c9563366-f5fa-4315-b7c9-8bab3e715bf5/scratchpad/spec
OUT=$D/llama
mkdir -p $OUT
# Warm the file cache and the GPU once.
llama-completion -m $M -p "hello" -n 8 --temp 0 -ngl 99 -no-cnv > /dev/null 2>&1
for p in $D/llp/*.txt; do
  name=$(basename $p .txt)
  llama-completion -m $M -f $p -n 512 --temp 0 -ngl 99 -no-cnv --no-escape -c 8192 > $OUT/$name.plain.txt 2> $OUT/$name.plain.log
  llama-lookup -m $M -f $p -n 512 --temp 0 -ngl 99 --no-escape -c 8192 --spec-draft-n-max 8 > $OUT/$name.lookup.txt 2> $OUT/$name.lookup.log
  echo "$name done"
done
true
echo all done
