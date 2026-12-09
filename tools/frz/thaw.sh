#!/bin/bash
# thaw.sh <store dir> [<new run dir>]
#
# Continues the process from the newest complete checkpoint that freeze.sh
# left in <store dir>: puts the copies of its files back in the run
# directory (or in <new run dir>, to try a checkpoint without disturbing
# the original; anything else the process reads has to be there already)
# and starts frz-thaw detached. Prints the new process id and leaves it in
# thaw.pid in the run directory.
#
# Refuses to start while any process still has one of those files open or
# mapped: putting them back under a running process would destroy both.
set -uo pipefail
if [ $# -lt 1 ]; then echo "usage: thaw.sh <store dir> [<new run dir>]" >&2; exit 2; fi
HERE=$(cd "$(dirname "$0")" && pwd)
store=$(realpath "$1")
seq_of() { local s; s=$(cat "$store/$1/seq" 2>/dev/null); [[ $s =~ ^[0-9]+$ ]] && echo "$s" || echo 0; }
sa=$(seq_of a); sb=$(seq_of b)
if [ "$sa" -eq 0 ] && [ "$sb" -eq 0 ]; then echo "thaw.sh: no complete checkpoint in $store" >&2; exit 1; fi
if [ "$sa" -ge "$sb" ]; then slot=a; else slot=b; fi
dir=$store/$slot
old=$(cat "$dir/run_dir")
run=$old
remap=()
if [ $# -ge 2 ]; then run=$(realpath "$2"); remap=("$old/" "$run/"); fi
while read -r f; do
  for p in /proc/[0-9]*; do
    if grep -qsF " $run/$f" "$p/maps" ||
        ls -l "$p/fd" 2>/dev/null | grep -qF -- "-> $run/$f"; then
      echo "thaw.sh: process ${p#/proc/} is still using $run/$f" >&2; exit 1
    fi
  done
done < "$dir/files"
cd "$run" || exit 1
while read -r f; do
  cp --sparse=always "$dir/$f" "$run/$f" || { echo "thaw.sh: cannot restore $f" >&2; exit 1; }
done < "$dir/files"
setsid nohup "$HERE/frz-thaw" "$dir/img" "${remap[@]}" > thaw.log 2>&1 < /dev/null &
echo $! > thaw.pid
cat thaw.pid
