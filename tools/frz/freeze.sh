#!/bin/bash
# freeze.sh <pid> <run dir> <store dir> <file>...
#
# Takes a checkpoint of a running process: its memory image (frz-dump) and,
# in the same instant, copies of the files it writes (<file>..., relative to
# <run dir>; they include the file behind any shared mapping). The process
# carries on afterwards.
#
# <store dir> holds two slots, a and b. The older one is overwritten, and a
# slot's `seq` file is only written once everything in the slot is on disk,
# so there is always a complete checkpoint to go back to, whenever the
# machine stops.
set -uo pipefail
if [ $# -lt 4 ]; then echo "usage: freeze.sh <pid> <run dir> <store dir> <file>..." >&2; exit 2; fi
HERE=$(cd "$(dirname "$0")" && pwd)
pid=$1
if ! [[ $pid =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then echo "freeze.sh: no process '$pid'" >&2; exit 2; fi
run=$(realpath "$2"); mkdir -p "$3/a" "$3/b"; store=$(realpath "$3"); shift 3
if [ "$(readlink "/proc/$pid/cwd")" != "$run" ]; then echo "freeze.sh: process $pid does not run in $run" >&2; exit 2; fi

seq_of() { local s; s=$(cat "$store/$1/seq" 2>/dev/null); [[ $s =~ ^[0-9]+$ ]] && echo "$s" || echo 0; }
sa=$(seq_of a); sb=$(seq_of b)
if [ "$sa" -le "$sb" ]; then slot=a; next=$((sb + 1)); else slot=b; next=$((sa + 1)); fi
dir=$store/$slot
: > "$dir/seq"
printf '%s\n' "$@" > "$dir/files"
echo "$run" > "$dir/run_dir"

copy="cd '$run'"
for f in "$@"; do copy="$copy && cp --sparse=always '$f' '$dir/$f'"; done
"$HERE/frz-dump" "$pid" "$dir/img" "$copy" || { echo "freeze.sh: failed, slot $slot is void" >&2; exit 1; }
sync
date -u +%FT%TZ > "$dir/time"
echo "$next" > "$dir/seq"
sync
echo "freeze.sh: checkpoint $next in $dir"
