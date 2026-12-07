#!/bin/bash
# Proxy benchmark for the enwik9 compressor.
#
#   ./bench.sh build
#       Runs ./build_and_construct_comp.sh (PGO build, AVX2-only check,
#       reciprocal-estimate determinism check) and leaves the compressor in
#       ./run/cmix. The log goes to bench_work/build.log.
#
#   ./bench.sh run <input> [iter] [description]
#       Round-trips <input> through the compressor exactly the way enwik9 is
#       processed: `./cmix -e <input> <out>` in an empty directory, then the
#       self-extracting ./archive9 it produced in another empty directory,
#       then a sha256 comparison of the result with <input>. Appends one row
#       to experiments.csv and removes its temporary files.
#
#   ./bench.sh <input> [iter] [description]
#       build, then run.
#
#   ./bench.sh mark <iter> <status>
#       Replaces the status "OK" of the rows of iteration <iter> (for example
#       with KEEP or REVERT).
#
# Row format:
#   iter,status,target,total_bytes,bpc,compress_sec,decompress_sec,peak_rss_mb,description
#
#   total_bytes  size of the self-extracting archive (decompressor + embedded
#                dictionary + transformer weights + compressed data): the
#                number the Hutter Prize counts.
#   bpc          bits of compressed data per input byte, without the constant
#                ~3.2MB of decompressor, dictionary and weights. total_bytes
#                is dominated by that constant on a 1-2MB input, so this is
#                the column that says how well the data itself was modelled.
#   description  starts with "[payload=<compressed data bytes> stub=<the
#                rest> tf=<transformer loss, nats/token>]".
#
# The input has to be a prefix of enwik9 (the transformer is trained on it).
# `cmix -e` and the archive spend a constant ~1-1.5 minutes each decoding the
# embedded dictionary before they start on the data; that is included in the
# times, as it is for enwik9.
#
# Environment:
#   ORDER_STORE (default 1)  passed to build_and_construct_comp.sh: embed the
#       article order uncompressed in the compressor. It never reaches the
#       archive, so total_bytes is unaffected, and it saves ~3.5 minutes per
#       build and per compression run. Set to 0 for the exact submission
#       build.
#   BENCH_KEEP=1             keep the work directory (bench_work/...).
set -uo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
CSV=$ROOT/experiments.csv
WORK=$ROOT/bench_work
HEADER="iter,status,target,total_bytes,bpc,compress_sec,decompress_sec,peak_rss_mb,description"

build() {
  mkdir -p "$WORK"
  (cd "$ROOT" && ORDER_STORE="${ORDER_STORE:-1}" ./build_and_construct_comp.sh) \
      > "$WORK/build.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "BUILD FAILED (exit $rc), see $WORK/build.log" >&2
    grep -E "error|ERROR" "$WORK/build.log" | head -20 >&2
    return 1
  fi
  grep -E "check passed|no reciprocal-estimate" "$WORK/build.log"
  ls -l "$ROOT/run/cmix" "$ROOT/run/cmix_orig"
}

row() {  # iter status target total bpc csec dsec rss description
  [ -f "$CSV" ] || echo "$HEADER" > "$CSV"
  local desc=${9//,/;}
  echo "$1,$2,$3,$4,$5,$6,$7,$8,$desc" >> "$CSV"
  echo "$1,$2,$3,$4,$5,$6,$7,$8,$desc"
}

# read_time <file written by /usr/bin/time -f "%e %M"> <seconds var> <KB var>
# A killed command makes time print "Command terminated by signal N" first,
# so only the last line is used and anything non-numeric becomes 0.
read_time() {
  local sec=0 kb=0
  read -r sec kb < <(tail -n 1 "$1" 2>/dev/null) || true
  [[ $sec =~ ^[0-9.]+$ ]] || sec=0
  [[ $kb =~ ^[0-9]+$ ]] || kb=0
  printf -v "$2" %s "$sec"
  printf -v "$3" %s "$kb"
}

run() {
  local input=$1 iter=${2:-?} desc=${3:-}
  if [ ! -f "$input" ]; then echo "no such input: $input" >&2; return 2; fi
  if [ ! -x "$ROOT/run/cmix" ]; then echo "run ./bench.sh build first" >&2; return 2; fi
  input=$(realpath "$input")
  local target; target=$(basename "$input")
  local dir=$WORK/$target.$$
  rm -rf "$dir"; mkdir -p "$dir/c" "$dir/d"
  local in_bytes; in_bytes=$(stat -c %s "$input")
  local in_sha; in_sha=$(sha256sum "$input" | awk '{print $1}')

  # compress
  cp "$ROOT/run/cmix" "$dir/c/cmix"
  cp "$input" "$dir/c/$target"
  (cd "$dir/c" && /usr/bin/time -f "%e %M" -o time.txt \
      ./cmix -e "$target" "$target.comp" > out.txt 2> err.txt)
  local rc=$?
  local csec crss; read_time "$dir/c/time.txt" csec crss
  if [ $rc -ne 0 ] || [ ! -s "$dir/c/archive9" ]; then
    row "$iter" FAIL_COMPRESS "$target" 0 0 "${csec:-0}" 0 0 "$desc"
    [ "${BENCH_KEEP:-0}" = 1 ] || rm -rf "$dir"
    return 1
  fi
  local total payload stub tf bpc
  total=$(stat -c %s "$dir/c/archive9")
  payload=$(stat -c %s "$dir/c/$target.comp")
  stub=$((total - payload))
  tf=$(tr '\r' '\n' < "$dir/c/out.txt" | grep "transformer loss" | tail -1 | awk '{print $3}')
  bpc=$(awk -v p="$payload" -v n="$in_bytes" 'BEGIN{printf "%.5f", 8*p/n}')

  # decompress
  cp "$dir/c/archive9" "$dir/d/archive9"
  (cd "$dir/d" && /usr/bin/time -f "%e %M" -o time.txt \
      ./archive9 > out.txt 2> err.txt)
  rc=$?
  local dsec drss; read_time "$dir/d/time.txt" dsec drss
  local out_sha=none
  [ -f "$dir/d/enwik9_uncompressed" ] && \
      out_sha=$(sha256sum "$dir/d/enwik9_uncompressed" | awk '{print $1}')
  local rss=$(( (${crss:-0} > ${drss:-0} ? ${crss:-0} : ${drss:-0}) / 1024 ))
  local status=OK
  if [ $rc -ne 0 ]; then status=FAIL_DECOMPRESS
  elif [ "$out_sha" != "$in_sha" ]; then status=FAIL_SHA256
  fi
  row "$iter" "$status" "$target" "$total" "$bpc" "${csec:-0}" "${dsec:-0}" \
      "$rss" "[payload=$payload stub=$stub tf=${tf:-?}] $desc"
  [ "${BENCH_KEEP:-0}" = 1 ] || rm -rf "$dir"
  [ "$status" = OK ]
}

case "${1:-}" in
  build) build ;;
  run) shift; run "$@" ;;
  mark)
    [ $# -eq 3 ] || { echo "usage: $0 mark <iter> <status>" >&2; exit 2; }
    sed -i "s/^$2,OK,/$2,$3,/" "$CSV" ;;
  ""|-h|--help) sed -n '2,45p' "$0" ;;
  *) build && run "$@" ;;
esac
