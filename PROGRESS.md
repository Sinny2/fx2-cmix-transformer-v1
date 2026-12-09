# Overnight optimisation log

Branch `overnight-opt`, started from `83f2603` (the 100,424,672-byte enwik9
record). Every number below comes from `./bench.sh` (see its header for the
exact procedure); the raw rows are in `experiments.csv`.

## Final report (20 of 20 iterations done)

19 changes kept, 1 reverted. Every kept change passed the sha256 round trip
on both proxies; the last commit's archive is what the rows of iteration 20
in `experiments.csv` measure.

### Baseline vs. final

| | enwik6 baseline | enwik6 final | enwik_2m baseline | enwik_2m final |
|---|---|---|---|---|
| `total_bytes` | 3,354,928 | **3,151,430** (-203,498) | 3,481,671 | **3,278,033** (-203,638) |
| of which stub (binary + dictionary + weights + header) | 3,228,748 | 3,025,452 (-203,296) | 3,228,748 | 3,025,452 (-203,296) |
| of which payload | 126,180 | 125,978 (-202, -0.160%) | 252,923 | 252,581 (-342, -0.135%) |
| bpc of the payload | 1.00944 | 1.00782 | 1.01169 | 1.01032 |
| compress / decompress | 363 s / 368 s | 232 s / 275 s (-36% / -25%) | 642 s / 648 s | 448 s / 508 s (-30% / -22%) |
| peak RSS | 5.7 GB | 5.7 GB | 5.7 GB | 5.7 GB |

Where the stub's 203,296 bytes went:

| part | baseline | final | |
|---|---|---|---|
| decompressor binary, packed | 197,984 | 87,128 | -110,856 |
| dictionary, coded | 100,096 | 99,348 | -748 |
| transformer weights | 2,930,652 | 2,838,964 | -91,688 |
| header | 16 | 12 | -4 |

### Projection to enwik9 (record: 100,424,672 bytes)

* Stub: **-203,296 bytes, exact** (the stub does not depend on the input).
* Payload: -0.135% on enwik_2m and -0.160% on enwik6 (the mixing changes
  of iterations 5 to 8; the other iterations left the payload alone, except
  for +-16 bytes of noise from iteration 3). If the smaller of the two holds
  for enwik9's ~97.2 MB payload, that is about **-131 KB**. This is a
  projection, not a measurement: the mixers that were changed are trained
  online and a 2 MB prefix shows only their first 0.2%. The gain of the
  largest of the four changes was spread evenly over the stream (second half
  of enwik_2m alone: -0.07%, see row 7), which is what one would hope to
  see, but only a full run can confirm the total.
* Together: about **-334 KB, i.e. ~100,090,000 bytes** (-0.33%), of which
  203 KB are certain.
* Run time: the time for one more megabyte of input (enwik_2m minus enwik6,
  two jobs side by side on this 4-vCPU VM) went from 279 s to 217 s for
  compression (-22%) and from 280 s to 233 s for decompression (-17%); the
  fixed cost per run (2 x enwik6 - enwik_2m) went from ~85 s to ~15 s for
  compression and ~42 s for decompression (the dictionary is decoded in
  ~37 s instead of 82 s, and the compressor no longer decodes it at all). Multiplying the per-megabyte
  figures by 1000 gives ~60 h and ~65 h for enwik9 against ~78 h for the
  baseline measured the same way; the ratio is the meaningful part, the
  absolute numbers extrapolate from the first two megabytes on a shared VM.
  No full enwik9 run was possible inside this session.

### The five changes that mattered most

1. **Weights file** (iterations 2, 3, 12, 16; -91.7 KB): a better adaptive
   bit model for the int4 weights, the 28,281 float side parameters rounded
   to 8 mantissa bits (-53.4 KB by itself; lossy for the model only, the
   archive stays lossless), a headerless stream in loader order, and int4
   trees chosen by row and column magnitude.
2. **A packer of its own for the decompressor binary** (iterations 11, 13,
   18, 19; -33.7 KB against UPX's best LZMA mode, which iteration 1 had
   already switched to for -29.3 KB): `tools/cmpack`, a context-mixing
   packer whose 3.9 KB stub is the first thing in the archive. Its x86-64 instruction tracker (iteration 18) was
   the largest single gain of the second half of the session.
3. **A lean decompressor** (iterations 4, 9, 10; -45.1 KB and most of the
   speed-up): no unwind tables / PIE / padding, encoder-only code out of the
   archive's binary, the LSTM gone.
4. **Final mixing** (iterations 5 to 8; payload -0.135%, projected -131 KB):
   exact logit of the transformer's probability beyond 1 - 1e-4, SSE output
   averaged with its input, three context-selected final mixers, the ppmd
   fed to the final mixers directly.
5. **Transparent huge pages for the model's heap** (iteration 15; -6% to
   -13% run time for 9 bytes less): the first mixer layer was waiting on the
   TLB, not on the cache.

Smaller: dictionary-only models of the line above (iterations 17, 20; -1.2 KB).

### Dead ends worth knowing about

* Software prefetch of the mixers' weight sets (iteration 14, the one
  REVERT): 0.7% slower; the misses were TLB misses.
* More stages after the final mix: APMs on order-1/2, match state or
  transformer confidence (all +0.08% to +0.17% on enwik6), a fourth final
  mixer (-8 bytes at best).
* The line-above models as inputs of the main stream: +1 / +2 bytes on
  enwik6. They help only where lines are short and sorted.
* A faster transformer kernel: 42% of the time is in the transformer's
  dense int8 kernels (30% in their two hottest loops), which stream 5.8 MB
  of weights per token out of L3; the author's `cpp_infer/MACHINE.md`
  already measured the packed-int4 alternative and rejected it.
* int4 weights beyond row/column magnitude: 2-D buckets, sums carried across
  tensors, other adaptation limits, neighbour values (they are i.i.d.).
  Float planes recoded: -370 bytes. 7 or 6 mantissa bits: the loss they cost
  on enwik9 is about what they save.
* In the packer: a second fast-adapting probability per context (+3% to +5%),
  16-bit coder probabilities (-2 bytes), opcode-selected mixers, converted
  addresses stored most significant byte first (+3.0 KB with the present
  masks), a re-search of the context masks on top of the tracker (15 bytes).
* Dictionary coder: learning rates x0.5 to x3 and about 45 context and
  selector variants beyond the kept ones: all within 100 bytes.

### Next steps, in order of expected value

1. **One full enwik9 round trip** of the final commit (2.5 to 3 days on this
   class of VM, 6 GB RAM, 14 GB disk for the ppmd heap). It turns the -131 KB
   payload projection into a measurement and is the only thing between this
   branch and a submission. Nothing in the pipeline was changed for enwik9
   since iteration 0 showed the preprocessed stream to be byte-identical to
   the record's.
2. **The 27 small cmix models** (direct / indirect / match / bracket, mixer
   inputs 432 to 458) contribute 3 bytes of 126,008 on enwik6 according to
   `tools/mixsim drop=432:458`, the ppmd 204, the whole fxcm 311. Dropping
   the 27 would save code and several percent of run time, but match models
   gain with distance, so it needs a test on at least enwik8 (6 to 7 h per
   direction), not on these proxies. The dictionary coder needs them and
   would keep them.
3. **Dictionary coded with the transformer**: -1.7 KB measured, but +175 s
   per process start, which the 10-minute benchmark budget of this session
   did not allow. Free on an enwik9 run.
4. **Packer**: the stub is compiled C (`g++ -Oz`, 3,869 bytes); written in
   assembly, 300 to 500 bytes less look feasible. Byte-reversed address
   fields need a new mask search to pay off.
5. **Mixer learning-rate schedule**: its steps (1M / 5M / 25M bits) were
   tuned by the original authors for enwik9 and cannot be judged on 2 MB;
   with a larger `mix.dump` (8.6 GB per MB of input) `tools/mixsim` can.

Things a maintainer should know: the archive's first bytes are now the
`cmpack` stub, which uses `memfd_create` and `execveat` (Linux 3.19+; it
falls back to a file `./.cmix_unpacked` in the current directory otherwise) and passes `GLIBC_TUNABLES=
glibc.malloc.hugetlb=1` to the program (glibc 2.35+; older ones ignore it,
only the speed changes). The cmix part is compiled with fast-math and PGO as
before, so compressor and decompressor still have to be the very same
binary; `-mrecip=none`, the reciprocal-estimate check, the AVX2-only check
and `mmap_to_disk = true` are untouched.

## Full enwik9 run (stopped at 6.21%)

Started 2026-12-08 23:57 UTC in the cloud session, with the compressor of
iteration 20 (`run/cmix`, sha256 `7a486e88...`), because no other machine
was available. The session's VM can be restarted at any time, so the run is
checkpointed with `tools/frz` (see its README): every two hours the model
process is frozen to disk for a few seconds, and after a restart it
continues from the newest checkpoint instead of from zero.

Everything lives in `bench_work/full/` (not in git; lost if the VM's disk
is lost):

| Path | What |
|---|---|
| `c/` | the run directory: `enwik9`, the preprocessed stream, `progress.log` (`<percent> <compressed bytes so far>`), finally `enwik9.comp` |
| `store/a`, `store/b` | the two newest checkpoints |
| `current.pid` | process id of the model |
| `ckptd.sh` | the checkpoint loop (`ckpt.log`) |
| `recover.sh` | after a VM restart: thaws the newest checkpoint and restarts the loop; does nothing if the run is alive |

The stages of `cmix -e` are run by hand so that the model is a process of
its own (README of `tools/frz`); when it ends, `archive9` has to be
assembled as described there.

Progress is recorded in `full_run_progress.csv` (with the baseline's bytes
at the same position where the baseline was run).

Log:

* 2026-12-08 23:57 UTC: started. The baseline compressor (commit `408fa30`)
  was started next to it at 00:52 on the same preprocessed stream (the two
  streams are byte-identical, 586,459,020 bytes), to compare the compressed
  size at every 0.01%.
* 2026-12-09 04:41 UTC: the VM restarted (new kernel build, uptime reset)
  while the session was active, with the run at 6.06% and the baseline at
  4.56%. The disk survived. `recover.sh` thawed the checkpoint of 02:46
  (3.57%); the continued run reproduces the lost process's `progress.log`
  exactly. Checkpoints are now taken every 30 minutes. The baseline run was
  not continued.
* Baseline comparison over the first 4.56% of the stream (4.34 MB of
  output): the new model's output is 3,242 bytes smaller, -0.075%. Per
  segment: -0.102% (0-1%), -0.081% (1-2%), -0.061% (2-3%), -0.071% (3-4%),
  -0.063% (4-4.56%). The 2 MB proxy had said -0.135%; the gain is smaller
  once the models have warmed up. At -0.065% of a 97.3 MB payload the
  projection becomes about -63 KB of payload plus the certain -203,296
  bytes of decompressor, dictionary and weights: about 100,158,000 bytes
  against the record's 100,424,672.

* 2026-12-09 06:45 UTC: stopped at 6.21% (6,247,136 bytes of output), on
  the user's decision. cmix-neif 2.0 (Marcus Woelk, 93,388,956 bytes) passed
  the organisers' tests on 2026-12-03; this compressor was heading for
  about 100.16 MB and cannot reach that, so the remaining ~72 hours would
  have confirmed a result that is no longer competitive. What the run did
  establish: the gain over the baseline at scale (-0.075% of the payload,
  not the proxies' -0.135%); that the speed at scale is about 1.3% of the
  stream per hour for both compressors (about 78 hours for enwik9: the
  speed-up measured on the 1-2 MB proxies does not carry over); and that
  `tools/frz` brings a run back after a VM restart on another kernel.
  The last checkpoint (06:44, 6.20%) is still in `bench_work/full/store`.

## How the score is measured here

`./bench.sh run <input>` runs `./cmix -e <input> <out>` in an empty directory,
runs the self-extracting `archive9` it produces in another empty directory and
compares the sha256 of `enwik9_uncompressed` with the input.

* `total_bytes` = size of `archive9` = decompressor binary (packed: UPX at
  baseline, `tools/cmpack` since iteration 11) + dictionary (coded by the
  decompressor's own model) + transformer weights + compressed data + a
  header (16 bytes at baseline, 12 since iteration 9). This is exactly the
  quantity the Hutter Prize counts.
* On a 1-2 MB proxy the constant part ("stub", 3,228,748 bytes at baseline)
  is 93-96% of `total_bytes`, so each row also carries
  `[payload=<compressed data bytes> stub=<rest> tf=<transformer loss>]` and
  `bpc` = 8 * payload / input bytes.
* How the two parts transfer to enwik9:
  * a byte saved in the stub (binary, weights, dictionary) is a byte saved on
    enwik9, exactly;
  * a payload change does **not** transfer 1:1. enwik9's payload is
    ~97,196,000 bytes (770x the enwik6 payload), but the 24 online-trained
    mixers start from all-zero weights, so a 1-2 MB proxy is dominated by a
    warm-up phase that is 0.1-0.2% of enwik9. Payload deltas are therefore
    judged on both proxies and, where possible, on the second half of the
    proxy only (`tools/mixsim`).

Proxy inputs (prefixes of enwik9, not committed):

| file | bytes | sha256 |
|---|---|---|
| `data/enwik6` | 1,000,000 | `369b688978f649681136198fb96db14c1616756260c55fb4b65e9bc049552cad` |
| `data/enwik_2m` | 2,000,000 | `f35c97c117cef50d6650f334befce5415f727139e28d2ff6524e05f1d90bbc68` |

## Things about the setup that were not as the mission brief assumed

1. **`cmix -e` only worked on the full enwik9.** The split into
   intro/articles/coda used hard-coded enwik9 line numbers, the article
   reordering indexed a fixed 243,426-entry table, and the predictor refused
   any input whose byte vocabulary was not exactly enwik9's 205 bytes. On
   `data/enwik6` the unmodified binary wrote a 56 MB file of duplicated
   articles and then segfaulted. Iteration 0 therefore contains a
   *prefix-safe* version of that pipeline:
   * `src/readalike_prepr/misc.h`: the split points are found from the data
     (`  </page>` / `<mediawiki `); for enwik9 they evaluate to the old
     constants (13146906 / 29 / 93 lines).
   * `src/readalike_prepr/article_reorder.h`: articles of the stored order
     that are not in the input are skipped.
   * `src/predictor.cpp`, `src/runner.cpp`: the transformer runs in its fixed
     205-token space and the result is mapped onto whatever vocabulary the
     input has (identity for enwik9).

   Verified on the real enwik9 (downloaded once to scratch, never committed):
   the preprocessed stream `.ready4cmix` is byte-identical to the one the
   original binary produces (sha1 `d55ba153d294979656142431d085268de46424c5`,
   934,220,400 bytes), the vocabulary is unchanged, and the model-free
   inverse restores enwik9 bit for bit. So enwik9 output is unchanged by
   iteration 0; only truncated inputs behave differently (they work).
2. **Three model processes do not fit in the VM.** Each compressor or
   decompressor process peaks at ~5.7 GB RSS (plus a 14 GB disk-backed ppmd
   heap, left untouched as required). Three at once get OOM-killed by the
   cgroup, so at most two benchmark processes run in parallel.
3. **Run times.** Each process start spends ~82 s decoding the embedded
   dictionary with the old LSTM model before it sees any data. An enwik6
   round trip is ~6 min + ~6 min, enwik_2m ~10.5 min + ~10.5 min. The
   benchmarks are therefore started as background jobs (no foreground timeout
   applies), compression and decompression of one input back to back, enwik6
   and enwik_2m side by side. Because two jobs share the machine, wall-clock
   columns are only comparable between rows that ran under the same load;
   speed claims are made only from dedicated back-to-back runs.
4. **`ORDER_STORE=1`** (iterations 0-8 only) embedded the article order
   uncompressed in the *compressor*. It never reached the archive, so
   `total_bytes` was unaffected, and it saved ~3.5 minutes per build and per
   compression run. Since iteration 9 the compressor always carries the
   article order and the dictionary as they are, and the option is gone.
5. **enwik8 was not needed**: the proxies are prefixes of enwik9, which is
   what the transformer was trained on and what `-e` expects. Nothing from
   the download is kept on disk outside `data/`.

Guardrails kept throughout: `-mrecip=none` and the reciprocal-estimate /
AVX2-only checks of `build_and_construct_comp.sh` (every build goes through
it), `mmap_to_disk = true` in `src/models/ppmd.cpp`, no retraining of the
transformer.

## Where the bytes are (baseline)

| part | bytes | notes |
|---|---|---|
| decompressor binary, UPX `-9` | 197,984 | 454,944 unpacked |
| dictionary, cmix+LSTM coded | 100,096 | 411,996 raw |
| transformer weights (`.tfwc2`) | 2,930,652 | 5.86M int4 + small float tensors |
| header | 16 | |
| **stub** | **3,228,748** | 3.2% of the enwik9 result |
| enwik9 payload | ~97,196,000 | 1.326 bits per preprocessed token |

## Decision rule for changes to the model (iterations 5 and later)

Iterations 1-4 only touched the stub, so the proxies' `total_bytes` moved by
exactly what enwik9's will. A change to the model is different: it adds a few
hundred bytes of code to the stub once, and saves a fraction of the payload,
which on a 1-2 MB proxy is 126-253 KB and on enwik9 is 97.2 MB. Judged by the
raw proxy `total_bytes`, no modelling improvement smaller than ~0.2% could
ever be kept, although each 0.01% is worth 9.7 KB on the real target.

For these iterations KEEP therefore requires all of:

1. both proxies round-trip (sha256), as always;
2. the payload shrinks on **both** proxies;
3. the projected enwik9 total shrinks: `d_stub + d_payload_2m * 384`
   (384 = enwik9 payload / enwik_2m payload), i.e. the relative payload gain
   measured on enwik_2m applied to enwik9's payload, minus the code it costs.

The raw proxy totals are still logged; where they go up while the projection
goes down, the table says so. The projection assumes the relative gain seen
at 1-2 MB persists. `tools/mixsim` (exact replay of the mixing stages on a
dump of their inputs; it predicted the three changes below to within 1 byte)
is used to check that a gain is not a warm-up effect: it reports the second
half of the proxy separately and can replay with the learning-rate schedule
that enwik9 reaches after 25M bits.

## Iterations

| iter | status | change | enwik6 total | enwik_2m total | note |
|---|---|---|---|---|---|
| 0 | BASELINE | upstream + prefix-safe `-e` pipeline, `bench.sh`, dev tools | 3,354,928 (payload 126,180, 1.00944 bpc, 363 s / 368 s, 5.7 GB) | 3,481,671 (payload 252,923, 1.01169 bpc, 642 s / 648 s, 5.7 GB) | both round trips sha256-identical; times taken with two jobs sharing the VM |
| 1 | KEEP | pack the binary with `upx --ultra-brute` (LZMA) instead of `-9` (NRV): 197,984 -> 168,640 bytes | 3,325,584 (**-29,344**) | 3,452,327 (**-29,344**) | payload identical; unpacking adds milliseconds |
| 2 | KEEP | weights container v3 (`FX2TFWC3`): same contexts as v2, but 16-bit probabilities with a count-based adaptation rate instead of LZMA's 11-bit shift-5 model; v1/v2 decoders dropped from the binary. Weights 2,930,652 -> 2,897,798, binary 168,640 -> 168,044 | 3,292,134 (**-33,450**) | 3,418,877 (**-33,450**) | lossless re-encoding of the same tensors: payload and transformer loss identical |
| 3 | KEEP | the transformer's 28,281 float32 side parameters rounded to 8 mantissa bits (`models/6m-q4-fp32-m8.tfwc3`): weights 2,897,798 -> 2,844,425 | 3,238,751 (**-53,383**; payload -10) | 3,365,520 (**-53,357**; payload +16) | lossy for the model only; transformer loss 1.272582 -> 1.272492 (enwik6), 1.250810 -> 1.250846 (enwik_2m): sample noise of either sign. Estimated systematic cost on enwik9 ~1 KB (see `cpp_infer/COMPRESSION.md`) |
| 4 | KEEP | binary diet by build flags: no unwind tables, fixed-address executable instead of PIE, no build-id / RELRO / segment padding / `.eh_frame_hdr`, `-Os` for the code that only loads the weights. Packed binary 168,044 -> 151,592 | 3,222,299 (**-16,452**) | 3,349,068 (**-16,452**) | payload and transformer loss identical (the `-Os` load code computes the same values) |
| 5 | KEEP (projected) | exact logit of the transformer's bit probability beyond 1 - 1e-4: the mixer input was clamped there, although the transformer is that certain for 28% of the bits and right. A 160-entry table indexed by float exponent and mantissa keeps the logit down to the mixers' own limit of 5e-6. No new run-time libm call | 3,222,457 (+158: payload **-21**, stub +179) | 3,349,212 (+144: payload **-35**, stub +179) | raw proxy totals go up by the 179 bytes of code; payload -0.017% / -0.014%. Projected enwik9: 179 - 35 x 384 = **-13.3 KB**. Simulator predicted -21 on enwik6 |
| 6 | KEEP | final probability = average of the SSE stage's input and its output, instead of the output alone. The SSE stage (15-bit probabilities, 7 interpolation buckets) loses near 0 and 1 what it gains in the middle | 3,222,451 (-6: payload **-45**, stub +39) | 3,349,151 (-61: payload **-100**, stub +39) | payload -0.036% / -0.040%. Projected enwik9: 39 - 100 x 384 = **-38.4 KB**. Simulator predicted -44 / -99. (The first enwik6 run of this iteration lost its decompression to an OOM kill caused by an unrelated third process I started; rerun clean.) |
| 7 | KEEP (projected) | three final mixers instead of one, their outputs averaged in the logit domain: the original (one weight set), one whose weight set is selected by how certain the transformer is about the bit (16 levels of its logit), one selected by the previous byte. The two new ones are trained from the first bit but only join the average after 300,000 bits, when their weight sets have warmed up | 3,222,969 (+518: payload **-82**, stub +600) | 3,349,588 (+437: payload **-163**, stub +600) | payload -0.065% / -0.064%; the gain is spread evenly over the stream (second half of enwik_2m alone: -0.07% in the simulator). Projected enwik9: 600 - 163 x 384 = **-62.0 KB**. Simulator predicted -86 / -159 |
| 8 | KEEP (projected) | the ppmd's bit probability goes to the three final mixers directly as well (26 inputs instead of 25). It is the strongest model after the transformer and the only other one that predicts whole bytes; until now it reached the final mix only through the 23 first-layer mixers | 3,222,975 (+6: payload **-44**, stub +50) | 3,349,578 (**-10**: payload **-60**, stub +50) | payload -0.035% / -0.024%. Projected enwik9: 50 - 60 x 384 = **-23.0 KB**. Simulator predicted -61 on enwik_2m; passing further first-layer inputs on directly (the next six by gradient) gained only 6 more bytes and was not pursued |
| 9 | KEEP | lean decompressor. The program was one binary for both directions, and that binary is the head of the archive. Now the archive's binary only decompresses, decodes the embedded dictionary, and codes an already preprocessed stream (`-m`); everything else `cmix -e` does (splitting, article reordering, phda9 and dictionary transforms forward, building the archive) is a separate model-free front end, `src/compressor.cpp`, which runs the archive's binary for the modelling stage, so the bits are still coded by the machine code that decodes them (the model is built with `-ffp-model=fast` + PGO + LTO, so a second build would not be bit-identical). Also out of the binary: the developer options and their help (`make DEV=1` keeps them), `assert`s, the ELF section table. Header 16 -> 12 bytes. Packed binary 152,412 -> 137,612 | 3,208,171 (**-14,804**) | 3,334,774 (**-14,804**) | payload identical (125,978 / 252,581). `./cmix -e` / `./archive9` are used exactly as before. On the full enwik9 the new front end's `.ready4cmix` has the reference sha1 `d55ba153...`. Compression is ~75 s faster on the proxies only because the compressor no longer decodes its own dictionary with the model |
| 10 | KEEP | the LSTM is gone. With the transformer it was never run; its only remaining job was the byte-level prediction when the 412 KB embedded dictionary is coded and decoded. The ppmd's own distribution now takes its place there. Packed binary 137,612 -> 123,024 (-14,588), coded dictionary 100,144 -> 100,860 (+716) | 3,194,299 (**-13,872**) | 3,320,902 (**-13,872**) | payload identical. Decoding the dictionary at the start of every decompression takes 45 s instead of 71 s (a constant; ~5-8% of the proxies' decompression time, nothing on enwik9) |
| 11 | KEEP | the decompressor binary is packed with a packer of its own, `tools/cmpack`, instead of UPX. UPX's best mode is LZMA; cmpack codes the binary with a small context-mixing model in the style of lpaq (15 hashed contexts chosen by a greedy search on this binary, each with a direct and a bit-history-mapped probability; a match model; 7 mixers; 2 APMs; call/jump/rip-relative displacements made absolute first). A 3.2 KB freestanding stub (integer code only, shares `model.h` with the packer) decodes the binary into memory, writes it to a memfd and executes it; without `memfd_create`/`execveat` (Linux < 3.19) it falls back to a file `./.cmix_unpacked`. Packed binary 123,024 -> 99,917 | 3,171,192 (**-23,107**) | 3,297,795 (**-23,107**) | payload identical. The determinism checks run on the unpacked binary as before, cmpack decodes its own output before writing it, and the build runs the packed binary once. Unpacking takes ~2.5 s and ~320 MB of transient memory per process start (twice per decompression: the main process and the dictionary decoder). xz+BCJ would give 119.4 KB, the full cmix model ~91 KB |
| 12 | KEEP | the transformer weights are embedded as a headerless stream (`.tfwc4`). The loader asks for every tensor once, in a fixed order, and already states the type and shape it expects, so the 3.1 KB of tensor names and shapes in the weights file, its magic and the two config tensors carried no information. The file is now only the coded payloads in loader order; the loaders of the named-tensor formats and the name strings are no longer linked. Weights 2,844,425 -> 2,841,161, packed binary 99,917 -> 97,217 | 3,165,228 (**-5,964**) | 3,291,831 (**-5,964**) | payload and transformer loss identical on both proxies, i.e. the same model is loaded. `python -m pysrc.weights_compress convert4` converts a v3 file and decodes the result again; cpp_infer's own tools still read v3 (see `cpp_infer/COMPRESSION.md`) |
| 13 | KEEP | the unpacking stub is compiled with `g++ -Oz` instead of `clang++ -Oz` (the makefile falls back to clang where g++ has no `-Oz`): 2,839 instead of 3,225 bytes for the same source. Packed binary 97,217 -> 96,831 | 3,164,842 (**-386**) | 3,291,445 (**-386**) | payload identical. The stub's model is integer-only and shared with the packer as source; the build still runs the packed binary before using it. Times of this row are inflated: a profiler (gdb sampling), a simulator run and a link-map build shared the VM. Tried and dropped for the stub/packer: table-driven opcode test (+13 bytes), 16-bit coder probabilities (-2 bytes), a second, fast-adapting probability per context (+3-5% size: the mixers have too little data for 45 inputs) |
| 14 | REVERT | speed: software prefetch of the 23 first-layer mixers' weight sets (1.9 KB each, a different one per mixer and bit out of up to 10,000) at the start of `Predict()`. A gdb sampling profile of the compressor (110 samples) had put 26% of the run time in `Predictor::Predict`/`Perceive`, half of those samples on the loads of the weight vectors | 3,164,974 (+132, code) | not run | timed against iteration 13 with both compressors running side by side on enwik6, twice: 259.3 s / 264.8 s against 257.6 s / 262.8 s, i.e. 0.7% slower, payload identical. Root cause: the loads are already overlapped by out-of-order execution and served from the 504 MB L3, so fetching them earlier buys nothing |
| 15 | KEEP (speed) | transparent huge pages for the model's heap. The profile behind iteration 14 showed the first mixer layer waiting on memory; the cause turned out to be the TLB rather than the cache: every bit reads and writes 23 weight vectors scattered over hundreds of MB of 4 KB pages. The unpacking stub now starts the program with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` in front of its environment (glibc >= 2.35 then asks for huge pages for everything malloc hands out; older versions ignore it; a user's own `GLIBC_TUNABLES` still wins). The stub's entry sequence was rewritten in assembly so that the stub is 9 bytes smaller than before (2,830) | 3,164,833 (**-9**; 248 s / 267 s) | 3,291,436 (**-9**; 475 s / 488 s) | payload identical, peak RSS +2 to +5 MB. Against iteration 12 (same load pattern): enwik6 -9.9% / -19%, enwik_2m -6.3% / -12.9%. Dedicated side-by-side runs of the iteration-13 compressor on enwik6 with and without the variable: 261.5 / 266.7 / 250.1 s against 282.0 / 282.3 / 266.2 s (-5.5% to -7.3%); a pair that both had it: 242.9 / 251.6 s against 257.6-264.8 s for pairs without (-5.3%). Developer builds that are not packed do not get the variable; set it by hand |
| 16 | KEEP | weights format v5 (`models/6m-q4-fp32-m8.tfwc5`): the 4-bit tree that codes an int4 weight is selected, out of 21, by the mean magnitude of the weights already decoded in the same row and in the same column (rows and columns of the matrices differ in spread; the values themselves are i.i.d.). Weights 2,841,161 -> 2,838,964 (-2,197), decoder code +136 packed. The static-entropy estimate had promised -5.3 KB; the exact evaluation with the adaptive coder showed that one adaptive tree already captured more than half of that | 3,162,772 (**-2,061**; 220 s / 264 s) | 3,289,375 (**-2,061**; 470 s / 513 s) | payload and transformer loss identical on both proxies (the loader builds the same model). Tried on top without gain: 2-D (row x column) buckets, carrying sums across tensors, adaptation limits 255/511/4095. Details in `cpp_infer/COMPRESSION.md` |
| 17 | KEEP | dictionary-only models. The embedded dictionary (44,515 words, sorted alphabetically within topic groups; 94% of the lines are greater than the line before) is coded by the predictor without the transformer. In that mode only, the context manager now tracks the previous line and the predictor adds three indirect models keyed by the bytes above (byte at the same column and the next one, whether the line still equals the line above, the column; one of them also with the last two bytes) and puts (byte above, equal flag) and (equal flag, column) into the weight-set selectors of two first-layer mixers that used only the partial byte before. Coded dictionary 100,860 -> 99,543 (-1,317), code +305 packed. The same models as inputs of the main stream were neutral to harmful (enwik6 payload +1 / +2 bytes with two / three of them), hence dictionary-only: the main stream's model is untouched | 3,161,760 (**-1,012**; 225 s / 261 s) | 3,288,363 (**-1,012**; 459 s / 488 s) | payload and transformer loss identical on both proxies. 20 context variants were tried on the dictionary (36 s each): two-lines-above, remaining length of the word above, match length and order-2 combinations all within 100 bytes of the kept set; with six models -1,118 before code. The packer prototype had promised -11% from such contexts; the full model already had most of it through ppmd and the match models |
| 18 | KEEP | `cmpack` learns x86-64. A fresh profile first (800 gdb samples with huge pages on: 42% of the time in the transformer's dense int8 kernels, 30% in their two hottest loops, which stream the weights out of L3 and which the author's `cpp_infer/MACHINE.md` already tuned against a packed-int4 variant; 32% in the cmix part, of which the mixer dot products are 5%): no credible 5% there, so back to bytes. The packer's contexts were masks over the last 8 bytes, blind to instruction boundaries. Now a small instruction tracker (a state machine over prefix / opcode map / ModRM / SIB / displacement / immediate, driven by a 128-byte opcode table) tells the model which field of which instruction the next byte belongs to. That state is hashed into 11 of the 15 mask contexts (which state per context: greedy search), two new contexts use it alone (opcodes of this and the two previous instructions; last three bytes of this instruction), and it selects the weight sets of three of the seven mixers. With 34 inputs the mixers want half the learning rate (-1.3 KB by itself), slower counters and smaller initial weights. Coded program 94,309 -> 84,267; stub 2,830 -> 3,888 | 3,152,776 (**-8,984**; 241 s / 303 s) | 3,279,379 (**-8,984**; 481 s / 507 s) | payload and transformer loss identical. Unpacking takes 2.7 s per process start instead of 2.1 s. The timings were taken while packer experiments used the other cores. Tried without gain: opcode-selected mixers, an eighth mixer (-108 at best), storing the converted addresses most significant byte first (+3.0 KB with the present masks), tracker state in the APM (-59) |
| 19 | KEEP | `cmpack`: the instruction tracker also drives the address transform. Before the binary is modelled, relative 32-bit displacements are made absolute so that repeated targets look alike; until now a heuristic found them (e8/e9, 0f 8x, and ModRM `xx000101` after 13 common opcodes). The tracker knows exactly where the rel32 of call/jmp/jcc and every rip-relative displacement is, including those of the many AVX instructions that load constants, and it takes the same path through the converted program as through the original because it only counts displacement and immediate bytes. Coded program 84,267 -> 83,096; the stub got 19 bytes smaller (3,869) because the opcode list is gone | 3,151,586 (**-1,190**; 231 s / 272 s) | 3,278,189 (**-1,190**; 484 s / 506 s) | payload identical. A greedy re-search of the 15 context masks and their modes on top (32 candidate masks per slot) had found 15 bytes after 6 slots and was stopped; an eighth mixer (-102) and tracker state in the APM (-62) are not worth their code |
| 20 | KEEP | dictionary-only mixer selectors, second round. Four more of the 23 first-layer mixers have their weight sets selected by the line above when the dictionary is coded: two by the next byte of the line above (they both used the last byte, at two learning rates), one by the two bytes above with the equal flag, one by the current byte with the equal flag and the column (these two used character classes of the last bytes, which say little in a list of lower-case words). `UpdateLines()` now runs after the other per-byte updates so that it can overwrite their selectors. Coded dictionary 99,543 -> 99,348 (-195), code +39 packed | 3,151,430 (**-156**; 232 s / 275 s) | 3,278,033 (**-156**; 448 s / 508 s) | payload and transformer loss identical; the main stream's model is untouched. 20 further variants (other selector formulas for these and three more mixers, learning rates x0.5 to x3 for either mixer layer) were within 60 bytes: the dictionary is at 1.93 bits per character and this vein is exhausted |
