# Lossless weights-file compression

Alternative save (Python) / load (C++) functions for `cpp_infer/data/weights.bin`.
The original `write_tensor_file` / `WeightsFile::load` are untouched;
`bin/test_weights_compressed <reference.bin> <compressed>` verifies that both
loaders yield bit-for-bit identical tensors.

- encoder / Python decoder: `pysrc/weights_compress.py`
  (`write_tensor_file_v1/v2`, `read_tensor_file_v1/v2`, CLI
  `compress` (v2) / `compress1` (v1) / `decompress` / `verify`)
- C++ decoder: `WeightsFile::load_compressed` in
  `src/weights_io_compressed.cpp` (dispatches on the magic; compiled `-Os`,
  it is load-time-only code)

## Results (reference file: 39,615,533 bytes)

| format | size | ratio |
|---|---|---|
| FX2TFW01 (original) | 39,615,533 | 1.00x |
| FX2TFWC1 (v1: log2(15) bits/int4 weight, rest raw) | 36,613,691 | 1.08x |
| FX2TFWC2 (v2: everything below) | 2,930,652 | 13.52x |

v1 stores each of the 5,868,864 quantized int4 weights (15 possible values,
[-7, 7]) at log2(15) = 3.907 bits via a range coder with a uniform 1/15 model;
bf16/f32/i32 payloads and metadata stay raw.

## v2: ideas tried, and gain vs. decompressor-code cost

Marginal decompressor code measured on `-Os` `.text` by ablating one feature
at a time (whole v1+v2 decoder: 4,889 bytes of code; at the default `-O3` it
inflates to 20.7 KB for zero benefit, hence the `-Os` rule in the Makefile).

| idea | bytes saved | marginal code | kept |
|---|---|---|---|
| recompute rope.sin/rope.cos instead of storing (33,554,432 B of f32) | 33,554,432 | 1,160 B | yes |
| int4: adaptive 15-symbol bit-tree instead of uniform 1/15 (3.786 vs 3.907 bits/weight) | 63,347 | 202 B | yes |
| bf16 scales: adaptive hi-byte model + lo-byte model contexted on hi (52,166 B raw -> 23,377) | 28,789 | 324 B | yes |
| non-rope f32 + i32: per-byte-plane adaptive models (113,216 B raw -> 97,312) | 15,904 | 196 B | yes |
| tensor names: order-2 adaptive char model (22,213 B raw -> 5,038) | 17,175 | ~0 B | yes |
| metadata (dtype/ndim/shape/lengths): order-1 byte model (6,672 B raw -> 1,622) | 5,050 | shared | yes |

Ideas measured and **not** used:
- order-1 context for int4 weights (previous weight): conditional entropy
  3.7858 vs 3.7860 bits — the quantized weights are essentially i.i.d.
- per-tensor int4 frequency tables: +3.7 KB over global adaptive at best,
  adaptation already captures it.
- rope as correctly-rounded sin + coded ulp deltas (the fallback if exact
  recomputation had failed): deltas are only {-1,0,+1} but cost 0.63
  bits/value even with rounding-boundary-distance context, ~660 KB total —
  obsoleted by the exact reproduction.

## Recomputing the rope tables bit-exactly

`rope.sin`/`rope.cos` are `torch.outer(arange(131072), inv_freq).sin()/.cos()`
computed in fp32 on CUDA — 85% of the file, but fully determined by the
128-byte `rope.inv_freq`. The decoder reproduces CUDA's `sinf`/`cosf`
bit-exactly with a host port of libdevice `__nv_sinf`/`__nv_cosf`, transcribed
from the LLVM IR of `/usr/local/cuda/nvvm/libdevice/libdevice.10.bc` (CUDA
13.0): Cody-Waite 3-step FMA reduction for |a| < 105615, Payne-Hanek integer
reduction above, shared polynomial kernel (cos = sin with quadrant + 1).
Verified bit-identical on all 8,388,608 table entries, including the 25,457
Payne-Hanek arguments (position*inv_freq[0] >= 105615).

The Python encoder verifies recomputability before dropping the tables (and
falls back to storing them if the check fails, e.g. for a checkpoint whose
tables came from different hardware). Its emulation reproduces `fmaf` exactly:
double arithmetic (exact product + one rounding) with a detect-and-redo of
double-rounding hazards via exact rational arithmetic.

## v3: a better adaptive bit model (what the submission embeds)

v2's bit model is LZMA's: 11-bit probabilities moved 1/32 of the way towards
each coded bit. For data this close to stationary that is the wrong model
twice over: the constant 1/32 step keeps every probability jittering around
its true value, and 11 bits cannot represent the skewed ones precisely. The
int4 stream alone came out 25.7 KB above its order-0 entropy.

v3 keeps every context, tree and payload encoding of v2 and replaces only the
bit model: 16-bit probabilities, and a per-bit count `n` so that the update
step is `1/(n + 2)` -- the probability is the running frequency while the
count is small, and an exponential average with window `limit` once it
saturates. The limit is a per-model constant, tuned on this file:

| model | limit | reason |
|---|---|---|
| int4 weight tree | 1023 | i.i.d. source; larger limits gain < 100 B |
| bf16 hi / lo byte | 8 / 16 | few symbols per context, drifting |
| f32/i32 byte planes | 60 | |
| tensor names | 4 | sparse order-2 contexts |
| metadata | 126 | |

| format | size |
|---|---|
| FX2TFWC2 | 2,930,652 |
| FX2TFWC3 | 2,897,798 (-32,854) |

The v1/v2/raw paths were removed from the C++ decoder, which now reads v3
only; `pysrc/weights_compress.py` still reads every version.

    python -m pysrc.weights_compress recompress3 in.tfwc2 out.tfwc3

converts without torch and verifies the result by decoding it again.

Tried and rejected for v3: contexts for the int4 weights (previous weight,
row or column position, per-tensor models: all <= 1 KB, the weights are
i.i.d. to within noise).

## v4: a headerless stream (iterations 12-15)

A v3 file spends 3,085 bytes on tensor names, dtypes and shapes, 12 on a
magic and a tensor count, and stores two config tensors. None of that is
information for the submission's loader: `OptModel::load`
(`src/opt/arena_build.cpp`) asks for every tensor exactly once, in a fixed
order, and states the dtype and shape it expects; the payload encoding
follows from the dtype; the config tensors were only compared with
compile-time constants.

A v4 file is therefore just the range-coded payloads of v3 (same bit models,
same limits) in the order of the loader's requests. With
`-DFX2_WEIGHTS_STREAM` (the main `makefile` sets it) `arena_build.cpp` reads
from a `WeightsStream` (`weights_io.h`), tensor names are not even built
(`TName` is an empty type), and neither `weights_io.cpp` nor the v3 decoder
is linked. Without the define everything is as before, so cpp_infer's own
tools keep reading the named formats.

    python -m pysrc.weights_compress convert4 models/x.tfwc3 models/x.tfwc4

writes the stream in `stream_order()` (which mirrors the loader and asserts
that it covers every stored tensor) and decodes it again to compare. A v4
file cannot be decoded without that order and the shapes, i.e. without the
v3 file it came from, which stays in `models/`.

| | v3 | v4 |
|---|---|---|
| weights file | 2,844,425 | 2,841,161 (-3,264) |
| decompressor binary, packed | 99,917 | 97,217 (-2,700) |

Proof that the loader builds the same model from both: the compressed
proxies are byte-identical and the transformer's loss is unchanged to the
last printed digit (`experiments.csv`, iteration 11 vs 12).

## v5: int4 trees chosen by row and column magnitude (embedded since iteration 16)

v3's search for structure in the int4 matrices (99% of the file) looked at
the neighbouring *values* and found nothing. What does carry information is
the *spread*: rows and columns of a matrix differ in how large their weights
are (a row is one output unit, a column one input), and the 4-bit tree that
codes a weight should be the one for the spread at its position.

v5 is the v4 stream with 21 adaptive int4 trees instead of one. For the
weight at (row r, column c), with the weights before it in row-major order
already decoded:

    spread = 16 * (sum of |w| over the row so far) / c           if c >= 16
           + 16 * (sum of |w| over the column so far) / r        if r >= 16
    (doubled if only one of the two terms is available)
    tree   = 0                                  if r < 16 and c < 16
           = 3 + clamp((spread - 70) / 4, 0, 17) otherwise

(trees 1 and 2 are unused; the constants are in `int4_contexts()` of
`pysrc/weights_compress.py` and in `WeightsStream::get`.) Everything else is
v4: same adaptation limit (1023), same order, same float coding.

    python -m pysrc.weights_compress convert5 models/x.tfwc3 models/x.tfwc5

| | v4 | v5 |
|---|---|---|
| weights file | 2,841,161 | 2,838,964 (-2,197) |
| decompressor binary, packed | 96,822 | 96,958 (+136) |

What did not help on top (exact evaluation with the adaptive models, not
entropy estimates, which overstate the gain by more than 2x because one
adaptive tree already tracks slow drifts): separate row and column buckets
(2-D context), carrying the row/column sums from one tensor to the next,
other adaptation limits (255, 511, 4095), finer buckets.

## Rounding the float32 side tensors (lossy for the model, not for enwik9)

Besides the 5.87M int4 weights the model has 28,281 float32 parameters
(the Kimi attention's convolution weights, `dt_bias`, `beta_projection`,
norm gates, residual coefficients). Their low mantissa bits are incompressible
and cost 3.5 KB per bit across the file, yet the model was trained in
bfloat16 (7 mantissa bits) for 576 of its 592 epochs.
`round3 <in> <out> <bits>` rounds them to the nearest value with `<bits>`
mantissa bits (`rope.inv_freq` is left alone: the rope tables are recomputed
from it). The submission embeds `models/6m-q4-fp32-m8.tfwc3`, 8 bits:

| mantissa bits | file size | saved |
|---|---|---|
| 23 (exact) | 2,897,798 | |
| 12 | 2,858,696 | 39,102 |
| 10 | 2,851,554 | 46,244 |
| **8** | **2,844,425** | **53,373** |
| 6 | 2,837,368 | 60,430 |

Effect on the transformer's loss, enwik6 proxy (552,326 tokens, exact weights
1.272582 nats/token); "mirror" is the perturbation with the opposite sign,
`w - (round(w) - w)`:

| weights | loss | delta |
|---|---|---|
| 10 bits | 1.272671 | +8.9e-5 |
| 8 bits | 1.272492 | -9.0e-5 |
| 8 bits, mirror | 1.272699 | +11.7e-5 |
| 6 bits | 1.272785 | +20.3e-5 |
| 6 bits, mirror | 1.272664 | +8.2e-5 |

Any perturbation, however small, moves the loss of this sample by about
+-1e-4 nats/token: the int8 activation quantizers flip here and there and the
sample is short. That part is noise with either sign and averages out over
enwik9 (1000x more tokens: about +-3e-6 nats/token, +-0.3 KB). The systematic
part is the mean of a perturbation and its mirror: +1.4e-5 at 8 bits (not
distinguishable from zero), +14e-5 at 6 bits, consistent with the quadratic
growth one expects around a trained optimum. In enwik9 bytes (1 nat/token =
105.7 MB): 8 bits costs about 1 KB and saves 53.4 KB; 6 bits costs about
15 KB and saves 60.4 KB. Hence 8.

The compressor and the decompressor read the same embedded file, so the
archive stays exactly lossless whatever the weights are.

## Stream format (v2 and v3)

`FX2TFWC2`/`FX2TFWC3` magic, `u32 n_tensors`, then a single range-coded
stream of adaptive bits with bit-tree symbol coding (v2: 11-bit
probabilities, shift-5 update; v3: 16-bit probabilities, count-based update,
`bound = (range >> 16) * p`). Per tensor: name length + name chars + dtype +
ndim + 4-byte dims + encoding byte, then the payload per the encoding
(`ENC_RAW/INT4/BF16/PLANE4/ROPE_SIN/ROPE_COS`). The Python encoder and the
decoder must stay in exact sync.

Decode time for the full file: < 0.3 s single-threaded (EPYC 7702).
