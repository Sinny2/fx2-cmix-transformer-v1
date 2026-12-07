// weights_io_compressed: decoder for the losslessly compressed weights file
// written by pysrc/weights_compress.py (must stay in exact sync with it).
//
// format v3, magic FX2TFWC3: one range-coded stream of adaptive bits (16-bit
// probabilities whose update step is 1/(count + 2), the count saturating at
// a per-model limit); rope.sin/rope.cos are not stored but recomputed with a
// bit-exact host port of CUDA libdevice __nv_sinf/__nv_cosf; DT_I8 uses a
// 15-symbol tree, DT_BF16 hi/lo byte models, DT_F32/DT_I32 per-byte-plane
// models, names an order-2 character model and metadata an order-1 byte
// model.
//
// The older FX2TFWC1/FX2TFWC2 formats are no longer decoded here (the
// submission binary pays for every byte of code); pysrc/weights_compress.py
// still reads them and converts them to v3.
//
// format v4 (compiled with -DFX2_WEIGHTS_STREAM, which is how the submission
// is built; v3 is not decoded then): the same payload encodings and bit
// models as v3 and nothing else -- no magic, no tensor count, no names, no
// types, no shapes. The tensors follow each other in the order the loader
// asks for them (WeightsStream::get in weights_io.h), and the loader says
// what type and shape it expects. config.ints/config.kimi and the rope
// tables are not in the stream.
//
// format v5 (what -DFX2_WEIGHTS_STREAM decodes now): v4 with one of 21 int4
// trees selected for each weight by how large the weights decoded so far in
// its row and in its column are (pysrc/weights_compress.py int4_contexts).

#include "weights_io.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace fx2 {

namespace {

[[noreturn]] void die(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "weights_io_compressed: ");
  std::vfprintf(stderr, fmt, ap);
  std::fprintf(stderr, "\n");
  va_end(ap);
  std::exit(1);
}

#ifndef FX2_WEIGHTS_STREAM
size_t dtype_size(uint8_t dtype) {
  switch (dtype) {
    case DT_I8:
      return 1;
    case DT_BF16:
      return 2;
    case DT_F32:
      return 4;
    case DT_I32:
      return 4;
    default:
      die("unknown dtype code %u", unsigned(dtype));
  }
}

// payload encodings (pysrc/weights_compress.py)
enum : uint8_t {
  ENC_INT4 = 1,
  ENC_BF16 = 2,
  ENC_PLANE4 = 3,
  ENC_ROPE_SIN = 4,
  ENC_ROPE_COS = 5,
};

#endif

// --- bit-exact host port of CUDA libdevice __nv_sinf/__nv_cosf --------------
// transcribed from the __nv_sinf/__nv_cosf LLVM IR of CUDA 13.0's
// libdevice.10.bc; verified bit-identical to the rope tables computed by
// torch.sin/cos on CUDA over all 8388608 table entries (incl. 25457
// Payne-Hanek slowpath arguments).  cos(a) is sin's body with quadrant + 1.

inline float fbits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

const uint32_t kI2OverPi[6] = {0x3C439041u, 0xDB629599u, 0xF534DDC0u,
                               0xFC2757D1u, 0x4E441529u, 0xA2F9836Eu};

// __internal_trig_reduction_slowpath: Payne-Hanek for |a| >= 105615
float trig_slowpath(float a, int* quadrant) {
  uint32_t ia;
  std::memcpy(&ia, &a, 4);
  uint32_t sign = ia & 0x80000000u;
  int32_t e = (int32_t)((ia >> 23) & 0xffu) - 128;
  ia = (ia << 8) | 0x80000000u;

  uint32_t result[7];
  uint32_t hi = 0;
  for (int k = 0; k < 6; k++) {
    uint64_t p = (uint64_t)kI2OverPi[k] * ia + hi;
    result[k] = (uint32_t)p;
    hi = (uint32_t)(p >> 32);
  }
  result[6] = hi;

  int idx = 4 - ((uint32_t)e >> 5);  // e >= 16 on this path
  int sh = e & 31;
  uint32_t rhi = result[idx + 2], rlo = result[idx + 1];
  if (sh) {
    rhi = (result[idx + 2] << sh) + (result[idx + 1] >> (32 - sh));
    rlo = (result[idx + 1] << sh) + (result[idx] >> (32 - sh));
  }
  uint32_t q = rhi >> 30;
  uint32_t nhi = (rhi << 2) + (rlo >> 30);
  uint32_t nlo = rlo << 2;
  uint32_t top = nhi >> 31;
  q += top;
  int32_t qi = (int32_t)q;
  if (sign) qi = -qi;
  uint32_t s2 = sign;
  if (top) {
    nhi = ~nhi;
    nlo = ~nlo;
    s2 = sign ^ 0x80000000u;
  }
  *quadrant = qi;
  int64_t prod = (int64_t)(((uint64_t)nhi << 32) | nlo);
  double dscale;
  uint64_t dbits = 0x3BF921FB54442D19ull;  // pi/2 * 2^-64
  std::memcpy(&dscale, &dbits, 8);
  float r = (float)((double)prod * dscale);
  if (s2) r = -r;
  return r;
}

// __nv_sinf(a) for cos_bias 0, __nv_cosf(a) for cos_bias 1
float sincosf_cuda(float a, int cos_bias) {
  int i = (int)lrintf(a * fbits(0x3F22F983u));  // __float2int_rn(a * 2/pi)
  float j = (float)i;
  float t = fmaf(j, fbits(0xBFC90FDAu), a);
  t = fmaf(j, fbits(0xB3A22168u), t);
  t = fmaf(j, fbits(0xA7C234C5u), t);
  if (fabsf(a) >= 105615.0f) {
    if (std::isinf(a)) {
      t = a * 0.0f;
      i = 0;
    } else {
      t = trig_slowpath(a, &i);
    }
  }
  i += cos_bias;
  float x2 = t * t;
  float base = (i & 1) ? 1.0f : t;
  float p = fmaf(x2, base, 0.0f);
  float c = (i & 1) ? fmaf(fbits(0x37CBAC00u), x2, fbits(0xBAB607EDu))
                    : fbits(0xB94D4153u);
  c = fmaf(c, x2, (i & 1) ? fbits(0x3D2AAABBu) : fbits(0x3C0885E4u));
  c = fmaf(c, x2, (i & 1) ? fbits(0xBEFFFFFFu) : fbits(0xBE2AAAA8u));
  float z = fmaf(c, p, base);
  if (i & 2) z = fmaf(z, -1.0f, 0.0f);
  return z;
}

// --- adaptive binary range decoder (LZMA-style carry-less range coder) ------

// an adaptive bit: the probability of a 0 (16 bits) and the number of
// updates so far (saturating at the model's limit)
struct Bit {
  uint16_t p = 32768;
  uint16_t n = 0;
};

// count limits per model (pysrc/weights_compress.py _LIMIT_*)
enum : uint32_t {
  LIMIT_META = 126,  // v3 only
  LIMIT_NAME = 4,    // v3 only
  LIMIT_INT4 = 1023,
  LIMIT_BF16_HI = 8,
  LIMIT_BF16_LO = 16,
  LIMIT_PLANE = 60,
};

struct BinDecoder {
  const uint8_t* p;
  const uint8_t* end;
  uint32_t range = 0xFFFFFFFFu;
  uint32_t code = 0;

  // data: the encoder's output without its first byte (the initial zero
  // cache of the carry propagation, which v3 files still carry)
  BinDecoder(const uint8_t* data, size_t len) : p(data), end(data + len) {
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return p < end ? *p++ : 0; }
  int decode_bit(Bit* b, uint32_t limit) {
    uint32_t bound = (range >> 16) * b->p;
    uint32_t q = b->p;
    int bit;
    if (code < bound) {
      range = bound;
      q += (65536 - q) / (b->n + 2u);
      if (q > 65536 - 32) q = 65536 - 32;
      bit = 0;
    } else {
      code -= bound;
      range -= bound;
      q -= q / (b->n + 2u);
      if (q < 32) q = 32;
      bit = 1;
    }
    b->p = uint16_t(q);
    if (b->n < limit) b->n++;
    while (range < (1u << 24)) {
      code = (code << 8) | byte();
      range <<= 8;
    }
    return bit;
  }
  // bits: (1 << nbits) entries, indices 1.. used
  uint32_t decode_tree(Bit* bits, int nbits, uint32_t limit) {
    uint32_t node = 1;
    for (int k = 0; k < nbits; k++)
      node = (node << 1) | decode_bit(&bits[node], limit);
    return node - (1u << nbits);
  }
};

#ifdef FX2_WEIGHTS_STREAM

// the adaptive model set of the stream (pysrc/weights_compress.py _Models3
// without the name and metadata models)
struct Models {
  std::vector<Bit> int4;     // 21 4-bit trees, symbols 0..14
  std::vector<Bit> bf16_hi;  // byte tree
  std::vector<Bit> bf16_lo;  // hi byte -> byte tree
  std::vector<Bit> plane;    // 4 byte trees (byte position mod 4)

  Models() : int4(16 * 21), bf16_hi(256), bf16_lo(256 * 256), plane(4 * 256) {}
};

}  // namespace

struct WeightsStream::State {
  std::vector<uint8_t> buf;
  BinDecoder dec;
  Models m;
  std::vector<std::unique_ptr<WTensor>> tensors;

  explicit State(std::vector<uint8_t> data)
      : buf(std::move(data)), dec(buf.data(), buf.size()) {}
};

WeightsStream::WeightsStream(const char* path) {
  std::vector<uint8_t> buf;
  FILE* f = std::fopen(path, "rb");
  if (!f) die("cannot open %s", path);
  uint8_t chunk[4096];
  size_t n;
  while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0)
    buf.insert(buf.end(), chunk, chunk + n);
  std::fclose(f);
  s_ = new State(std::move(buf));
}

WeightsStream::~WeightsStream() { delete s_; }

const WTensor& WeightsStream::get(uint8_t dtype,
                                  std::initializer_list<uint32_t> shape) {
  BinDecoder& dec = s_->dec;
  Models& m = s_->m;
  s_->tensors.emplace_back(new WTensor);
  WTensor& t = *s_->tensors.back();
  t.dtype = dtype;
  t.shape = shape;
  size_t numel = 1;
  for (uint32_t d : shape) numel *= d;
  t.numel = numel;
  if (dtype == DT_I8) {
    // a matrix, row by row. The tree is selected by 16 x the mean |weight|
    // so far in the row plus the same for the column, each once it covers
    // 16 weights (int4_contexts in pysrc/weights_compress.py).
    t.data.resize(numel);
    const uint32_t cols = shape.begin()[1];
    std::vector<uint32_t> col_sum(cols);
    uint32_t row_sum = 0;
    for (size_t k = 0; k < numel; k++) {
      const uint32_t r = uint32_t(k / cols), c = uint32_t(k % cols);
      if (c == 0) row_sum = 0;
      uint32_t context = 0;
      if (r >= 16 || c >= 16) {
        uint32_t spread = (c >= 16 ? 16 * row_sum / c : 0) +
                          (r >= 16 ? 16 * col_sum[c] / r : 0);
        if (r < 16 || c < 16) spread *= 2;
        int bucket = (int(spread) - 70) / 4;
        context = uint32_t(bucket < 0 ? 0 : bucket > 17 ? 17 : bucket) + 3;
      }
      int v = int(dec.decode_tree(&m.int4[context * 16], 4, LIMIT_INT4)) - 7;
      t.data[k] = uint8_t(v);
      row_sum += uint32_t(v < 0 ? -v : v);
      col_sum[c] += uint32_t(v < 0 ? -v : v);
    }
  } else if (dtype == DT_BF16) {
    t.data.resize(numel * 2);
    for (size_t k = 0; k < numel; k++) {
      uint32_t hi = dec.decode_tree(m.bf16_hi.data(), 8, LIMIT_BF16_HI);
      uint32_t lo = dec.decode_tree(&m.bf16_lo[hi * 256], 8, LIMIT_BF16_LO);
      t.data[2 * k] = uint8_t(lo);  // little endian, like the v3 decoder
      t.data[2 * k + 1] = uint8_t(hi);
    }
  } else {  // DT_F32, DT_I32
    t.data.resize(numel * 4);
    for (size_t k = 0; k < numel * 4; k++)
      t.data[k] =
          uint8_t(dec.decode_tree(&m.plane[(k & 3) * 256], 8, LIMIT_PLANE));
  }
  return t;
}

void WeightsStream::rope_table(const float* inv_freq, size_t n_pos,
                               size_t n_freq, int cos_bias, float* out) {
  for (size_t pos = 0; pos < n_pos; pos++)
    for (size_t col = 0; col < n_freq; col++)
      out[pos * n_freq + col] = sincosf_cuda(float(pos) * inv_freq[col], cos_bias);
}

#else  // !FX2_WEIGHTS_STREAM

// the adaptive model set of the stream (pysrc/weights_compress.py _Models3)
struct Models {
  std::vector<Bit> meta;     // order-1: prev byte -> byte tree
  uint8_t meta_prev = 0;
  std::vector<Bit> name;     // order-2: (prev2, prev1) -> byte tree
  std::vector<Bit> int4;     // 4-bit tree, symbols 0..14
  std::vector<Bit> bf16_hi;  // byte tree
  std::vector<Bit> bf16_lo;  // hi byte -> byte tree
  std::vector<Bit> plane;    // 4 byte trees (byte position mod 4)

  Models()
      : meta(256 * 256),
        name(size_t(65536) * 256),
        int4(16),
        bf16_hi(256),
        bf16_lo(256 * 256),
        plane(4 * 256) {}
};

}  // namespace

WeightsFile WeightsFile::load_compressed(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) die("cannot open %s", path);
  std::fseek(f, 0, SEEK_END);
  long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (size < 12) die("%s: too small", path);
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  if (std::fread(buf.data(), 1, buf.size(), f) != buf.size())
    die("%s: short read", path);
  std::fclose(f);
  if (std::memcmp(buf.data(), "FX2TFWC3", 8) != 0) die("%s: bad magic", path);
  uint32_t n_tensors;
  std::memcpy(&n_tensors, buf.data() + 8, 4);

  if (size < 13) die("%s: too small", path);
  BinDecoder dec(buf.data() + 13, buf.size() - 13);
  Models m;

  auto get_meta = [&]() -> uint8_t {
    uint8_t b = uint8_t(
        dec.decode_tree(&m.meta[size_t(m.meta_prev) * 256], 8, LIMIT_META));
    m.meta_prev = b;
    return b;
  };

  WeightsFile wf;
  wf.tensors.reserve(n_tensors);
  for (uint32_t i = 0; i < n_tensors; i++) {
    uint32_t name_len = get_meta();
    std::string name(name_len, '\0');
    uint32_t c2 = 0, c1 = 0;
    for (uint32_t k = 0; k < name_len; k++) {
      uint32_t ch = dec.decode_tree(&m.name[size_t((c2 << 8) | c1) * 256], 8,
                                    LIMIT_NAME);
      name[k] = char(ch);
      c2 = c1;
      c1 = ch;
    }

    WTensor t;
    t.dtype = get_meta();
    dtype_size(t.dtype);  // validates the code
    uint32_t ndim = get_meta();
    if (ndim > 8) die("%s: %s: absurd ndim %u", path, name.c_str(), ndim);
    t.shape.resize(ndim);
    size_t numel = 1;
    for (uint32_t d = 0; d < ndim; d++) {
      uint32_t v = 0;
      for (int k = 0; k < 4; k++) v |= uint32_t(get_meta()) << (8 * k);
      t.shape[d] = v;
      numel *= v;
    }
    t.numel = numel;
    size_t bytes = numel * dtype_size(t.dtype);
    t.data.resize(bytes);
    uint8_t encoding = get_meta();

    switch (encoding) {
      case ENC_INT4: {
        if (t.dtype != DT_I8) die("%s: %s: ENC_INT4 on dtype %u", path,
                                  name.c_str(), unsigned(t.dtype));
        int8_t* out = reinterpret_cast<int8_t*>(t.data.data());
        for (size_t k = 0; k < numel; k++)
          out[k] = int8_t(int(dec.decode_tree(m.int4.data(), 4, LIMIT_INT4)) - 7);
        break;
      }
      case ENC_BF16: {
        if (t.dtype != DT_BF16) die("%s: %s: ENC_BF16 on dtype %u", path,
                                    name.c_str(), unsigned(t.dtype));
        uint16_t* out = reinterpret_cast<uint16_t*>(t.data.data());
        for (size_t k = 0; k < numel; k++) {
          uint32_t hi = dec.decode_tree(m.bf16_hi.data(), 8, LIMIT_BF16_HI);
          uint32_t lo = dec.decode_tree(&m.bf16_lo[hi * 256], 8, LIMIT_BF16_LO);
          out[k] = uint16_t((hi << 8) | lo);
        }
        break;
      }
      case ENC_PLANE4: {
        if (dtype_size(t.dtype) != 4)
          die("%s: %s: ENC_PLANE4 on dtype %u", path, name.c_str(),
              unsigned(t.dtype));
        for (size_t k = 0; k < bytes; k++)
          t.data[k] = uint8_t(
              dec.decode_tree(&m.plane[(k & 3) * 256], 8, LIMIT_PLANE));
        break;
      }
      case ENC_ROPE_SIN:
      case ENC_ROPE_COS: {
        if (t.dtype != DT_F32 || ndim != 2)
          die("%s: %s: bad rope tensor", path, name.c_str());
        if (!wf.has("rope.inv_freq"))
          die("%s: %s: rope.inv_freq not decoded yet", path, name.c_str());
        const WTensor& inv = wf.get("rope.inv_freq");
        if (inv.dtype != DT_F32 || inv.numel != t.shape[1])
          die("%s: %s: rope.inv_freq mismatch", path, name.c_str());
        const float* invf = inv.f32();
        float* out = reinterpret_cast<float*>(t.data.data());
        int cos_bias = encoding == ENC_ROPE_COS ? 1 : 0;
        for (size_t pos = 0; pos < t.shape[0]; pos++)
          for (size_t col = 0; col < t.shape[1]; col++)
            out[pos * t.shape[1] + col] =
                sincosf_cuda(float(pos) * invf[col], cos_bias);
        break;
      }
      default:
        die("%s: %s: unknown encoding %u", path, name.c_str(),
            unsigned(encoding));
    }

    if (!wf.tensors.emplace(name, std::move(t)).second)
      die("%s: duplicate tensor %s", path, name.c_str());
  }
  return wf;
}

#endif  // FX2_WEIGHTS_STREAM

}  // namespace fx2
