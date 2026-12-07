// The model of cmpack, the packer of the decompressor binary. Shared, as it
// is, by the packer (cmpack.cpp) and by the unpacking stub that becomes the
// first bytes of the archive (stub.cpp), so that both make the same
// predictions. Integer arithmetic only, no library calls, and all state in
// one block of memory that has to be zero when cm_init is called (calloc in
// the packer, a fresh anonymous mmap in the stub).
//
// It is a small context-mixing model in the style of lpaq, tuned on the
// binary it packs (x86-64 code and a few tables, ~300KB):
//
//   * 15 contexts, each a bit mask over the last 8 bytes (chosen by a greedy
//     search on the binary). A context selects
//     a slot in a hashed table per bit; a slot holds an adaptive probability
//     and the last 7 bits seen in it, and that bit history selects a second
//     adaptive probability. Both go to the mixers (30 inputs);
//   * a match model: the bit that followed the last occurrence of the
//     preceding 4+ bytes, weighted by the length of the match;
//   * 7 mixers (weight sets selected by 7 different small contexts), their
//     outputs averaged in the logistic domain;
//   * two interpolating adaptive probability maps on the result, averaged
//     with it;
//   * before all of that, the 32-bit displacements of calls, jumps and the
//     most common rip-relative operands are made absolute (cm_x86), which
//     makes repeated targets look alike.
//
// UPX's LZMA packs the same binary to 123.0KB, this to ~96.5KB plus a stub
// of ~3KB.
#ifndef CMPACK_MODEL_H
#define CMPACK_MODEL_H

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define CM_NCTX 15
#define CM_BITS 22      // slots per context table: 2^22
#define CM_HBITS 7      // bits of history kept per slot
#define CM_NMIX 7
#define CM_NIN (2 * CM_NCTX + 2)
#define CM_LIMIT 45     // adaptation rate limit of the slot probabilities
#define CM_HLIMIT 255   // ... of the history-selected probabilities
#define CM_MMIN 4       // shortest match the match model follows
#define CM_W0 (1 << 14) // initial mixer weight (1.0 is 1 << 16)
#define CM_LR 2
#define CM_APM_RATE 5

typedef struct {
  // The small state first: the stub addresses it with short displacements.
  u32 c0;        // bits of the current byte, with a leading 1
  u32 bpos;
  u64 h8;        // the last 8 bytes
  u32 pos;       // bytes so far
  u32 match_ptr;
  u32 match_len;
  u32 apm_i1, apm_i2;
  const u8* buf; // the bytes so far (the caller appends to it)
  int sel[CM_NMIX];
  int mix_pr[CM_NMIX];
  u32 hash[CM_NCTX];
  u32 idx[CM_NCTX];
  int st[CM_NIN];
  short stretch[4096];
  // Stored so that all-zero memory is the initial state: probabilities are
  // kept xor 0x80000000 (22-bit probability of a 1 above a 10-bit count),
  // histories minus 1 (a history has a leading 1 bit), weights minus CM_W0.
  u32 hmap[CM_NCTX << (CM_HBITS + 1)];
  int weight[CM_NMIX * 256 * CM_NIN];
  u16 apm1[1024 * 33];
  u16 apm2[65536 * 33];
  u32 match[1 << 20];
  u8 hist[CM_NCTX << CM_BITS];
  u32 slot[CM_NCTX << CM_BITS];
} CM;

static const u64 cm_masks[CM_NCTX] = {
    0x0ull, 0xffull, 0xffffull, 0xffff0000ull, 0xffc0ull, 0xffff00000000ull,
    0xe0e0e0e0ull, 0xffff0000ffull, 0xffff00ull, 0xff000000000000ffull,
    0xff00ffull, 0xf0ull, 0xffff0000000000ull, 0xff00ff00ull, 0xff0000ull};

static const short cm_squash_table[33] = {1, 2, 3, 6, 10, 16, 27, 45, 73, 120,
    194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901,
    3975, 4024, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};

// 4096 / (1 + e^-(d/256)) for d in [-2047, 2047]
static int cm_squash(int d) {
  if (d > 2047) d = 2047;
  if (d < -2047) d = -2047;
  int w = d & 127;
  d = (d >> 7) + 16;
  return (cm_squash_table[d] * (128 - w) + cm_squash_table[d + 1] * w + 64)
      >> 7;
}

static u32 cm_hash(u64 a, u32 b) {
  u64 h = (a + b) * 0x9E3779B97F4A7C15ull;
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ull;
  return (u32)(h >> 32);
}

// Called after every completed byte (and once at the start).
static void cm_byte(CM* m) {
  for (int i = 0; i < CM_NCTX; ++i) {
    m->hash[i] = cm_hash(m->h8 & cm_masks[i], (i + 1) * 0x10001);
  }
  if (m->pos > CM_MMIN) {
    u32 h = cm_hash(m->h8 & 0xffffffffull, 77) >> 12;
    if (m->match_len > 0 && m->buf[m->match_ptr] == (u8)m->h8) {
      ++m->match_len;
      ++m->match_ptr;
    } else {
      m->match_len = 0;
      m->match_ptr = m->match[h];
      if (m->match_ptr > 0) {
        while (m->match_len < 32 && m->match_ptr > m->match_len &&
            m->buf[m->match_ptr - m->match_len - 1] ==
            m->buf[m->pos - m->match_len - 1]) {
          ++m->match_len;
        }
        if (m->match_len < CM_MMIN) m->match_len = 0;
      }
    }
    m->match[h] = m->pos;
  }
}

static void cm_init(CM* m, const u8* buf) {
  int pi = 0;
  for (int x = -2047; x <= 2047; ++x) {
    int v = cm_squash(x);
    for (int i = pi; i <= v; ++i) m->stretch[i] = x;
    pi = v + 1;
  }
  for (int i = pi; i < 4096; ++i) m->stretch[i] = 2047;
  for (u32 i = 0; i < 1024 * 33; ++i) {
    m->apm1[i] = cm_squash(((int)(i % 33) - 16) * 128) * 16;
  }
  for (u32 i = 0; i < 65536 * 33; ++i) m->apm2[i] = m->apm1[i % 33];
  m->c0 = 1;
  m->buf = buf;
  cm_byte(m);
}

// Returns the probability that the next bit is 1, in 1..4094 of 4096.
static int cm_predict(CM* m) {
  for (int i = 0; i < CM_NCTX; ++i) {
    u32 h = m->hash[i] + m->c0 * 0x6F4F2A6Bu;
    h ^= h >> 11;
    u32 k = ((h * 0x9E3779B1u) >> (32 - CM_BITS)) + ((u32)i << CM_BITS);
    m->idx[i] = k;
    m->st[2 * i] = m->stretch[(m->slot[k] ^ 0x80000000u) >> 20];
    u32 e = m->hmap[((u32)i << (CM_HBITS + 1)) + m->hist[k] + 1];
    m->st[2 * i + 1] = m->stretch[(e ^ 0x80000000u) >> 20];
  }
  int mst = 0, mbit = -1;
  if (m->match_len > 0) {
    u32 expected = m->buf[m->match_ptr] | 256;
    if ((expected >> (8 - m->bpos)) == m->c0) {
      mbit = (expected >> (7 - m->bpos)) & 1;
      u32 l = m->match_len > 31 ? 31 : m->match_len;
      mst = (l + 1) * 48;
      if (mst > 2047) mst = 2047;
      if (!mbit) mst = -mst;
    } else {
      m->match_len = 0;
    }
  }
  m->st[2 * CM_NCTX] = mst;
  m->st[2 * CM_NCTX + 1] = 256;
  u32 c1 = m->h8 & 0xff, c2 = (m->h8 >> 8) & 0xff, c3 = (m->h8 >> 16) & 0xff;
  u32 ml = m->match_len > 15 ? 15 : m->match_len;
  m->sel[0] = m->c0;
  m->sel[1] = c1;
  m->sel[2] = ml * 8 + m->bpos + (mbit >= 0 ? 128 : 0);
  m->sel[3] = c2;
  m->sel[4] = c3;
  m->sel[5] = (m->pos & 3) * 8 + m->bpos + ((c1 >> 6) << 5);
  m->sel[6] = (c1 >> 4) * 16 + (c2 >> 4);
  int sum = 0, st_sum = 0;
  for (int i = 0; i < CM_NIN; ++i) st_sum += m->st[i];
  for (int j = 0; j < CM_NMIX; ++j) {
    const int* w = &m->weight[(j * 256 + m->sel[j]) * CM_NIN];
    long long dot = (long long)st_sum * CM_W0;
    for (int i = 0; i < CM_NIN; ++i) dot += (long long)m->st[i] * w[i];
    int d = (int)(dot >> 16);
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    m->mix_pr[j] = cm_squash(d);
    sum += d;
  }
  int d = sum / CM_NMIX;
  int p = cm_squash(d);
  int s = d + 2048;
  int lo = s >> 7, w = s & 127;
  m->apm_i1 = (m->c0 | (ml > 0 ? 256 : 0) | (mbit > 0 ? 512 : 0)) * 33 + lo;
  m->apm_i2 = ((m->c0 | c1 << 8) & 0xffff) * 33 + lo;
  int a1 = (m->apm1[m->apm_i1] * (128 - w) + m->apm1[m->apm_i1 + 1] * w) >> 11;
  int a2 = (m->apm2[m->apm_i2] * (128 - w) + m->apm2[m->apm_i2 + 1] * w) >> 11;
  if (w >= 64) ++m->apm_i1, ++m->apm_i2;
  p = (p * 2 + a1 + a2 + 2) >> 2;
  if (p < 1) p = 1;
  if (p > 4094) p = 4094;
  return p;
}

static void cm_adapt(u32* entry, int bit, int limit) {
  u32 e = *entry ^ 0x80000000u;
  int n = e & 1023;
  int p = e >> 10;
  p += ((bit << 22) - p) / (n + 2);
  if (n < limit) ++n;
  *entry = ((u32)p << 10 | n) ^ 0x80000000u;
}

// The caller has to have appended the byte to buf when its last bit is
// passed in.
static void cm_update(CM* m, int bit) {
  for (int i = 0; i < CM_NCTX; ++i) {
    u32 k = m->idx[i];
    cm_adapt(&m->slot[k], bit, CM_LIMIT);
    u32 h = m->hist[k] + 1;
    cm_adapt(&m->hmap[((u32)i << (CM_HBITS + 1)) + h], bit, CM_HLIMIT);
    h = h << 1 | bit;
    if (h >= (2 << CM_HBITS)) {
      h = (h & ((1 << CM_HBITS) - 1)) | (1 << CM_HBITS);
    }
    m->hist[k] = h - 1;
  }
  for (int j = 0; j < CM_NMIX; ++j) {
    int* w = &m->weight[(j * 256 + m->sel[j]) * CM_NIN];
    int err = ((bit << 12) - m->mix_pr[j]) * CM_LR;
    for (int i = 0; i < CM_NIN; ++i) w[i] += (m->st[i] * err + 0x200) >> 10;
  }
  int g = (bit << 16) + (bit << CM_APM_RATE) - bit - bit;
  m->apm1[m->apm_i1] += (g - m->apm1[m->apm_i1]) >> CM_APM_RATE;
  m->apm2[m->apm_i2] += (g - m->apm2[m->apm_i2]) >> CM_APM_RATE;
  m->c0 = m->c0 * 2 + bit;
  ++m->bpos;
  if (m->c0 >= 256) {
    ++m->pos;
    m->h8 = m->h8 << 8 | (m->c0 & 255);
    m->c0 = 1;
    m->bpos = 0;
    cm_byte(m);
  }
}

// Replaces the relative 32-bit displacement of call/jmp (e8/e9), jcc (0f 8x)
// and of rip-relative operands after the most common opcodes by an absolute
// position, or back. Only displacements whose top byte is 0x00 or 0xff are
// converted, modulo 2^25 with sign extension, so the top byte stays 0x00 or
// 0xff and the inverse takes the same decision; the four bytes after a
// matching opcode are skipped either way, so no field overlaps another.
// Opcodes that are no such instruction at all are converted as well: that
// costs a little compression and nothing else.
static void cm_x86(u8* d, u32 n, int forward) {
  for (u32 i = 1; i + 6 <= n; ++i) {
    u32 f;
    if ((d[i] & 0xfe) == 0xe8) {
      f = i + 1;
    } else if (d[i] == 0x0f && (d[i + 1] & 0xf0) == 0x80) {
      f = i + 2;
    } else if ((d[i] & 0xc7) == 0x05) {
      u8 o = d[i - 1];
      if (o != 0x8d && o != 0x8b && o != 0x89 && o != 0x10 && o != 0x11 &&
          o != 0x28 && o != 0x29 && o != 0x6f && o != 0x7f && o != 0x03 &&
          o != 0x3b && o != 0x58 && o != 0x59) {
        continue;
      }
      f = i + 1;
    } else {
      continue;
    }
    if (f + 4 > n) break;
    if (d[f + 3] == 0x00 || d[f + 3] == 0xff) {
      u32 a = d[f] | d[f + 1] << 8 | d[f + 2] << 16 | (u32)d[f + 3] << 24;
      a = forward ? a + f : a - f;
      a &= 0x01ffffff;
      if (a & 0x01000000) a |= 0xff000000;
      d[f] = a;
      d[f + 1] = a >> 8;
      d[f + 2] = a >> 16;
      d[f + 3] = a >> 24;
    }
    i = f + 3;
  }
}

#endif
