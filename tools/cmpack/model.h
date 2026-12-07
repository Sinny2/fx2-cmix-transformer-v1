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
//   * an x86-64 instruction tracker (cm_insn): it follows prefixes, opcode
//     map, ModRM, SIB, displacement and immediate well enough to know, for
//     most bytes, which field of which instruction comes next. Byte-oriented
//     contexts cannot know that, because instructions have no fixed length;
//   * 15 contexts, each a bit mask over the last 8 bytes (chosen by a greedy
//     search on the binary), most of them together with the tracker's state
//     (the field that comes next, some also the opcode of this or of the
//     previous instruction), and two of the tracker alone: the field with
//     the opcodes of this instruction and of the two before, and the field
//     with the last three bytes of this instruction. A context selects a
//     slot in a hashed table per bit; a slot holds an adaptive probability
//     and the last 7 bits seen in it, and that bit history selects a second
//     adaptive probability. Both go to the mixers (34 inputs);
//   * a match model: the bit that followed the last occurrence of the
//     preceding 4+ bytes, weighted by the length of the match;
//   * 7 mixers (weight sets selected by 7 different small contexts, two of
//     them the tracker's state, a third with one bit of it), their outputs
//     averaged in the logistic domain;
//   * two interpolating adaptive probability maps on the result, averaged
//     with it;
//   * before all of that, the 32-bit displacements of calls, jumps and the
//     most common rip-relative operands are made absolute (cm_x86), which
//     makes repeated targets look alike.
//
// UPX's LZMA packs the binary to ~123KB, this to ~84.5KB plus a stub of
// 3.9KB. Without the instruction tracker it was ~94.5KB plus 2.8KB.
#ifndef CMPACK_MODEL_H
#define CMPACK_MODEL_H

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define CM_NMASK 15     // contexts that are masks over the last 8 bytes
#define CM_NCTX (CM_NMASK + 2)
#define CM_BITS 22      // slots per context table: 2^22
#define CM_HBITS 7      // bits of history kept per slot
#define CM_NMIX 7
#define CM_NIN (2 * CM_NCTX + 2)
#define CM_LIMIT 110    // adaptation rate limit of the slot probabilities
#define CM_HLIMIT 255   // ... of the history-selected probabilities
#define CM_MMIN 4       // shortest match the match model follows
#define CM_W0 (1 << 12) // initial mixer weight (1.0 is 1 << 16)
#define CM_LR 1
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
  // The instruction tracker: the state within the current instruction
  // (indexed by the enum below).
  u8 x[8];
  // 1 + opcode + 256 * map + 1024 * X_VEX of the current instruction (0: not
  // known yet) and of the two before it
  u32 x_op, x_prev1, x_prev2;
  u32 x_bytes;   // the last four bytes of the current instruction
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

static const u64 cm_masks[CM_NMASK] = {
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

// What the mask contexts are hashed together with, two bits per context:
// 0 nothing, 1 the tracker's field state, 2 field state and opcode, 3 field
// state and the opcode of the instruction before. Found by a greedy search,
// like the masks.
#define CM_MODES 0x177f4905u

// The instruction tracker's state within an instruction (all zero at its
// start). X_KIND says what the next byte is: 0 a prefix or the opcode, 1 the
// opcode after 0f, 2 after 0f 38, 3 after 0f 3a, 4 the rest of a VEX prefix,
// 5 the opcode after it, 6 ModRM, 7 SIB, 8 displacement, 9 immediate. X_LEFT
// counts the bytes left of a VEX prefix, a displacement or an immediate.
enum {
  X_KIND, X_LEFT,
  X_IMM,    // bytes of immediate that follow the operands
  X_MAP,    // opcode map: 0 one byte, 1 0f, 2 0f 38, 3 0f 3a
  X_MOD,    // the top two bits of ModRM
  X_66, X_REXW,
  X_VEX,    // 1 after c5, 2 after c4
  X_COUNT
};

// The one-byte opcode map, a nibble per opcode (low nibble: even opcode):
// 8 if a ModRM byte follows, plus the class of the immediate: 0 none, 1 one
// byte, 2 four bytes (two after a 66 prefix), 3 four, or eight after REX.W;
// 15 for a prefix. 64-bit mode. Right for what a compiler emits; far calls,
// enter, ret n and the moffs moves are not, which only costs compression.
static const u8 cm_opcodes[128] = {
    0x88, 0x88, 0x21, 0x00, 0x88, 0x88, 0x21, 0x00, 0x88, 0x88, 0x21, 0x00,
    0x88, 0x88, 0x21, 0x00, 0x88, 0x88, 0x21, 0x0f, 0x88, 0x88, 0x21, 0x0f,
    0x88, 0x88, 0x21, 0x0f, 0x88, 0x88, 0x21, 0x0f, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x80, 0xff, 0xff, 0xa2, 0x91, 0x00, 0x00, 0x11, 0x11, 0x11, 0x11,
    0x11, 0x11, 0x11, 0x11, 0xa9, 0x99, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x21, 0x00, 0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x33, 0x33, 0x33, 0x33,
    0x99, 0x00, 0x00, 0xa9, 0x00, 0x00, 0x10, 0x00, 0x88, 0x88, 0x00, 0x00,
    0x88, 0x88, 0x88, 0x88, 0x11, 0x11, 0x11, 0x11, 0x22, 0x10, 0x00, 0x00,
    0x0f, 0xff, 0x00, 0x88, 0x00, 0x00, 0x00, 0x88};

static void cm_insn_end(CM* m) {
  m->x_prev2 = m->x_prev1;
  m->x_prev1 = m->x_op;
  m->x_op = 0;
  m->x_bytes = 0;
  for (int i = 0; i < X_COUNT; ++i) m->x[i] = 0;
}

// Advances the tracker over the byte c.
__attribute__((noinline)) static void cm_insn(CM* m, u32 c) {
  u8* x = m->x;
  u32 kind = x[X_KIND], imm32 = x[X_66] ? 2 : 4;
  m->x_bytes = m->x_bytes << 8 | c;
  if (kind >= 8) {  // displacement or immediate
    if (--x[X_LEFT]) return;
    if (kind == 9) {
      cm_insn_end(m);
      return;
    }
  } else if (kind == 7) {  // SIB: no base register means a displacement
    if (x[X_MOD] == 0 && (c & 7) == 5) x[X_LEFT] = 4;
  } else if (kind == 6) {  // ModRM
    u32 mod = c >> 6, rm = c & 7;
    x[X_MOD] = mod;
    // f6 and f7: test has an immediate, the rest of the group has none
    if (m->x_op - 0xf7 < 2 && (c & 0x30) == 0) {
      x[X_IMM] = m->x_op == 0xf7 ? 1 : imm32;
    }
    x[X_LEFT] = mod == 1 ? 1 : mod == 2 || (mod == 0 && rm == 5) ? 4 : 0;
    if (mod != 3 && rm == 4) {
      x[X_KIND] = 7;
      return;
    }
  } else if (kind == 4) {  // the rest of a VEX prefix
    if (x[X_LEFT] == 2) x[X_MAP] = c & 3 ? c & 3 : 1;
    if (--x[X_LEFT] == 0) x[X_KIND] = 5;
    return;
  } else {  // a prefix or an opcode
    u32 t = cm_opcodes[c >> 1] >> (c & 1) * 4 & 15;
    if (kind == 0) {
      if (t == 15) {
        if (c == 0x66) x[X_66] = 1;
        if ((c & 0xf0) == 0x40) x[X_REXW] = c & 8;
        return;
      }
      if (c == 0x0f) {
        x[X_KIND] = 1;
        return;
      }
      if ((c & 0xfe) == 0xc4) {
        x[X_KIND] = 4;
        x[X_VEX] = x[X_LEFT] = 0xc6 - c;
        x[X_MAP] = c & 1;
        return;
      }
    } else if (kind == 1 && (c == 0x38 || c == 0x3a)) {
      x[X_KIND] = (c >> 1) - 0x1a;
      return;
    } else if (kind < 4) {
      x[X_MAP] = kind;
    }
    u32 map = x[X_MAP];
    if (map == 1) {
      // jcc rel32, vzeroupper; otherwise ModRM, and an immediate byte after
      // a few
      t = (c & 0xf0) == 0x80 ? 2 : c == 0x77 ? 0 : 8 | (c - 0x70 < 4 ||
          c == 0xc2 || c - 0xc4 < 3 || c == 0xa4 || c == 0xac || c == 0xba);
    } else if (map > 1) {
      t = 8 | (map == 3);
    }
    u32 imm = t & 7;
    x[X_IMM] = imm < 2 ? imm : imm == 3 && x[X_REXW] ? 8 : imm32;
    m->x_op = (map << 8 | c) + 1 + (x[X_VEX] << 10);
    if (t & 8) {
      x[X_KIND] = 6;
      return;
    }
  }
  // The operands are through, up to a displacement and an immediate.
  if (x[X_LEFT]) {
    x[X_KIND] = 8;
  } else if (x[X_IMM]) {
    x[X_KIND] = 9;
    x[X_LEFT] = x[X_IMM];
  } else {
    cm_insn_end(m);
  }
}

// Called after every completed byte (and once at the start).
static void cm_byte(CM* m) {
  if (m->pos > 0) cm_insn(m, (u8)m->h8);
  u32 field = m->x[X_KIND] << 4 | (m->x[X_LEFT] & 15);
  u32 state[4] = {0, field + 1, (field | m->x_op << 8) + 1,
      (field | m->x_prev1 << 8) + 0x40000001};
  for (int i = 0; i < CM_NMASK; ++i) {
    m->hash[i] = cm_hash(m->h8 & cm_masks[i], (i + 1) * 0x10001 +
        state[CM_MODES >> (2 * i) & 3] * 0x3D4D51CBu);
  }
  m->hash[CM_NMASK] = cm_hash(field | (u64)m->x_op << 8 |
      (u64)m->x_prev1 << 24 | (m->x[X_KIND] ? 0 : (u64)m->x_prev2 << 40),
      (CM_NMASK + 1) * 0x10001);
  m->hash[CM_NMASK + 1] = cm_hash(field | (u64)(m->x_bytes & 0xffffff) << 8,
      (CM_NMASK + 2) * 0x10001);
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
  u32 c1 = m->h8 & 0xff, c2 = (m->h8 >> 8) & 0xff;
  u32 ml = m->match_len > 15 ? 15 : m->match_len;
  m->sel[0] = m->c0;
  m->sel[1] = c1;
  m->sel[2] = (ml > 7 ? 7 : ml) * 8 + m->bpos + (mbit >= 0 ? 64 : 0) +
      (m->x[X_KIND] >= 6 ? 128 : 0);
  m->sel[3] = c2;
  m->sel[4] = m->x[X_KIND] * 8 + m->bpos + (m->x_op & 1) * 128;
  m->sel[5] = m->x[X_KIND] << 4 | (m->x[X_LEFT] & 15);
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
