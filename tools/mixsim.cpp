// Development tool, not part of the submission.
//
// Replays the mixer network and the SSE stage of src/predictor.cpp on a dump
// of their inputs, so that changes to them can be scored in well under a
// minute instead of by a 10-20 minute compression run. Nothing upstream of
// the mixers (the context models, the ppmd, the transformer) depends on the
// mixers' output, so the replay is exact up to float rounding.
//
// 1. Build a compressor that writes the dump (every coded bit appends a
//    record to ./mix.dump, see FX2_DUMP_MIX in src/predictor.cpp):
//      make DEV=1 CFLAGS_DEFINES="-DSEED=923 -DUPDATE_LIMIT=3000 -DFX2_DUMP_MIX" cmix
// 2. Run it on a preprocessed stream (the .ready4cmix that `cmix -E` or
//    tools/prep_forward leaves behind):
//      ./cmix -c dictionary/english.dic .ready4cmix out --transformer weights
// 3. clang++-17 -O3 -march=native -ffast-math -std=c++17 -w -I. \
//        tools/mixsim.cpp src/mixer/sse.cpp -o mixsim
//    ./mixsim mix.dump [variant ...]
//
// With no variant it replays the code as it is and prints the coded size,
// which must match the compressor's output size, plus the size the
// transformer's bit probabilities alone would give. Costs are reported per
// tenth of the stream as well: the mixers start from all-zero weights, so on
// a 1-2MB proxy the first tenths are dominated by a warm-up that is
// irrelevant for enwik9.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <algorithm>

#include "../src/mixer/sse.h"

namespace {

const int kMixers = 23;
const int kInputs = 461;
const int kFxcmIndex = 431;   // last output of the fxcm model
const int kTfIndex = 460;     // the transformer's bit probability (stretched)
const size_t kRecord = kMixers * 4 + kInputs * 4 + 4 + 4 + 1;

// Predictor::AddMixers
const float kLearningRates[kMixers] = {
    0.005, 0.0005, 0.005, 0.0005, 0.005, 0.001, 0.002, 0.0007, 0.0005, 0.002,
    0.0005, 0.001, 0.001, 0.005, 0.001, 0.001, 0.005, 0.001, 0.001, 0.005,
    0.005, 0.005, 0.005};

struct Options {
  std::string name = "baseline";
  float lr0_scale = 1;      // first-layer learning rates
  float lr1 = 0.0003f;      // second-layer learning rate
  float lr1_scale = 1;
  float tf_init = 0;        // initial second-layer weight of the transformer
  int decay_mode = 0;       // 0: as is
  bool no_sse = false;      // code the second layer's output directly
  int final_mode = 0;       // see Run
  float final_lr = 0.002f;
  float final_w = 0.5f;
  int skip_mixers = 0;      // bitmask of first-layer mixers to drop
  int l1_ctx = 0;           // context of the second-layer mixer, see L1Context
  std::vector<float> l1_extra_lr;  // learning rate multipliers (l1x=1:0@3)
  std::vector<int> l1_extra;  // contexts of further second-layer mixers, all
                            // averaged with the first one (l1x=1:2:8)
  int l1_more = 0;          // further second-layer inputs: 1 adds the ppmd's
                            // bit probability (first-layer input 459)
  std::vector<int> l1_inputs;  // first-layer inputs passed to the second
                            // layer directly as well (l1in=459:18)
  std::vector<int> l0_extra;  // contexts (see L1Context) of further
                            // first-layer mixers (l0x=1:3)
  float l0_extra_lr = 0.002f;
  int ctx_limit = 10000;    // weight sets per first-layer mixer (Mixer::GetContextData)
  bool grad = false;        // print the first-layer inputs whose direct
                            // weight in the final mix has the largest
                            // accumulated gradient
  int l1b_join = 0;         // the second mixer only joins the average after
                            // this many bits (it is trained from the start)
  float l1b_gate_lr = 0;    // >0: instead of a fixed average, a two-weight
                            // mixer of the two outputs, starting at (1, 0)
  bool l1_inherit = false;  // a second-layer weight set seen for the first
                            // time starts as a copy of a set trained on
                            // every bit instead of from zero
  int l1b_ctx = -1;         // >=0: a second second-layer mixer with this
                            // context; the two are averaged (stretch domain)
  float sched = 1;          // divides the step thresholds of the learning
                            // rate decay schedule, to reach on a short
                            // dump the rates enwik9 runs at after 25M bits
  int coder_bits = 16;      // resolution of the coder's probabilities
  float sse_mix = 1;        // final p = sse_mix * SSE(p) + (1 - sse_mix) * p
  float tf_eps = 0;         // >0: exact logit of the transformer's bit
                            // probability clamped to [eps, 1-eps], instead of
                            // the table logit clamped at 1e-4
  float st_max = 0;         // >0: clamp of stretched values (default ~12.2)
  int apm = 0;              // bitmask of adaptive probability maps applied
                            // to the final probability and averaged with
                            // it: 1 ctx c0, 2 ctx c0+c1, 4 ctx transformer
                            // confidence+bpos, 8 ctx c1 (see Apm)
  float apm_rate = 0.02f;
  float apm_w = 1;          // weight of each map's output against 1 for
                            // the probability itself
  std::vector<int> drop;    // first-layer inputs replaced by 0, as pairs
                            // first:last (drop=432:458), to see what a
                            // model contributes
};

float SlowLogit(float p) { return log(p / (1 - p)); }
float Logistic(float p) { return 1 / (1 + exp(-p)); }

struct Mixer {
  int n_in = 0, n_extra = 0;
  float lr = 0, p = 0, sched = 1;
  size_t limit = 10000;
  unsigned long long base_uses = 0;
  unsigned long long steps = 0;
  std::unordered_map<unsigned int, std::vector<float>> map;
  std::vector<float> base;
  std::vector<float>* Get(unsigned int context) {
    auto it = map.find(context);
    if (it != map.end()) return &it->second;
    if (map.size() >= limit) {
      ++base_uses;
      return &base;
    }
    return &map.emplace(context, std::vector<float>(n_in + n_extra, 0.0f))
        .first->second;
  }
  float Mix(unsigned int context, const float* in, const float* extra) {
    const float* w = Get(context)->data();
    float s = 0;
    for (int i = 0; i < n_in; ++i) s += in[i] * w[i];
    float e = 0;
    for (int i = 0; i < n_extra; ++i) e += extra[i] * w[n_in + i];
    p = s + e;
    return p;
  }
  void Perceive(unsigned int context, const float* in, const float* extra,
      int bit) {
    float decay = 0.2f;
    if (steps < 25000000 / sched) {
      decay = 0.3f;
      if (steps < 5000000 / sched) {
        decay = 0.7f;
        if (steps < 1000000 / sched) decay = 1.0f;
      }
    }
    ++steps;
    float update = lr * (Logistic(p) - bit);
    if (fabs(update) < 0.000000000005f && n_extra > 0) return;
    update *= decay;
    float* w = Get(context)->data();
    for (int i = 0; i < n_in; ++i) w[i] -= update * in[i];
    for (int i = 0; i < n_extra; ++i) w[n_in + i] -= update * extra[i];
  }
};

double Cost(float p, int bit, int bits = 16) {
  double scale = (double)(1ull << bits);
  double q = floor(1 + (scale - 2) * (double)p) / scale;  // Encoder::Discretize
  return -log2(bit ? q : 1 - q);
}

// Candidate contexts for the second-layer mixer. conf is the transformer's
// stretched bit probability, c0 the bits of the current byte seen so far
// (with a leading 1), c1 the previous byte.
// Tokens since the start of the article, maintained by Run.
unsigned int g_article_tokens = 0;

unsigned int L1Context(int mode, float tf_st, unsigned int c0, unsigned int c1,
    int bpos) {
  int lg = 0;
  while (lg < 15 && (2u << lg) <= g_article_tokens + 1) ++lg;
  int q = (int)(fabsf(tf_st) * 1.25f);  // 0..15 for |st| <= 12.2
  if (q > 15) q = 15;
  int q2 = (int)((tf_st + 12.5f) * 1.2f);  // signed, 0..30
  if (q2 < 0) q2 = 0;
  if (q2 > 30) q2 = 30;
  switch (mode) {
    case 0: return 0;
    case 1: return q;
    case 2: return bpos;
    case 3: return q * 8 + bpos;
    case 4: return c0;
    case 5: return q2;
    case 6: return q2 * 8 + bpos;
    case 7: return c0 * 16 + q;
    case 8: return c1;
    case 9: return c1 * 8 + bpos;
    case 10: return lg;
    case 11: return lg * 16 + q;
    case 12: return lg * 8 + bpos;
  }
  return 0;
}

// An adaptive probability map as in lpaq: per context, 33 probabilities at
// stretch(p) = -8, -7.5, ..., 8, interpolated; the two neighbours of the
// input move towards the coded bit.
struct Apm {
  std::vector<float> t;
  size_t idx = 0;
  float w = 0, rate = 0.02f;
  void Init(size_t contexts, float r) {
    rate = r;
    t.resize(contexts * 33);
    for (size_t i = 0; i < t.size(); ++i) t[i] = Logistic(((int)(i % 33) - 16) * 0.5f);
  }
  float Predict(float p, size_t ctx) {
    float pc = p < 1e-6f ? 1e-6f : p > 1 - 1e-6f ? 1 - 1e-6f : p;
    float s = SlowLogit(pc);
    if (s > 7.999f) s = 7.999f;
    if (s < -7.999f) s = -7.999f;
    float pos = (s + 8) * 2;
    int lo = (int)pos;
    w = pos - lo;
    idx = ctx * 33 + lo;
    return t[idx] * (1 - w) + t[idx + 1] * w;
  }
  void Update(int bit) {
    t[idx] += (bit - t[idx]) * rate * (1 - w);
    t[idx + 1] += (bit - t[idx + 1]) * rate * w;
  }
};

struct Result {
  std::string name;
  double total = 0, tf_only = 0, mismatch = 0;
  int articles = 0;
  double tenth[10] = {0}, tf_tenth[10] = {0};
};

Result Run(const unsigned char* data, size_t n_bits, const Options& o) {
  Result r;
  r.name = o.name;
  float smin = SlowLogit(0.5f / 100001), smax =
      SlowLogit(100000.5f / 100001);
  if (o.st_max > 0) smin = -o.st_max, smax = o.st_max;
  auto clamp = [&](float v) { return v > smax ? smax : v < smin ? smin : v; };

  std::vector<Mixer> m0(kMixers);
  for (int i = 0; i < kMixers; ++i) {
    m0[i].n_in = kInputs;
    m0[i].n_extra = i;
    m0[i].lr = kLearningRates[i] * o.lr0_scale;
    m0[i].base.assign(kInputs + i, 0.0f);
    m0[i].sched = o.sched;
    m0[i].limit = o.ctx_limit;
  }
  Mixer m1;
  std::vector<Mixer> m0x(o.l0_extra.size());
  for (size_t j = 0; j < m0x.size(); ++j) {
    m0x[j].n_in = kInputs;
    m0x[j].n_extra = kMixers + j;
    m0x[j].lr = o.l0_extra_lr * o.lr0_scale;
    m0x[j].base.assign(kInputs + kMixers + j, 0.0f);
    m0x[j].sched = o.sched;
    m0x[j].limit = o.ctx_limit;
  }
  unsigned int k0x[16];
  m1.n_in = kMixers + 2 + o.l1_more + o.l1_inputs.size() + m0x.size();
  m1.lr = o.lr1 * o.lr1_scale;
  m1.sched = o.sched;
  m1.base.assign(m1.n_in, 0.0f);
  (*m1.Get(0))[kMixers + 1] = o.tf_init;
  Mixer m1b = m1, m1g = m1;
  float gate[2] = {1, 0};
  std::vector<Mixer> mx;
  std::vector<double> gsum(kInputs, 0.0), gsq(kInputs, 0.0), ghalf(kInputs, 0.0);
  unsigned char window[15] = {0};
  int articles = 0;
  g_article_tokens = 0;
  unsigned int kx[16];
  unsigned int c1 = 0;
  int bpos = 0;
  SSE sse;
  Apm apms[4];
  apms[0].Init(256, o.apm_rate);
  apms[1].Init(65536, o.apm_rate);
  apms[2].Init(31 * 8, o.apm_rate);
  apms[3].Init(256 * 8, o.apm_rate);

  // final_mode 1: a two-input mixer of the SSE output and the transformer,
  // one weight pair per bit-in-byte context.
  std::vector<float> fw(256 * 2);
  for (int i = 0; i < 256; ++i) fw[2 * i] = 1 - o.final_w, fw[2 * i + 1] = o.final_w;
  unsigned int c0 = 1;

  float extra[kMixers + 16], in1[kMixers + 64];
  unsigned int ctx[kMixers];
  std::vector<float> in(kInputs);
  for (size_t b = 0; b < n_bits; ++b) {
    const unsigned char* rec = data + b * kRecord;
    memcpy(ctx, rec, kMixers * 4);
    memcpy(in.data(), rec + kMixers * 4, kInputs * 4);
    float tf_raw, p_ref;
    memcpy(&tf_raw, rec + kMixers * 4 + kInputs * 4, 4);
    memcpy(&p_ref, rec + kMixers * 4 + kInputs * 4 + 4, 4);
    int bit = rec[kRecord - 1];
    for (size_t j = 0; j + 1 < o.drop.size(); j += 2) {
      for (int k = o.drop[j]; k <= o.drop[j + 1]; ++k) in[k] = 0;
    }
    if (o.tf_eps > 0) {
      float t = tf_raw < o.tf_eps ? o.tf_eps :
          tf_raw > 1 - o.tf_eps ? 1 - o.tf_eps : tf_raw;
      in[kTfIndex] = SlowLogit(t);
    }

    for (int i = 0; i < kMixers; ++i) {
      if (o.skip_mixers >> i & 1) {
        extra[i] = in1[i] = 0;
        continue;
      }
      float p = m0[i].Mix(ctx[i], in.data(), extra);
      extra[i] = in1[i] = clamp(p);
    }
    in1[kMixers] = clamp(in[kFxcmIndex]);
    in1[kMixers + 1] = clamp(in[kTfIndex]);
    if (o.l1_more >= 1) in1[kMixers + 2] = clamp(in[459]);
    for (size_t j = 0; j < o.l1_inputs.size(); ++j) {
      in1[kMixers + 2 + o.l1_more + j] = clamp(in[o.l1_inputs[j]]);
    }
    for (size_t j = 0; j < m0x.size(); ++j) {
      k0x[j] = L1Context(o.l0_extra[j], in[kTfIndex], c0, c1, bpos);
      float p = m0x[j].Mix(k0x[j], in.data(), extra);
      extra[kMixers + j] =
          in1[kMixers + 2 + o.l1_more + o.l1_inputs.size() + j] = clamp(p);
    }
    unsigned int k1 = L1Context(o.l1_ctx, in[kTfIndex], c0, c1, bpos);
    unsigned int k1b = L1Context(o.l1b_ctx, in[kTfIndex], c0, c1, bpos);
    if (o.l1_inherit) {
      m1g.Mix(0, in1, nullptr);
      if (!m1.map.count(k1)) *m1.Get(k1) = *m1g.Get(0);
      if (o.l1b_ctx >= 0 && !m1b.map.count(k1b)) *m1b.Get(k1b) = *m1g.Get(0);
    }
    float st1 = m1.Mix(k1, in1, nullptr);
    if (!o.l1_extra.empty()) {
      if (mx.empty()) {
        mx.assign(o.l1_extra.size(), m1g);
        for (size_t j = 0; j < mx.size(); ++j) mx[j].lr *= o.l1_extra_lr[j];
      }
      float sum = st1;
      for (size_t j = 0; j < mx.size(); ++j) {
        kx[j] = L1Context(o.l1_extra[j], in[kTfIndex], c0, c1, bpos);
        sum += mx[j].Mix(kx[j], in1, nullptr);
      }
      if ((int)b >= o.l1b_join) st1 = sum / (mx.size() + 1);
    }
    float stA = st1, stB = 0;
    if (o.l1b_ctx >= 0) {
      stB = m1b.Mix(k1b, in1, nullptr);
      if (o.l1b_gate_lr > 0) st1 = gate[0] * stA + gate[1] * stB;
      else if ((int)b >= o.l1b_join) st1 = 0.5f * (stA + stB);
    }
    float p = Logistic(st1);
    if (!o.no_sse) p = o.sse_mix * sse.Predict(p) + (1 - o.sse_mix) * p;
    float fst = 0, fa = 0, fb = 0;
    if (o.final_mode == 1) {
      float pc = p < 1e-5f ? 1e-5f : p > 1 - 1e-5f ? 1 - 1e-5f : p;
      fa = SlowLogit(pc);
      fb = in[kTfIndex];
      fst = fw[2 * c0] * fa + fw[2 * c0 + 1] * fb;
      p = Logistic(fst);
    }
    if (o.apm) {
      size_t actx[4] = {c0, c0 | (size_t)c1 << 8,
          (size_t)L1Context(6, in[kTfIndex], c0, c1, bpos), (size_t)c1 * 8 + bpos};
      float sum = p, wsum = 1;
      for (int j = 0; j < 4; ++j) {
        if (!(o.apm >> j & 1)) continue;
        sum += o.apm_w * apms[j].Predict(p, actx[j]);
        wsum += o.apm_w;
      }
      p = sum / wsum;
    }
    if (tf_raw == 0 || tf_raw == 1) p = tf_raw;

    if (o.grad) {
      float e = p - bit;
      for (int k = 0; k < kInputs; ++k) {
        gsum[k] += e * in[k];
        gsq[k] += in[k] * in[k];
        if (b * 2 >= n_bits) ghalf[k] += e * in[k];
      }
    }
    double c = Cost(p, bit, o.coder_bits);
    r.total += c;
    r.tenth[b * 10 / n_bits] += c;
    r.mismatch += fabs(p - p_ref);
    float tfp = tf_raw < 1e-5f ? 1e-5f : tf_raw > 1 - 1e-5f ? 1 - 1e-5f : tf_raw;
    if (tf_raw == 0 || tf_raw == 1) tfp = tf_raw;
    double ct = Cost(tfp, bit);
    r.tf_only += ct;
    r.tf_tenth[b * 10 / n_bits] += ct;

    for (int i = 0; i < kMixers; ++i) {
      if (o.skip_mixers >> i & 1) continue;
      m0[i].Perceive(ctx[i], in.data(), extra, bit);
    }
    for (size_t j = 0; j < m0x.size(); ++j) {
      m0x[j].Perceive(k0x[j], in.data(), extra, bit);
    }
    m1.Perceive(k1, in1, nullptr, bit);
    if (o.l1_inherit) m1g.Perceive(0, in1, nullptr, bit);
    if (o.l1b_ctx >= 0) m1b.Perceive(k1b, in1, nullptr, bit);
    for (size_t j = 0; j < mx.size(); ++j) mx[j].Perceive(kx[j], in1, nullptr, bit);
    if (o.l1b_gate_lr > 0) {
      float err = (Logistic(st1) - bit) * o.l1b_gate_lr;
      gate[0] -= err * stA;
      gate[1] -= err * stB;
    }
    if (!o.no_sse) sse.Perceive(bit);
    for (int j = 0; j < 4; ++j) if (o.apm >> j & 1) apms[j].Update(bit);
    if (o.final_mode == 1) {
      float err = (Logistic(fst) - bit) * o.final_lr;
      fw[2 * c0] -= err * fa;
      fw[2 * c0 + 1] -= err * fb;
    }
    c0 += c0 + bit;
    bpos = (bpos + 1) & 7;
    if (c0 >= 256) {
      c1 = c0 & 255, c0 = 1;
      // the encoded "  <page>\n    <title>" (Predictor's kArticleSeparator)
      static const unsigned char kSep[15] = {32,32,76,223,152,78,10,32,32,32,32,76,223,155,78};
      memmove(window, window + 1, 14);
      window[14] = c1;
      ++g_article_tokens;
      if (memcmp(window, kSep, 15) == 0) g_article_tokens = 0, ++articles;
    }
  }
  r.articles = articles;
  printf("first-layer weight sets (and uses of the shared fallback set, in %% of bits):\n ");
  for (int i = 0; i < kMixers; ++i) {
    printf(" %zu(%.0f%%)", m0[i].map.size(), 50.0 * m0[i].base_uses / n_bits);
  }
  printf("\n");
  if (o.grad) {
    std::vector<std::pair<double, int>> order;
    for (int k = 0; k < kInputs; ++k) {
      order.push_back({-fabs(gsum[k]) / sqrt(gsq[k] + 1e-9), k});
    }
    std::sort(order.begin(), order.end());
    printf("inputs by |sum err*x| / sqrt(sum x^2):\n");
    for (int i = 0; i < 30; ++i) {
      int k = order[i].second;
      printf("  input %3d  score %8.3f  sum %10.1f  (2nd half %10.1f)  rms %.3f\n",
          k, -order[i].first, gsum[k], ghalf[k], sqrt(gsq[k] / n_bits));
    }
  }
  return r;
}

void Print(const Result& r) {
  double half = 0;
  for (int i = 5; i < 10; ++i) half += r.tenth[i];
  printf("%-28s %10.0f bytes  2nd half %8.0f  (tf alone %10.0f)  sum|p-p_ref| %.2e\n   tenths:",
      r.name.c_str(), r.total / 8, half / 8, r.tf_only / 8, r.mismatch);
  for (int i = 0; i < 10; ++i) printf(" %7.0f", r.tenth[i] / 8);
  printf("  [%d articles]\n   tf    :", r.articles);
  for (int i = 0; i < 10; ++i) printf(" %7.0f", r.tf_tenth[i] / 8);
  printf("\n");
  fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s mix.dump [key=value[,key=value...] ...]\n",
        argv[0]);
    return 1;
  }
  int fd = open(argv[1], O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) != 0) {
    perror(argv[1]);
    return 1;
  }
  size_t n_bits = st.st_size / kRecord;
  const unsigned char* data = (const unsigned char*)mmap(NULL, st.st_size,
      PROT_READ, MAP_PRIVATE, fd, 0);
  if (data == MAP_FAILED) {
    perror("mmap");
    return 1;
  }
  printf("%zu bits (%zu bytes) in %s\n", n_bits, n_bits / 8, argv[1]);
  std::vector<Options> variants;
  if (argc == 2) variants.push_back(Options());
  for (int i = 2; i < argc; ++i) {
    Options o;
    o.name = argv[i];
    std::string s = argv[i];
    size_t pos = 0;
    while (pos < s.size()) {
      size_t end = s.find(',', pos);
      if (end == std::string::npos) end = s.size();
      std::string kv = s.substr(pos, end - pos);
      pos = end + 1;
      size_t eq = kv.find('=');
      if (eq == std::string::npos) continue;
      std::string k = kv.substr(0, eq);
      double v = atof(kv.c_str() + eq + 1);
      if (k == "l1in") {
        const char* q = kv.c_str() + eq + 1;
        while (*q) {
          o.l1_inputs.push_back(atoi(q));
          while (*q && *q != ':') ++q;
          if (*q) ++q;
        }
        continue;
      }
      if (k == "l0x") {
        const char* q = kv.c_str() + eq + 1;
        while (*q) {
          o.l0_extra.push_back(atoi(q));
          while (*q && *q != ':') ++q;
          if (*q) ++q;
        }
        continue;
      }
      if (k == "drop") {
        const char* q = kv.c_str() + eq + 1;
        while (*q) {
          o.drop.push_back(atoi(q));
          while (*q && *q != ':') ++q;
          if (*q) ++q;
        }
        continue;
      }
      if (k == "l0xlr") { o.l0_extra_lr = v; continue; }
      if (k == "l1x") {
        const char* q = kv.c_str() + eq + 1;
        while (*q) {
          o.l1_extra.push_back(atoi(q));
          float mult = 1;
          while (*q && *q != ':') {
            if (*q == '@') mult = atof(q + 1);
            ++q;
          }
          o.l1_extra_lr.push_back(mult);
          if (*q) ++q;
        }
        continue;
      }
      if (k == "lr0") o.lr0_scale = v;
      else if (k == "lr1") o.lr1_scale = v;
      else if (k == "tfinit") o.tf_init = v;
      else if (k == "nosse") o.no_sse = v != 0;
      else if (k == "final") o.final_mode = v;
      else if (k == "flr") o.final_lr = v;
      else if (k == "fw") o.final_w = v;
      else if (k == "skip") o.skip_mixers = v;
      else if (k == "tfeps") o.tf_eps = v;
      else if (k == "cbits") o.coder_bits = v;
      else if (k == "sched") o.sched = v;
      else if (k == "ssemix") o.sse_mix = v;
      else if (k == "l1") o.l1_ctx = v;
      else if (k == "l1b") o.l1b_ctx = v;
      else if (k == "inherit") o.l1_inherit = v != 0;
      else if (k == "join") o.l1b_join = v;
      else if (k == "grad") o.grad = v != 0;
      else if (k == "limit") o.ctx_limit = v;
      else if (k == "l1more") o.l1_more = v;
      else if (k == "gatelr") o.l1b_gate_lr = v;
      else if (k == "stmax") o.st_max = v;
      else if (k == "apm") o.apm = v;
      else if (k == "apmrate") o.apm_rate = v;
      else if (k == "apmw") o.apm_w = v;
      else {
        fprintf(stderr, "unknown option %s\n", k.c_str());
        return 1;
      }
    }
    variants.push_back(o);
  }
  for (const Options& o : variants) Print(Run(data, n_bits, o));
  return 0;
}
