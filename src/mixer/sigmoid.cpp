#include "sigmoid.h"

#include <math.h>
#include <string.h>

namespace {
// The tail table covers distances to 0 or 1 in [2^kTailMinExp, 2^-13) with
// 2^kTailMantissaBits buckets per power of two.
const int kTailMinExp = -18;
const int kTailMaxExp = -14;
const int kTailMantissaBits = 5;
const float kTailStart = 1.0e-4f;
const int kTailSize = (kTailMaxExp - kTailMinExp + 1) << kTailMantissaBits;
}

Sigmoid::Sigmoid(int logit_size) : logit_size_(logit_size),
    logit_table_(logit_size, 0) {
  for (int i = 0; i < logit_size_; ++i) {
    logit_table_[i] = SlowLogit((i + 0.5f) / logit_size_);
  }
  // Bucket i holds the distances scale * [1 + i/32, 1 + (i+1)/32) of its
  // power of two; scale starts at 2^kTailMinExp.
  const int buckets = 1 << kTailMantissaBits;
  float scale = 1.0f / (1 << -kTailMinExp);
  for (int i = 0; i < kTailSize; ++i) {
    if (i > 0 && i % buckets == 0) scale *= 2;
    tail_table_[i] = SlowLogit(scale * (1 + (i % buckets + 0.5f) / buckets));
  }
}

float Sigmoid::WideLogit(float p) const {
  const bool low = p < 0.5f;
  const float q = low ? p : 1 - p;
  if (q >= kTailStart) return Logit(p);
  unsigned int bits;
  memcpy(&bits, &q, sizeof(bits));
  int e = (int)(bits >> 23) - 127;
  int index = 0;
  if (e >= kTailMinExp) {
    index = ((e - kTailMinExp) << kTailMantissaBits) +
        ((bits >> (23 - kTailMantissaBits)) & ((1 << kTailMantissaBits) - 1));
  }
  const float logit = tail_table_[index];
  return low ? logit : -logit;
}

float Sigmoid::Logit(float p) const {
  int index = p * logit_size_;
  if (index >= logit_size_) index = logit_size_ - 1;
  else if (index < 0) index = 0;
  return logit_table_[index];
}

float Sigmoid::Logistic(float p) {
  return 1 / (1 + exp(-p));
}

float Sigmoid::FastLogistic(float p) {
  return (0.5f * (p / (1.0f + abs(p)) + 1.0f));
}

float Sigmoid::SlowLogit(float p) {
  return log(p / (1 - p));
}
