#ifndef SIGMOID_H
#define SIGMOID_H

#include <vector>

class Sigmoid {
 public:
  Sigmoid(int logit_size);
  float Logit(float p) const;
  // Logit(p) for p in [1e-4, 1 - 1e-4]. Outside of it, where Logit's table
  // has a resolution of 10% of the distance to 0 or 1 or worse, the logit
  // from a second table that is indexed by the exponent and the top mantissa
  // bits of that distance (1.6% wide buckets, down to 2^-18).
  float WideLogit(float p) const;
  static float Logistic(float p);
  static float FastLogistic(float p);

 private:
  float SlowLogit(float p);
  int logit_size_;
  std::vector<float> logit_table_;
  float tail_table_[160];
};

#endif
