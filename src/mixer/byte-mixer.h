#ifndef BYTE_MIXER_H
#define BYTE_MIXER_H

#include <vector>

#include "../models/byte-model.h"

// Turns a byte-level probability distribution into bit predictions for the
// bits of the current byte. The distribution is set from outside after every
// byte: the transformer's output, or the ppmd's when there is no transformer.
class ByteMixer : public ByteModel {
 public:
  ByteMixer(const unsigned int& bit_context, const std::vector<bool>& vocab);
  // One float per vocabulary byte, in vocabulary order.
  void SetProbs(const float* vocab_probs);
};

#endif
