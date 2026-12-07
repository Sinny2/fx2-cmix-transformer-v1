#ifndef PREPROCESSOR_H
#define PREPROCESSOR_H

#include <stdio.h>
#include <string>

// FX2_NO_MODEL: the compressor front end (src/compressor.cpp) uses the
// transforms without linking the model.
#ifdef FX2_NO_MODEL
class Predictor;
#else
#include "../predictor.h"
#endif

namespace preprocessor {

typedef enum {DEFAULT, TEXT=7} Filetype;

void Encode(FILE* in, FILE* out, unsigned long long n, const std::string&
    temp_path, FILE* dictionary);

void NoPreprocess(FILE* in, FILE* out, unsigned long long n);

void Pretrain(Predictor* p, FILE* dictionary);

void Decode(FILE* in, FILE* out, FILE* dictionary);

}

#endif
