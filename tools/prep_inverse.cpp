// Development tool, not part of the submission. Runs the model-free half of
// the enwik9 decompression pipeline (everything argument-less ./archive9 does
// after RunDecompression) on a file named .input_decomp in the current
// directory and writes enwik9_uncompressed.
//
// Together with `cmix -e <input> out --bytes-only --save-ppmd-bytes <f>`, which
// leaves the compressor's preprocessed stream in .ready4cmix, this checks that
// the article split / reorder / phda9 steps are lossless on the full enwik9
// without the ~50 hour model run:
//
//   clang++-17 -O2 -std=c++17 -w tools/prep_inverse.cpp -o prep_inverse
//   cp .ready4cmix .input_decomp && ./prep_inverse && cmp enwik9 enwik9_uncompressed
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string.h>
#include <string>

#include "../src/readalike_prepr/article_reorder.h"
#include "../src/readalike_prepr/phda9_preprocess.h"
#include "../src/readalike_prepr/misc.h"

int main() {
  split4Decomp();
  phda9_resto();
  sort();
  cat(".intro_decomp", ".main_decomp_restored_sorted", "un1_d");
  cat("un1_d", ".coda_decomp", "enwik9_uncompressed");
  return 0;
}
