// Development tool, not part of the submission. Runs the model-free half of
// the enwik9 compression pipeline (everything `cmix -e` does before
// RunCompression) on the file given as argument and writes .ready4cmix. The
// article order is read from .new_article_order in the current directory
// (copy src/readalike_prepr/data/new_article_order there). See
// tools/prep_inverse.cpp for the other direction.
//
//   clang++-17 -O2 -std=c++17 -w tools/prep_forward.cpp -o prep_forward
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string.h>
#include <string>

#include "../src/readalike_prepr/article_reorder.h"
#include "../src/readalike_prepr/phda9_preprocess.h"
#include "../src/readalike_prepr/misc.h"

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  split4Comp(argv[1]);
  reorder();
  phda9_prepr();
  cat(".main_phda9prepr", ".intro", "un1");
  cat("un1", ".coda", ".ready4cmix");
  return 0;
}
