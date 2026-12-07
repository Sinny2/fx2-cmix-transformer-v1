// The compressor front end. Not part of the archive.
//
//   ./cmix -e <enwik9> <output>
//       compresses enwik9 (or a prefix of it) into the self-extracting
//       ./archive9; <output> receives the bare compressed stream.
//   ./cmix -E <enwik9> <stream>
//       the same up to the modelling stage: writes the preprocessed stream
//       the model would code to <stream> and leaves .dict and .tfweights
//       next to it. For the developer build of the model binary
//       (`make DEV=1 cmix`), whose `-m .dict <stream> <output>` then takes
//       the options that dump or replace model inputs.
//   cmixc -p <input> <output>
//       the generic preprocessing (no dictionary) of an arbitrary file, for
//       the build: the dictionary and the PGO training input are coded with
//       `<decompressor> -m <output of this> <coded>`.
//   cmixc -t <decompressor> <coded dictionary> <dictionary> <article order>
//           <weights> <output>
//       writes the trailer of the compressor image (see below).
//
// What used to be one program is two since the decompressor is the first
// 150KB of the archive and every byte of it counts:
//
//   * this file: splitting enwik9, reordering its articles, the phda9
//     transform, the dictionary transform, building the archive. All of it
//     is exact integer code; it runs here and only its inverse is in the
//     decompressor.
//   * the decompressor (src/runner.cpp, built without FX2_DEV_OPTIONS),
//     which is also the only program that runs the model. Its arithmetic is
//     compiled with -ffp-model=fast, PGO and LTO, so a second build of the
//     same model would not produce bit-identical probabilities. The
//     compressor therefore carries the decompressor binary, writes it to
//     ./.decomp_bin, and runs `./.decomp_bin -m .dict <stream> <output>` for
//     the modelling stage: the bits are coded by the very machine code that
//     decodes them, and that same file becomes the head of the archive.
//
// The compressor image (run/cmix, assembled by build_and_construct_comp.sh):
//
//   cmixc | decompressor | coded dictionary | dictionary | article order |
//   transformer weights | CompressorTrailer
//
// and the archive it writes:
//
//   decompressor | coded dictionary | transformer weights | coded enwik9 |
//   HeaderInfo
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string.h>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "preprocess/preprocessor.h"
#include "readalike_prepr/article_reorder.h"
#include "readalike_prepr/self_extract.h"
#include "readalike_prepr/phda9_preprocess.h"
#include "readalike_prepr/misc.h"

namespace {

// The sizes of the five parts between cmixc and this trailer, in order.
struct CompressorTrailer {
  int decompressor_size;
  int coded_dict_size;
  int dict_size;
  int article_order_size;
  int tf_weights_size;
};

[[noreturn]] void Die(const char* what, const char* path) {
  fprintf(stderr, "\ncmix error: %s %s\n", what, path);
  exit(EXIT_FAILURE);
}

long long FileSize(const char* path) {
  struct stat st;
  if (stat(path, &st) != 0) Die("cannot find", path);
  return st.st_size;
}

void WriteFile(const char* path, const unsigned char* data, size_t size) {
  FILE* f = fopen(path, "wb");
  if (f == NULL || fwrite(data, 1, size, f) != size || fclose(f) != 0) {
    Die("cannot write", path);
  }
}

// Appends the whole of `path` to `out`.
void Append(const char* path, FILE* out) {
  FILE* in = fopen(path, "rb");
  if (in == NULL) Die("cannot open", path);
  std::vector<unsigned char> buffer(1 << 20);
  size_t n;
  while ((n = fread(buffer.data(), 1, buffer.size(), in)) > 0) {
    if (fwrite(buffer.data(), 1, n, out) != n) Die("cannot append", path);
  }
  fclose(in);
}

// Runs the decompressor binary and aborts unless it exits cleanly.
void RunDecompressorBinary(const std::vector<std::string>& args) {
  fflush(NULL);
  pid_t pid = fork();
  if (pid < 0) Die("cannot start", args[0].c_str());
  if (pid == 0) {
    std::vector<char*> argv;
    for (const std::string& arg : args) argv.push_back((char*)arg.c_str());
    argv.push_back(NULL);
    execv(argv[0], argv.data());
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
      WEXITSTATUS(status) != 0) {
    Die("the modelling stage failed:", args[0].c_str());
  }
}

// The dictionary-less preprocessing of the build (see the top of the file).
int Preprocess(const char* input, const char* output) {
  FILE* in = fopen(input, "rb");
  if (in == NULL) Die("cannot open", input);
  FILE* out = fopen(output, "wb");
  if (out == NULL) Die("cannot write", output);
  fseek(in, 0L, SEEK_END);
  unsigned long long size = ftell(in);
  fseek(in, 0L, SEEK_SET);
  preprocessor::Encode(in, out, size, output, NULL);
  fclose(in);
  fclose(out);
  return 0;
}

int WriteTrailer(char** paths, const char* output) {
  int sizes[5];
  for (int i = 0; i < 5; ++i) sizes[i] = (int)FileSize(paths[i]);
  CompressorTrailer trailer = {sizes[0], sizes[1], sizes[2], sizes[3],
      sizes[4]};
  WriteFile(output, (const unsigned char*)&trailer, sizeof(trailer));
  return 0;
}

// Splits the compressor image (this running file, ./cmix) into the files the
// rest of the pipeline works on.
CompressorTrailer Unpack() {
  FILE* f = OpenSelf("cmix");
  fseek(f, 0, SEEK_END);
  size_t size = ftell(f);
  fseek(f, 0, SEEK_SET);
  unsigned char* image = ReadWholeFile(f, size, "cmix");
  fclose(f);

  CompressorTrailer t;
  memcpy(&t, image + size - sizeof(t), sizeof(t));
  size_t parts = (size_t)t.decompressor_size + t.coded_dict_size +
      t.dict_size + t.article_order_size + t.tf_weights_size + sizeof(t);
  if (t.decompressor_size <= 0 || t.coded_dict_size <= 0 ||
      t.dict_size <= 0 || t.article_order_size <= 0 ||
      t.tf_weights_size <= 0 || parts >= size) {
    Die("this is not a complete compressor image (build it with "
        "./build_and_construct_comp.sh):", "cmix");
  }
  const unsigned char* p = image + size - parts;
  WriteFile(".decomp_bin", p, t.decompressor_size);
  chmod(".decomp_bin", 0755);
  p += t.decompressor_size;
  WriteFile(".dict.comp", p, t.coded_dict_size);
  p += t.coded_dict_size;
  WriteFile(".dict", p, t.dict_size);
  p += t.dict_size;
  WriteFile(".new_article_order", p, t.article_order_size);
  p += t.article_order_size;
  WriteFile(".tfweights", p, t.tf_weights_size);
  free(image);
  // The decompressor will verify the dictionary it decodes; make sure here
  // that it is the one this compressor is about to use.
  VerifyDictionary(".dict");
  return t;
}

int CompressEnwik9(const char* input, const std::string& output,
    bool run_model) {
  if (FileSize(input) <= 0) Die("empty input:", input);
  CompressorTrailer t = Unpack();

  // split off the xml header and footer, reorder the articles, apply the
  // phda9 transform, put the pieces back together
  split4Comp(input);
  reorder();
  phda9_prepr();
  cat(".main_phda9prepr", ".intro", "un1");
  cat("un1", ".coda", ".ready4cmix");

  // the dictionary transform
  std::string stream = run_model ? output + ".cmix.temp" : output;
  FILE* in = fopen(".ready4cmix", "rb");
  if (in == NULL) Die("cannot open", ".ready4cmix");
  FILE* out = fopen(stream.c_str(), "wb");
  if (out == NULL) Die("cannot write", stream.c_str());
  FILE* dictionary = fopen(".dict", "rb");
  if (dictionary == NULL) Die("cannot open", ".dict");
  fseek(in, 0L, SEEK_END);
  unsigned long long size = ftell(in);
  fseek(in, 0L, SEEK_SET);
  fprintf(stderr, "\rpreprocessing...");
  fflush(stderr);
  preprocessor::Encode(in, out, size, stream, dictionary);
  fclose(in);
  fclose(out);
  fclose(dictionary);
  if (!run_model) return 0;

  // the model, in the decompressor's own code
  RunDecompressorBinary({"./.decomp_bin", "-m", ".dict", stream, output});
  remove(stream.c_str());

  // archive9 = decompressor + coded dictionary + weights + coded data + header
  HeaderInfo header;
  header.dict_size = t.coded_dict_size;
  header.tf_weights_size = t.tf_weights_size;
  header.decomp_input_size = (int)FileSize(output.c_str());
  FILE* archive = fopen("archive9", "wb");
  if (archive == NULL) Die("cannot write", "archive9");
  Append(".decomp_bin", archive);
  Append(".dict.comp", archive);
  Append(".tfweights", archive);
  Append(output.c_str(), archive);
  if (fwrite(&header, 1, sizeof(header), archive) != sizeof(header) ||
      fclose(archive) != 0) {
    Die("cannot write", "archive9");
  }
  chmod("archive9", 0777);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && strcmp(argv[1], "-e") == 0) {
    return CompressEnwik9(argv[2], argv[3], true);
  }
  if (argc == 4 && strcmp(argv[1], "-E") == 0) {
    return CompressEnwik9(argv[2], argv[3], false);
  }
  if (argc == 4 && strcmp(argv[1], "-p") == 0) {
    return Preprocess(argv[2], argv[3]);
  }
  if (argc == 8 && strcmp(argv[1], "-t") == 0) {
    return WriteTrailer(argv + 2, argv[7]);
  }
  fprintf(stderr,
      "usage: cmix -e <enwik9> <output>      compress enwik9 into ./archive9\n"
      "       (run it as ./cmix from the directory it is in; decompress with\n"
      "       ./archive9, which writes enwik9_uncompressed)\n");
  return 1;
}
