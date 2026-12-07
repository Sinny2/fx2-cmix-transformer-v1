// cmpack: packs the decompressor binary, which is the first part of the
// archive. It replaces UPX: the same idea (a small stub that unpacks the
// real program and runs it), with the context-mixing model of model.h
// instead of LZMA.
//
//   cmpack <stub.bin> <program> <output>
//
// <stub.bin> is the unpacking stub (stub.cpp, built by `make cmpack`), a
// flat image linked to run at kBase + 120. The output is
//
//   ELF header (64 bytes) | one program header (56) | stub | size of the
//   program (4) | coded program
//
// loaded as a single read+execute segment. The stub decodes the program
// into memory, writes it to a memfd and executes that (see stub.cpp).
//
// Before the output is written, the coded program is decoded again with the
// same model code and compared with the input.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "model.h"

namespace {

const u64 kBase = 0x100000;  // has to match stub.ld

std::vector<u8> ReadFile(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) {
    perror(path);
    exit(1);
  }
  std::vector<u8> data;
  u8 buffer[65536];
  size_t n;
  while ((n = fread(buffer, 1, sizeof(buffer), f)) > 0) {
    data.insert(data.end(), buffer, buffer + n);
  }
  fclose(f);
  return data;
}

// Binary arithmetic coder with 12-bit probabilities, as in lpaq.
struct Encoder {
  u32 x1 = 0, x2 = 0xffffffff;
  std::vector<u8>* out;
  void Encode(int bit, int p) {
    u32 xmid = x1 + ((x2 - x1) >> 12) * p;
    if (bit) x2 = xmid; else x1 = xmid + 1;
    while (((x1 ^ x2) & 0xff000000) == 0) {
      out->push_back(x2 >> 24);
      x1 <<= 8;
      x2 = x2 << 8 | 255;
    }
  }
  void Flush() {
    for (int i = 0; i < 4; ++i) {
      out->push_back(x1 >> 24);
      x1 <<= 8;
    }
  }
};

CM* NewModel(const u8* buf) {
  CM* m = (CM*)calloc(1, sizeof(CM));
  if (!m) {
    fprintf(stderr, "cmpack: out of memory\n");
    exit(1);
  }
  cm_init(m, buf);
  return m;
}

std::vector<u8> Pack(std::vector<u8> data) {
  cm_x86(data.data(), data.size(), 1);
  std::vector<u8> out;
  CM* m = NewModel(data.data());
  Encoder e;
  e.out = &out;
  for (size_t i = 0; i < data.size(); ++i) {
    for (int j = 7; j >= 0; --j) {
      int bit = (data[i] >> j) & 1;
      e.Encode(bit, cm_predict(m));
      cm_update(m, bit);
    }
  }
  e.Flush();
  free(m);
  return out;
}

// The same loop as in stub.cpp.
std::vector<u8> Unpack(const std::vector<u8>& in, u32 n) {
  std::vector<u8> out(n + 8);
  CM* m = NewModel(out.data());
  const u8* p = in.data();
  u32 x1 = 0, x2 = 0xffffffff, x = 0;
  for (int i = 0; i < 4; ++i) x = x << 8 | *p++;
  for (u32 i = 0; i < n; ++i) {
    u32 c = 1;
    while (c < 256) {
      u32 xmid = x1 + ((x2 - x1) >> 12) * cm_predict(m);
      int bit = x <= xmid;
      if (bit) x2 = xmid; else x1 = xmid + 1;
      while (((x1 ^ x2) & 0xff000000) == 0) {
        x1 <<= 8;
        x2 = x2 << 8 | 255;
        x = x << 8 | *p++;
      }
      c = c * 2 + bit;
      if (c >= 256) out[i] = c;
      cm_update(m, bit);
    }
  }
  free(m);
  cm_x86(out.data(), n, 0);
  out.resize(n);
  return out;
}

void Put16(std::vector<u8>* v, u32 x) {
  v->push_back(x);
  v->push_back(x >> 8);
}
void Put32(std::vector<u8>* v, u32 x) {
  Put16(v, x);
  Put16(v, x >> 16);
}
void Put64(std::vector<u8>* v, u64 x) {
  Put32(v, (u32)x);
  Put32(v, (u32)(x >> 32));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: cmpack <stub.bin> <program> <output>\n");
    return 1;
  }
  std::vector<u8> stub = ReadFile(argv[1]);
  std::vector<u8> program = ReadFile(argv[2]);
  if (stub.empty() || program.size() < 64) {
    fprintf(stderr, "cmpack: empty input\n");
    return 1;
  }
  std::vector<u8> coded = Pack(program);
  // The decoder reads up to 3 bytes past the end of the coded stream.
  std::vector<u8> padded = coded;
  padded.insert(padded.end(), 4, 0);
  if (Unpack(padded, program.size()) != program) {
    fprintf(stderr, "cmpack: the packed program does not unpack to itself\n");
    return 1;
  }

  u64 total = 64 + 56 + stub.size() + 4 + coded.size();
  std::vector<u8> out;
  // ELF header
  const u8 ident[16] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0};
  out.insert(out.end(), ident, ident + 16);
  Put16(&out, 2);              // e_type: ET_EXEC
  Put16(&out, 62);             // e_machine: x86-64
  Put32(&out, 1);              // e_version
  Put64(&out, kBase + 120);    // e_entry: the first byte of the stub
  Put64(&out, 64);             // e_phoff
  Put64(&out, 0);              // e_shoff
  Put32(&out, 0);              // e_flags
  Put16(&out, 64);             // e_ehsize
  Put16(&out, 56);             // e_phentsize
  Put16(&out, 1);              // e_phnum
  Put16(&out, 64);             // e_shentsize
  Put16(&out, 0);              // e_shnum
  Put16(&out, 0);              // e_shstrndx
  // program header: the whole file, read + execute
  Put32(&out, 1);              // p_type: PT_LOAD
  Put32(&out, 5);              // p_flags: R + X
  Put64(&out, 0);              // p_offset
  Put64(&out, kBase);          // p_vaddr
  Put64(&out, kBase);          // p_paddr
  Put64(&out, total);          // p_filesz
  Put64(&out, total);          // p_memsz
  Put64(&out, 0x1000);         // p_align
  out.insert(out.end(), stub.begin(), stub.end());
  Put32(&out, program.size());
  out.insert(out.end(), coded.begin(), coded.end());

  FILE* f = fopen(argv[3], "wb");
  if (!f || fwrite(out.data(), 1, out.size(), f) != out.size() ||
      fclose(f) != 0) {
    perror(argv[3]);
    return 1;
  }
  printf("cmpack: %zu -> %zu bytes (stub %zu, coded program %zu)\n",
      program.size(), out.size(), stub.size(), coded.size());
  return 0;
}
