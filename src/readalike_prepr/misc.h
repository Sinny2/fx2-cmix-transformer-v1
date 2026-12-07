
#define COMP_INTRO_END_LINE 29
#define COMP_MAIN_END_LINE  13146932
#define COMP_CODA_END_LINE  13147025

#define DECOMP_MAIN_END_LINE  13146905
#define DECOMP_INTRO_END_LINE 13146934 
#define DECOMP_CODA_END_LINE  13147027

// Returns the index of the last (`last` set) or the first line of `f` that
// starts with `pat`, or -1 if there is none, and rewinds `f`.
int FindLine(FILE* f, const char* pat, bool last) {
  int found = -1, line = 0, col = 0, c;
  bool match = true;
  while ((c = getc(f)) != EOF) {
    if (match && pat[col]) {
      match = c == pat[col];
      ++col;
    }
    if (match && !pat[col] && (last || found < 0)) found = line;
    if (c == 10) ++line, col = 0, match = true;
  }
  rewind(f);
  return found;
}

// Copies `ifile` line by line: lines [0, a) go to f1, [a, b) to f2 and the
// rest to f3.
void SplitLines(FILE* ifile, int a, int b, FILE* f1, FILE* f2, FILE* f3) {
  int line_count = 0, c;
  while ((c = getc(ifile)) != EOF) {
    putc(c, line_count < a ? f1 : line_count < b ? f2 : f3);
    if (c == 10) line_count++;
  }
  fclose(ifile);
  fclose(f1);
  fclose(f2);
  fclose(f3);
}

// intro: the COMP_INTRO_END_LINE lines before the first article. main: every
// complete article, i.e. everything up to the last "  </page>" line (for
// enwik9 that is line COMP_MAIN_END_LINE, which used to be hard-coded here;
// locating it makes a truncated enwik9 round-trip as well). coda: the article
// the input is cut in.
void split4Comp(char const *enwik9_filename) {
  FILE* ifile = fopen(enwik9_filename, "rb");
  int main_end = FindLine(ifile, "  </page>\n", true) + 1;
  if (main_end < COMP_INTRO_END_LINE) main_end = COMP_INTRO_END_LINE;
  SplitLines(ifile, COMP_INTRO_END_LINE, main_end, fopen(".intro", "wb"),
      fopen(".main", "wb"), fopen(".coda", "wb"));
}

// The decoded stream is main, intro, coda. The intro is found by its first
// line (for enwik9 line DECOMP_MAIN_END_LINE + 1, which used to be hard-coded
// here) and has COMP_INTRO_END_LINE lines.
void split4Decomp() {
  FILE* ifile = fopen(".input_decomp", "rb");
  int intro = FindLine(ifile, "<mediawiki ", false);
  SplitLines(ifile, intro, intro + COMP_INTRO_END_LINE,
      fopen(".main_decomp", "wb"), fopen(".intro_decomp", "wb"),
      fopen(".coda_decomp", "wb"));
}
