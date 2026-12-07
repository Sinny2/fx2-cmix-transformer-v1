set -euo pipefail

make data/enwik9
./build_and_construct_comp.sh

# The options that dump model inputs only exist in the developer build of the
# model binary; the submission binary (the head of the archive) has none.
make DEV=1 CFLAGS_DEFINES="-DSEED=923 -DUPDATE_LIMIT=3000" cmix
mv ./cmix run/cmix_dev

pushd run
# the compressor front end, stopping before the modelling stage
./cmix -E ../data/enwik9 enwik9.pre
./cmix_dev -m .dict enwik9.pre enwik9.comp --ppmd-only --save-ppmd-bytes ../data/ppmd-bytes.uint8 --save-ppmd-probs ../data/ppmd-probs.float16 --save-article-boundaries ../data/article-boundaries.int32
popd
