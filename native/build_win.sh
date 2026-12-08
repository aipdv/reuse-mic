#!/bin/sh
# Windows build (llvm-mingw clang, AVX-512 target). Needs OpenBLAS (fetched into third_party/, not in git).
cd "$(dirname "$0")" || exit 1
CC=${CC:-/c/Users/prada/tools/llvm-mingw-20261117-ucrt-x86_64/bin/clang.exe}
OB=third_party/openblas
if [ ! -f $OB/lib/libopenblas.dll.a ]; then
  mkdir -p third_party && gh release download v0.3.34 -R OpenMathLib/OpenBLAS -p 'OpenBLAS-0.3.34-x64.zip' --dir third_party --clobber &&
  mkdir -p $OB && unzip -oq third_party/OpenBLAS-0.3.34-x64.zip -d $OB || exit 1
fi
if [ ! -s reuse_rt.bin ]; then  # weights: numpy-only exporter, no torch
  uv run -q --no-project --with numpy python -I export_weights_np.py "${REUSE_SAFETENSORS:-C:/Users/prada/.bb/thread-storage/thr_mwicvhd6fy/w/model.safetensors}" reuse_rt.bin || exit 1
fi
cp $OB/bin/libopenblas.dll . &&
"$CC" -O3 -ffast-math -march=icelake-client -fblocks -Wno-deprecated-declarations -I$OB/include -o reuse.exe reuse_cli.c reuse_engine.c pocketfft.c \
  -L$OB/lib -lopenblas -lavrt -lwinmm -Wl,-Bstatic -lpthread -Wl,-Bdynamic  # static winpthread: exe runs outside the mingw shell
