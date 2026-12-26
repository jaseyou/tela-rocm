#!/usr/bin/env bash
# Builds the patched FFmpeg 5.1 that --ref-tokens codec decodes with (native/third_party/ffmpeg_gazer, LGPL-2.1+).
# Usage: scripts/build_codec_gazer.sh <install-prefix>, then configure tela with -DTELA_CODEC_GAZER_ROOT=<install-prefix>
set -euo pipefail

readonly URL="https://ffmpeg.org/releases/ffmpeg-5.1.tar.bz2"
readonly SHA256="32b56fb01ce90d452958ae25e91c9564abf49ed5453c127bec23c63e530aa8fa"
readonly PATCH="$(cd "$(dirname "$0")/.." && pwd)/native/third_party/ffmpeg_gazer/ffmpeg-5.1.patch"

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <install-prefix>" >&2
  exit 2
fi

readonly PREFIX="$(mkdir -p "$1" && cd "$1" && pwd)"
readonly BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

IS_WINDOWS=0
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) IS_WINDOWS=1 ;;
esac

if [[ "$IS_WINDOWS" -eq 1 ]]; then
  # Ensure MSVC cl.exe and link.exe win over MSYS2's /usr/bin/link.
  CL_WIN="$(where.exe cl.exe 2>/dev/null | head -1 | tr -d '\r' || true)"
  if [[ -z "$CL_WIN" ]]; then
    echo "ERROR: cl.exe not found on PATH; run from an x64 MSVC Developer environment" >&2
    exit 1
  fi
  CL_DIR="$(dirname "$(cygpath -u "$CL_WIN")")"
  export PATH="$CL_DIR:$PATH"
  if ! command -v make >/dev/null 2>&1; then
    echo "ERROR: make not found on PATH; run from MSYS2 bash (MSYS2_PATH_TYPE=inherit) inside an x64 MSVC Developer environment" >&2
    exit 1
  fi
fi

curl -fsSL --retry 5 --retry-delay 2 -o "$BUILD/ffmpeg.tar.bz2" "$URL"
echo "$SHA256  $BUILD/ffmpeg.tar.bz2" | sha256sum -c - > /dev/null
tar -xjf "$BUILD/ffmpeg.tar.bz2" -C "$BUILD"
cd "$BUILD/ffmpeg-5.1"
patch -p1 < "$PATCH"
# FFmpeg 5.1 exports H.264 motion vectors only when a decoder of the mpegvideo family is built (CONFIG_MPEGVIDEODEC
# gates ff_print_debug_info2 in libavcodec/h264dec.c), so the h263 decoder is enabled for that alone.
COMMON_FLAGS=(
  --prefix="$PREFIX" --enable-shared --disable-static --disable-asm --disable-x86asm
  --disable-autodetect --disable-everything --disable-programs --disable-doc --disable-avdevice
  --disable-avfilter --disable-swscale --disable-swresample --disable-network
  --enable-decoder=h264 --enable-decoder=h263 --enable-demuxer=mov --enable-protocol=file
)
if [[ "$IS_WINDOWS" -eq 1 ]]; then
  ./configure --toolchain=msvc --arch=x86_64 --disable-debug "${COMMON_FLAGS[@]}"
  # Skip MSVC .d dependency generation (unneeded for a clean one-shot build and avoids MSYS2/GNU Make 4.4 awk escaping bugs).
  printf '\nCCDEP =\nCC_DEPFLAGS =\n' >> ffbuild/config.mak
else
  ./configure --enable-pic "${COMMON_FLAGS[@]}"
  printf '\nSHFLAGS += -Wl,-z,origin -Wl,-rpath,\x27$$$$ORIGIN\x27\n' >> ffbuild/config.mak
fi
make -j"$(nproc)"
make install
if [[ "$IS_WINDOWS" -eq 1 ]]; then
  # Normalize MSVC import libraries into $PREFIX/lib if FFmpeg placed them in $PREFIX/bin.
  mkdir -p "$PREFIX/lib"
  for lib in avformat avcodec avutil; do
    if [[ ! -f "$PREFIX/lib/${lib}.lib" && -f "$PREFIX/bin/${lib}.lib" ]]; then
      cp -f "$PREFIX/bin/${lib}.lib" "$PREFIX/lib/${lib}.lib"
    fi
  done
  PREFIX_HINT="$(cygpath -m "$PREFIX" 2>/dev/null || echo "$PREFIX")"
else
  PREFIX_HINT="$PREFIX"
fi
echo "codec gazer installed in $PREFIX: configure tela with -DTELA_CODEC_GAZER_ROOT=$PREFIX_HINT"
