#!/bin/sh
set -eu
src=$1
lib=$(cd "$2" && pwd)
mkdir -p local
c++ -std=c++17 -O3 -I"$src/include" -I"$src/ggml/include" model/choose.cpp \
  -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o local/choose
