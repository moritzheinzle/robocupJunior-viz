#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OCV_FLAGS="$(pkg-config --cflags --libs opencv4)"
g++ -std=c++20 -O3 -march=native -pthread rcj_vision_stream.cpp ${OCV_FLAGS} -o rcj_vision_stream
./rcj_vision_stream --port 8090 --width 640 --height 480 --fps 60 --mode "${1:-both}" "${@:2}"
