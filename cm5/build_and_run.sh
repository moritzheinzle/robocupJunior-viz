#!/usr/bin/env bash
set -euo pipefail
g++ -std=c++20 -O3 -march=native -pthread rcj_vision_stream.cpp $(pkg-config --cflags --libs opencv4) -o rcj_vision_stream
./rcj_vision_stream --port 8090 --width 640 --height 480 --fps 60 --mode "${1:-both}"
