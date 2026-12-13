#!/bin/sh
# The engine under an idle nsys session ("tf"); capture.sh opens and closes windows with nsys start/stop.
# The options of earlier TensorFold nsys captures on GB10 (graph kernels traced per node).
exec nsys launch --session-new=tf --trace=cuda,nvtx,osrt --cuda-graph-trace=node --wait=all "$@"
