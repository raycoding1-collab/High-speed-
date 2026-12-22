#!/bin/bash
# Motion preview -> mp4 with sound: tools/preview_encode.sh FRAMES_DIR AUDIO.wav OUT.mp4 [last frame]
# Missing frames repeat the previous one (previews render every second frame).
set -e; D=$1; L=${4:-1720}; T=$(mktemp -d); prev=""
for i in $(seq 1 "$L"); do f=$(printf "%s/frame_%05d.png" "$D" "$i"); [ -s "$f" ] && prev=$f; [ -n "$prev" ] && ln -s "$(realpath "$prev")" "$(printf "%s/f_%05d.png" "$T" "$i")"; done
ffmpeg -y -loglevel error -framerate 24 -i "$T/f_%05d.png" -i "$2" -c:v libx264 -crf 20 -preset medium -pix_fmt yuv420p -c:a aac -b:a 160k -shortest -movflags +faststart "$3"; rm -r "$T"; ls -la "$3"
