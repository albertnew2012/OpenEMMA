#!/bin/bash
# The important OpenEMMA commands. Run from anywhere:
#   study/scripts/run.sh demo                 README command: Qwen2-VL-7B, scenes 0103 + 1077
#   study/scripts/run.sh demo-full            README GIFs: scenes 0061 + 0103 + 1077 with YOLO3D boxes
#   study/scripts/run.sh compare MODEL [GPU]  one model on all 10 mini scenes; MODEL = qwen | qwen3.5 | llava | gpt
#   study/scripts/run.sh eval LABEL=DIR ...   fair L2 + coverage vs the keep-last baseline
#   study/scripts/run.sh results              both analyses on the 2026-12-06 comparison runs
#   study/scripts/run.sh gif DIR              turn a result folder's .mp4 files into README-style GIFs
# Results land in <model>_results/openemma/<timestamp>/. GPU defaults to 0.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ALL=scene-0061,scene-0103,scene-0553,scene-0655,scene-0757,scene-0796,scene-0916,scene-1077,scene-1094,scene-1100
QWEN35_DIR=/home/albert/Desktop/qwen35-lab/Qwen3.5-4B

case "$1" in
  demo)      CUDA_VISIBLE_DEVICES=${2:-0} $PY main.py --model-path qwen --method openemma ;;
  demo-full) CUDA_VISIBLE_DEVICES=${2:-0} $PY main.py --model-path qwen --method openemma \
               --scenes scene-0061,scene-0103,scene-1077 --yolo3d ;;
  compare)
    extra=()
    [ "$2" = qwen3.5 ] && extra=(--model-dir "$QWEN35_DIR")
    [ "$2" = gpt ] && [ -z "$OPENAI_API_KEY" ] && { echo "export OPENAI_API_KEY first (GPT-4o is paid)"; exit 1; }
    CUDA_VISIBLE_DEVICES=${3:-0} $PY main.py --model-path "$2" --method openemma --scenes $ALL "${extra[@]}" ;;
  eval)      shift; $PY study/scripts/eval_l2.py "$@" ;;
  results)
    RUNS=("Qwen2-VL-7B=qwen_results/openemma/20261206-214723,qwen_results/openemma/20261206-221203" \
    "Qwen3.5-4B=qwen3.5_results/openemma/20261206-213921,qwen3.5_results/openemma/20261206-221024" \
    "LLaVA-1.6-7B=llava_results/openemma/20261206-223341,llava_results/openemma/20261206-224843")
    $PY study/scripts/eval_l2.py "${RUNS[@]}"; echo; $PY study/scripts/analyze_copying.py "${RUNS[@]}" ;;
  gif)
    for f in "$2"/*.mp4; do
      ffmpeg -v error -y -i "$f" -vf "split[a][b];[a]palettegen[p];[b][p]paletteuse" "${f%.mp4}.gif"
      echo "wrote ${f%.mp4}.gif"
    done ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
