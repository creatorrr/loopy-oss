set -eu
cd /home/pollen/loopy-face-bench-20260919
mkdir -p results
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=1
timeout 50 venv312/bin/python bench_face_pi.py --detector none --seconds 30 --output results/control-idle.json
timeout 50 venv312/bin/python bench_face_pi.py --detector none --seconds 30 --load --output results/control-load.json
for size in 320 640; do
  height=$((size * 3 / 4))
  for load in idle load; do
    load_flag=''
    if [ "$load" = load ]; then load_flag='--load'; fi
    for detector in yunet mediapipe; do
      timeout 60 venv312/bin/python bench_face_pi.py --detector "$detector" --width "$size" --height "$height" --seconds 30 $load_flag --output "results/$detector-$size-$load.json"
    done
  done
done
venv312/bin/pip freeze > results/requirements.txt
