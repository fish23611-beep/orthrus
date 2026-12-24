cd "$(dirname "$0")/.."
mkdir -p logs tmp state outputs weights
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
if [ "$1" = gpu ]; then export CUDA_VISIBLE_DEVICES=0; fi
exec nice -n 15 ionice -c 3 python -u scripts/run_r3.py "$1" >> "logs/$1.log" 2>&1
