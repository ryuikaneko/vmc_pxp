#!/usr/bin/env bash
# Invoke from this directory, or set PROG to the executable's absolute path.
# L RESTART must identify the same lattice and basis.
set -euo pipefail
: "${L:?set L}" "${RESTART:?set RESTART}" "${TAG:?set a new output TAG}"
[[ -r "$RESTART" ]] || { echo "Cannot read $RESTART" >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
launcher=()
if [[ -n ${SLURM_JOB_ID:-} ]]; then launcher=(srun)
#elif [[ -n ${PBS_NODEFILE:-} ]]; then launcher=(mpirun -np "$(wc -l < "$PBS_NODEFILE")")
elif [[ -n ${PBS_NODEFILE:-} ]]; then launcher=(mpiexec -n "$(wc -l < "$PBS_NODEFILE")")
else launcher=(mpirun -np "${NP:-2}"); fi
extra=()
if [[ ${SNAPSHOT_RELATIVE:-0} == 1 ]]; then extra+=(--snapshot-relative); fi
if [[ ${CHECKERBOARD:-0} == 1 ]]; then extra+=(--checkerboard); fi
if [[ ${MEASURE_ONLY:-0} == 1 ]]; then extra+=(--measure-only); fi
if [[ ${MEASURE_ONLY:-0} != 1 ]]; then
  extra+=(--snapshot-every "${SNAPSHOT_EVERY:-100}" --checkpoint-every "${CHECKPOINT_EVERY:-100}")
fi
exec "${launcher[@]}" "${PROG:-./code_vmc_2d_cdw}" \
  --Lx "$L" --Ly "$L" --jx 1 --jn 0 --jp 0 --z "${Z:-0.65}" \
  --restart "$RESTART" --initial-noise 0 --iterations "${STEPS:-500}" \
  --average-iterations "${AVERAGE:-100}" --learning-rate "${LR:-0.03}" \
  --opt-samples "${OPT_SAMPLES:-10240}" --final-samples "${FINAL_SAMPLES:-204800}" \
  --opt-burn "${OPT_BURN:-500}" --final-burn "${FINAL_BURN:-2000}" \
  --seed "${SEED:-12345}" --ed-max-sites 0 \
  --output-root "${OUT:-relax_dat}" --output-prefix "$TAG" --verbose "${extra[@]}"
