#!/usr/bin/env bash
set -euo pipefail

cd "${HOME}/ros2_ws"

export START_INDEX="${START_INDEX:-2700}"
export END_INDEX="${END_INDEX:-4540}"
export RATE_HZ="${RATE_HZ:-3.0}"
export RESULT_ROOT="${RESULT_ROOT:-${HOME}/ros2_ws/results/kitti_p3_segment_${START_INDEX}_${END_INDEX}}"
export SHARED_VINS_DIR="${SHARED_VINS_DIR:-${HOME}/ros2_ws/results/vins_fusion_kitti_seq00_superpoint_segment_${START_INDEX}_${END_INDEX}}"

variants=("${@}")
if [[ ${#variants[@]} -eq 0 ]]; then
  variants=(P3-A1 P3-A2 P3-A3 P3-A4)
fi

for variant in "${variants[@]}"; do
  case "${variant}" in
    P3-A1|P3-A2|P3-A3|P3-A4) ;;
    *)
      echo "Usage: $0 [P3-A1] [P3-A2] [P3-A3] [P3-A4]" >&2
      exit 2
      ;;
  esac

  echo
  echo "=== Running ${variant} on KITTI 00 frames ${START_INDEX}-${END_INDEX} ==="
  if ! src/superpoint_slam/scripts/run_kitti_seq00_p3_ablation.sh "${variant}"; then
    echo "WARNING: ${variant} failed or was interrupted; continuing with remaining variants." >&2
  fi
done

echo
echo "=== Evaluating KITTI 00 P3 segment ${START_INDEX}-${END_INDEX} ==="
src/superpoint_slam/scripts/evaluate_kitti_seq00_p3_segment_2700_4540.sh
