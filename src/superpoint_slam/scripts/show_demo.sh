#!/usr/bin/env bash
set -euo pipefail

workspace="${HOME}/ros2_ws"
cd "${workspace}"

usage() {
  cat <<'EOF'
Usage: src/superpoint_slam/scripts/show_demo.sh {kitti|euroc_mh01|euroc_mh03|ocams [sequence]}

Shows saved trajectory results in RViz2 without rerunning the models.

Examples:
  src/superpoint_slam/scripts/show_demo.sh kitti
  src/superpoint_slam/scripts/show_demo.sh euroc_mh01
  src/superpoint_slam/scripts/show_demo.sh euroc_mh03
  src/superpoint_slam/scripts/show_demo.sh ocams 02
EOF
}

source_ros() {
  # ROS setup files can read unset AMENT_* variables. Temporarily disable nounset.
  set +u
  strip_stale_overlay "${HOME}/install" "${HOME}/build"
  source /opt/ros/humble/setup.bash
  if [[ -f "${workspace}/install/setup.bash" ]]; then
    source "${workspace}/install/setup.bash"
  fi
  strip_stale_overlay "${HOME}/install" "${HOME}/build"
  set -u
}

strip_stale_overlay() {
  local stale_install="$1"
  local stale_build="$2"
  local var value filtered entry
  for var in AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH; do
    value="${!var:-}"
    filtered=""
    IFS=':' read -ra entries <<< "${value}"
    for entry in "${entries[@]}"; do
      [[ -z "${entry}" ]] && continue
      case "${entry}" in
        "${stale_install}"|\
        "${stale_install}/"*|\
        "${stale_build}"|\
        "${stale_build}/"*)
          continue
          ;;
      esac
      if [[ -z "${filtered}" ]]; then
        filtered="${entry}"
      else
        filtered="${filtered}:${entry}"
      fi
    done
    export "${var}=${filtered}"
  done
}

require_file() {
  local path="$1"
  if [[ ! -s "${path}" ]]; then
    echo "Missing required result: ${path}" >&2
    return 1
  fi
}

demo="${1:-}"
if [[ -z "${demo}" || "${demo}" == "-h" || "${demo}" == "--help" ]]; then
  usage
  exit 0
fi

source_ros

case "${demo}" in
  kitti)
    require_file "results/kitti_model_matrix/comparison_2700.md"
    require_file "results/kitti_p3_ablation/P3-A4_vio.csv"
    require_file "results/vins_fusion_ros2_kitti_seq00/vio.txt"
    exec src/superpoint_slam/scripts/visualize_kitti_seq00_model_matrix.sh
    ;;
  euroc_mh01|mh01)
    require_file "results/euroc_model_matrix/comparison.md"
    require_file "results/vins_fusion_euroc_mh01/vio.csv"
    require_file "results/vins_fusion_euroc_mh01_superpoint/vio.csv"
    exec src/superpoint_slam/scripts/visualize_euroc_mh01_model_matrix.sh
    ;;
  euroc_mh03|mh03)
    require_file "results/euroc_mh03_model_matrix/comparison.md"
    require_file "results/vins_fusion_euroc_mh03/vio.csv"
    require_file "results/vins_fusion_euroc_mh03_superpoint/vio.csv"
    exec src/superpoint_slam/scripts/visualize_euroc_mh03_model_matrix.sh
    ;;
  ocams)
    sequence="${2:-02}"
    require_file "results/ocams_p3/sequence_${sequence}/P3-A4_vio.csv"
    exec src/superpoint_slam/scripts/visualize_ocams_p3_result.sh "${sequence}"
    ;;
  *)
    echo "Unknown demo: ${demo}" >&2
    usage >&2
    exit 2
    ;;
esac
