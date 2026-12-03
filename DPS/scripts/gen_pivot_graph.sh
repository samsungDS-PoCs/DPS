#!/bin/bash
set -e

source "$(dirname "$(readlink -f "$0")")/setup.sh"

require_file "${BASE_FILE}" "Run the MARGO_DPS relayout (mcrun.sh) first; it writes the relayout base vectors."

mkdir -p "${NAV_DIR}"

"${BUILD_DIR}/bin/gen_small_file" "${NAV_SAMPLES}" "${DATA_SIZE}" "${BASE_FILE}" \
  "${NAV_DIR}/data.bin" "${NAV_DIR}/map.txt"
"${DISKANN_DIR}/build/apps/build_memory_index" --data_type "${DATA_TYPE}" --dist_fn "${DIST_FN}" \
  --index_path_prefix "${NAV_DIR}/nav_index" --data_path "${NAV_DIR}/data.bin" \
  -R "${NAV_R}" -L "${NAV_L}"
python3 "${SCRIPT_DIR}/gen_tag.py" "${NAV_DIR}/map.txt" "${NAV_DIR}/nav_index.tags"
