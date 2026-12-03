#!/bin/bash
set -e

source "$(dirname "$(readlink -f "$0")")/setup.sh"

require_file "${INDEX_FILE}"
require_file "${NAV_DIR}/nav_index" "Run scripts/gen_pivot_graph.sh first."

if [ "${IO_BACKEND}" = "spdk" ]; then
  setup_spdk
fi

"${BUILD_DIR}/bin/search_disk_hybrid" \
  --query "${QUERY_FILE}" \
  --index "${INDEX_FILE}" \
  --ground_truth "${GT_FILE}" \
  --pq_data "${PQ_PREFIX}" \
  --partition "${PARTITION_FILE}" \
  --nav_graph "${NAV_DIR}" \
  --data_type "${DATA_TYPE}" \
  --io_backend "${IO_BACKEND}" \
  --ssd_list_file "${SSD_LIST}" \
  --topk "${TOPK}" --ef_search "${EF_SEARCH}" \
  -B "${MINI_BATCH}" -T "${THREADS}" -C "${CTX_PER_THREAD}" -R "${REPEAT}" \
  --page_expand_mode "${PAGE_EXPAND_MODE}" \
  --busy_mode "${BUSY_MODE}" --gpu_busy_pct "${GPU_BUSY_PCT}" \
  --expand_max "${EXPAND_MAX}" --page_staging "${PAGE_STAGING}" \
  --gpu_cache_percent "${GPU_CACHE_PERCENT}" --cache_percent "${CACHE_PERCENT}" \
  "$@"
