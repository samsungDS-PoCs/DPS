#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/config.sh"

gamma="${1:-1.0}"
fill_fallback="${2:-0}"
data_type="${3:-${DATA_TYPE}}"
case "${data_type}" in
  float|uint8|int8) ;;
  *) echo "data_type must be float, uint8 or int8; got ${data_type}" >&2; exit 1 ;;
esac
echo "=== layout: gamma=${gamma} fill_fallback=${fill_fallback}" \
     "data_type=${data_type} ==="

cd "${ROOT}/release"
make -j

path_prefix="${INDEX_DIR%/}/"
base_file="${BASE_FILE}"
gt_file="${GT_FILE}"

partition_file="${path_prefix}_partition.bin"
original_partition_file="${path_prefix}_partition_old_id.bin"
relayout_partition_tmp="${path_prefix}_partition_new_id_tmp.bin"
old_disk_index="${path_prefix}_disk.index"
beam_disk_index="${path_prefix}_disk_beam_search.index"
input_pq="${path_prefix}_pq_compressed.bin"
beam_pq="${path_prefix}_pq_compressed_beam_search.bin"
relayout_disk_tmp="${path_prefix}_partition_tmp.index"
relayout_pq_tmp="${path_prefix}_pq_compressed_tmp.bin"
new_to_old_map="${path_prefix}_new_to_old_id_map.bin"
old_to_new_map="${path_prefix}_old_to_new_id_map.bin"
relayout_gt="${path_prefix}_gt10_relayout.ivecs"
case "${data_type}" in
  float) base_ext="fbin" ;;
  uint8) base_ext="u8bin" ;;
  int8)  base_ext="i8bin" ;;
esac
relayout_base="${path_prefix}_base_relayout.${base_ext}"

: "${relayout_partition_tmp:=${path_prefix}_partition_new_id_tmp.bin}"

./scripts/my_gp/new_mincut "${path_prefix}" "${base_file}" "${data_type}" \
  "${gamma}" "${fill_fallback}"

if [ ! -f "${input_pq}" ]; then
  echo "PQ file not found: ${input_pq}" >&2
  echo "Run disk index build first so _pq_compressed.bin exists." >&2
  exit 1
fi

echo "Running DiskANN-compatible relayout and PQ renumber..."
src_disk_index="${old_disk_index}"
src_pq="${input_pq}"
if [ -f "${beam_disk_index}" ]; then
  echo "Reusing pristine index: ${beam_disk_index}"
  src_disk_index="${beam_disk_index}"
fi
if [ -f "${beam_pq}" ]; then
  src_pq="${beam_pq}"
fi

./tests/utils/diskann_compat_relayout \
  "${src_disk_index}" \
  "${partition_file}" \
  "${src_pq}" \
  "${relayout_disk_tmp}" \
  "${relayout_pq_tmp}" \
  "${data_type}" \
  "${new_to_old_map}" \
  "${old_to_new_map}" \
  "${relayout_partition_tmp}"

if [ ! -f "${beam_disk_index}" ]; then
  mv "${old_disk_index}" "${beam_disk_index}"
fi
if [ ! -f "${beam_pq}" ]; then
  cp "${input_pq}" "${beam_pq}"
fi
cp "${partition_file}" "${original_partition_file}"

mv "${relayout_disk_tmp}" "${old_disk_index}"
mv "${relayout_pq_tmp}" "${input_pq}"
mv "${relayout_partition_tmp}" "${partition_file}"
if [ -f "${relayout_partition_tmp}.pageindeg" ]; then
  mv "${relayout_partition_tmp}.pageindeg" "${partition_file}.pageindeg"
fi

if [ -f "${gt_file}" ]; then
  echo "Converting ground truth to relayout new-id ivecs..."
  ./tests/utils/gt_to_relayout_ivecs \
    "${old_to_new_map}" \
    "${gt_file}" \
    "${relayout_gt}"
else
  echo "Ground-truth file not found, skipping GT relayout: ${gt_file}" >&2
fi

if [ -f "${base_file}" ]; then
  echo "Reordering base vectors into relayout physical order..."
  ./tests/utils/relayout_vector_bin \
    "${new_to_old_map}" \
    "${base_file}" \
    "${relayout_base}" \
    "${data_type}"
else
  echo "Base vector file not found, skipping vector relayout: ${base_file}" >&2
fi
