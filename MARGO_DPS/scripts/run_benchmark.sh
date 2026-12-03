#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/config.sh"

: "${TCMALLOC_RELEASE_RATE:=10}"
export TCMALLOC_RELEASE_RATE

if [ -n "${MARGO_ALLOC_PRELOAD:-}" ]; then
  export LD_PRELOAD="${MARGO_ALLOC_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}"
  echo "allocator: LD_PRELOAD=${LD_PRELOAD}"
else
  echo "allocator: tcmalloc (linked), TCMALLOC_RELEASE_RATE=${TCMALLOC_RELEASE_RATE}"
fi

if [ -x /usr/bin/time ]; then
  TIME_V=/usr/bin/time
else
  TIME_V=""
fi

INDEX_PREFIX_PATH="${INDEX_DIR%/}/"

print_usage_and_exit() {
  echo "Usage: ./run_benchmark.sh [debug/release] build"
  exit 1
}

check_dir_and_make_if_absent() {
  local dir=$1
  if [ -d $dir ]; then
    echo "Directory $dir is already exit. Remove or rename it and then re-run."
    exit 1
  else
    mkdir -p ${dir}
  fi
}

case $1 in
  debug)
    cmake -DCMAKE_BUILD_TYPE=Debug -S "${ROOT}" -B "${ROOT}/debug"
    EXE_PATH="${ROOT}/debug"
  ;;
  release)
    cmake -DCMAKE_BUILD_TYPE=Release -S "${ROOT}" -B "${ROOT}/release"
    EXE_PATH="${ROOT}/release"
  ;;
  *)
    print_usage_and_exit
  ;;
esac
pushd $EXE_PATH
make -j
popd

mkdir -p "${ROOT}/indices" && cd "${ROOT}/indices"

date
case $2 in
  build)
    check_dir_and_make_if_absent ${INDEX_PREFIX_PATH}
    echo "Building disk index..."
    if [ -n "${TIME_V}" ]; then
      RSS_REPORT="-v -o ${INDEX_PREFIX_PATH}build.time.log"
    else
      RSS_REPORT=""
    fi
    time ${TIME_V} ${RSS_REPORT} ${EXE_PATH}/tests/my_build_disk_index \
      --data_type $DATA_TYPE \
      --dist_fn $DIST_FN \
      --data_path $BASE_FILE \
      --index_path_prefix $INDEX_PREFIX_PATH \
      -R $R \
      -L $BUILD_L \
      -B $B \
      -M $M \
      -T $BUILD_T > ${INDEX_PREFIX_PATH}build.log
    if [ -f "${INDEX_PREFIX_PATH}build.time.log" ]; then
      echo "--- peak memory ---"
      grep -E "Maximum resident set size|Elapsed \(wall clock\)" \
        "${INDEX_PREFIX_PATH}build.time.log" || true
    fi
    cp ${INDEX_PREFIX_PATH}_disk.index ${INDEX_PREFIX_PATH}_disk_beam_search.index
  ;;
  *)
    print_usage_and_exit
  ;;
esac
