#!/bin/bash
set -e

source "$(dirname "$(readlink -f "$0")")/setup.sh"

require_file "${INDEX_FILE}"

setup_spdk
"${BUILD_DIR}/src/io/spdk/spdk_write" "${INDEX_FILE}" "${SSD_LIST}"
