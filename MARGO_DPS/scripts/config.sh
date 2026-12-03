#!/bin/bash

INDEX_DIR=/opt/diskann/deep_100m/margo/
BASE_FILE=/opt/diskann/deep_100m/base100M.fbin
GT_FILE=/opt/diskann/deep_100m/deep100M_gt10

DATA_TYPE=float
DIST_FN=l2

R=64
BUILD_L=128
B=3.3
M=128
BUILD_T=$(nproc)
