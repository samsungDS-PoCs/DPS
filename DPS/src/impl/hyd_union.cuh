#pragma once

#include "hyd.cuh"
#include "util.cuh"

namespace gustann {

  template <class T>
  __global__ void union_exact_kernel(
      const float *qdata, const uint8_t *buffer, const int32_t *request,
      const int32_t *new_id2page, const int32_t *page_start,
      const uint8_t *gpu_page_cache, const int32_t *page_src,
      int num_dims, int data_size, int header_bytes, int topk,
      int *nns, float *distances, int *found_cnt, int qcnt) {
    int bid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (bid >= qcnt) return;
    int node_u = request[bid];
    if (node_u == -1) return;

    const int psrc = page_src[bid];
    const uint8_t *page = (psrc >= 0)
                              ? (gpu_page_cache + (size_t)psrc * 4096)
                              : (buffer + (size_t)bid * 4096);
    const uint32_t m = ((const uint32_t *)page)[0];
    int pg = new_id2page[node_u];
    int ps = page_start[pg];

    const float *q = qdata + (size_t)num_dims * bid;
    const uint8_t *vec_block = page + header_bytes;

    for (uint32_t slot = 0; slot < m; slot++) {
      const T *vec = (const T *)(vec_block + (size_t)slot * data_size);
      float dist = square_sum_32(q, (T *)vec, num_dims);
      if (found_cnt[bid] >= topk &&
          dist >= distances[(size_t)bid * topk + topk - 1]) continue;
      retset_push_32(distances + bid * topk, nns + bid * topk,
                     found_cnt[bid], topk, dist, ps + (int)slot);
    }
  }

  __global__ void
    union_merge_kernel(
      const uint8_t *buffer, const int32_t *request,
      const uint8_t *gpu_page_cache, const int32_t *page_src,
      int num_chunks, const float *pq_dists, const uint8_t *compressed_data,
      int data_size, int header_bytes, int chunk, int pq_offset,
      const int max_m, const int ef_search,
      uint32_t *neighbor_id, float *neighbor_dist, Data *data) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int nodeid_u = request[bid];
    if (nodeid_u == -1) return;

    const int psrc = page_src[bid];
    const uint8_t *page = (psrc >= 0)
                              ? (gpu_page_cache + (size_t)psrc * 4096)
                              : (buffer + (size_t)bid * 4096);
    const uint32_t m = ((const uint32_t *)page)[0];
    const uint32_t U = ((const uint32_t *)page)[1];
    const uint32_t *union_ids =
        (const uint32_t *)(page + header_bytes + (size_t)m * data_size);

    int base = chunk * max_m;
    int valid = (int)U - base;
    if (valid > max_m) valid = max_m;
    if (valid < 0) valid = 0;
    const int work = max_m;

    extern __shared__ uint8_t shm_pool[];
    int *mv_pos = (int *)shm_pool;
    uint32_t *mv_id = (uint32_t *)(mv_pos + ef_search + max_m);
    float *mv_dist = (float *)(mv_id + ef_search + max_m);
    uint32_t *tmp_id = (uint32_t *)(mv_dist + ef_search + max_m);
    float *tmp_dist = (float *)(tmp_id + ef_search + max_m);

    int offset = (max_m + ef_search + 31) / 32 * 32 * bid;
    Data &ctx = data[bid];
    int sz = ctx.size;

    for (int i = tid; i < sz; i += blockDim.x) {
      tmp_id[i] = neighbor_id[offset + i];
      tmp_dist[i] = neighbor_dist[offset + i];
    }
    __syncthreads();

    if (tid >= valid) {
      if (tid < work) {
        tmp_id[sz + tid] = 0xffffffff - tid;
        tmp_dist[sz + tid] = INFINITY;
      }
    } else {
      int nodeid_v = tmp_id[sz + tid] = union_ids[base + tid];
      const float *dist_vec =
          pq_dists + (size_t)(pq_offset + bid) * PQSearchData::num_pivots * num_chunks;
      const uint8_t *cd = compressed_data + (long)nodeid_v * num_chunks;
      float dist = 0;
#pragma unroll 32
      for (int j = 0; j < num_chunks; j++) {
        dist += dist_vec[j * PQSearchData::num_pivots + cd[j]];
      }
      tmp_dist[sz + tid] = dist;
    }

    offset += sz;
    __syncthreads();

    for (int len = 2; len < 2 * work; len *= 2) {
      int array_id = tid / len;
      int start = array_id * len;
      int mid = min(start + len / 2, work);
      int end = min(start + len, work);
      if (tid >= start && tid < mid) {
        int id = lower_bound(tmp_dist + sz + mid, tmp_id + sz + mid,
                             0, end - mid, tmp_dist[sz + tid], tmp_id[sz + tid]);
        mv_pos[tid] = id + tid;
      }
      if (tid >= mid && tid < end) {
        int id = upper_bound(tmp_dist + sz, tmp_id + sz,
                             start, mid, tmp_dist[sz + tid], tmp_id[sz + tid]);
        mv_pos[tid] = id + tid - mid;
      }
      __syncthreads();
      __threadfence_block();
      if (tid < work) {
        mv_id[mv_pos[tid]] = tmp_id[sz + tid];
        mv_dist[mv_pos[tid]] = tmp_dist[sz + tid];
      }
      __syncthreads();
      if (tid < work) {
        tmp_id[sz + tid] = mv_id[tid];
        tmp_dist[sz + tid] = mv_dist[tid];
      }
      __syncthreads();
    }

    offset -= sz;
    if (tid < work) {
      int id = lower_bound(tmp_dist, tmp_id, 0, sz,
                           tmp_dist[sz + tid], tmp_id[sz + tid]);
      if (id != sz &&
          ((tmp_id[id] ^ tmp_id[sz + tid]) & 0x7fffffff) == 0) id++;
      mv_pos[sz + tid] = id + tid;
    }
    for (int i = tid; i < sz; i += blockDim.x) {
      int id = lower_bound(tmp_dist + sz, tmp_id + sz, 0, work,
                           tmp_dist[i], tmp_id[i]);
      mv_pos[i] = id + i;
    }
    __syncthreads();

    for (int i = tid; i < sz + work; i += blockDim.x) {
      mv_id[mv_pos[i]] = tmp_id[i];
      mv_dist[mv_pos[i]] = tmp_dist[i];
    }
    __syncthreads();

    int target = min(sz + work, 2 * ef_search);
    for (int i = tid; i < target; i += blockDim.x) {
      neighbor_id[offset + i] = mv_id[i];
      neighbor_dist[offset + i] = mv_dist[i];
    }
    if (threadIdx.x == 0) ctx.size = target;
  }

  __global__ void union_pick_kernel(
      const uint8_t *buffer, const int32_t *new_id2page,
      const int32_t *page_start,
      const uint8_t *gpu_page_cache, const int32_t *page_src,
      int32_t *request, const int max_m, const int ef_search,
      uint32_t *neighbor_id, float *neighbor_dist, int aligned_ef, Data *data,
      int qcnt, bool select_next) {
    int bid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (bid >= qcnt) return;
    int tid = threadIdx.x % 32;
    int node_u = request[bid];
    if (node_u == -1) return;
    int offset = aligned_ef * bid;

    const int psrc = page_src[bid];
    const uint8_t *page = (psrc >= 0)
                              ? (gpu_page_cache + (size_t)psrc * 4096)
                              : (buffer + (size_t)bid * 4096);
    const uint32_t page_m = ((const uint32_t *)page)[0];
    const uint32_t page_lo = (uint32_t)page_start[new_id2page[node_u]];

    Data &ctx = data[bid];
    int sz = ctx.size;
    int id = sz + 1;
    int target = (sz + 31) / 32 * 32;
    int count = 0;
    for (int i = tid; i < target; i += 32) {
      bool flag = (i != 0) && (i < sz) &&
        (((neighbor_id[offset + i] ^ neighbor_id[offset + i - 1]) & 0x7fffffff) == 0);
      unsigned mask = __ballot_sync(0xffffffff, flag);
      int mv = i - count - __popc(mask & ((1u << tid) - 1));
      uint32_t tmp_id = neighbor_id[offset + i];
      float tmp_dist = neighbor_dist[offset + i];
      if (i < sz && ((tmp_id & 0x7fffffffu) - page_lo) < page_m) {
        tmp_id |= 0x80000000u;
      }
      __syncwarp();
      if (i < sz && !flag) {
        neighbor_id[offset + mv] = tmp_id;
        neighbor_dist[offset + mv] = tmp_dist;
      }
      __syncwarp();
      if (!flag && id > mv && ((tmp_id & 0x80000000u) == 0)) {
        id = mv;
      }
      count += __popc(mask);
      __syncwarp();
    }
#pragma unroll
    for (int off = 32 / 2; off > 0; off /= 2) {
      int _id = __shfl_down_sync(0xffffffff, id, off);
      id = min(_id, id);
    }
    id = __shfl_sync(0xffffffff, id, 0);
    if (tid == 0) {
      if (!select_next) {
        ctx.size = min(sz - count, ef_search);
      } else if (id >= ef_search) {
        request[bid] = -1;
        ctx.size = 0;
      } else {
        request[bid] = (int)(neighbor_id[offset + id] & 0x7fffffffu);
        ctx.size = min(sz - count, ef_search);
        neighbor_id[offset + id] |= 0x80000000u;
      }
    }
  }

}
