#pragma once

#include "hyd.cuh"
#include "util.cuh"

namespace gustann {

  __global__ void __launch_bounds__(128, 14)
    merge_data_kernel
    (uint8_t *buffer, int32_t *request,
     int num_chunks, float* pq_dists, uint8_t *compressed_data,
     int nodes_per_page, int node_len, int data_len,
     int pq_offset,
     const int max_m, const int ef_search,
     uint32_t* neighbor_id, float* neighbor_dist, Data* data,
     const uint8_t* gpu_page_cache = nullptr,
     const int32_t* page_src = nullptr) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int nodeid_u = request[bid];
    if (nodeid_u == -1) return;

    extern __shared__ uint8_t shm_pool[];
    int* mv_pos = (int*) shm_pool;
    uint32_t* mv_id = (uint32_t*)(mv_pos + ef_search + max_m);
    float* mv_dist = (float*)(mv_id + ef_search + max_m);
    uint32_t* tmp_id = (uint32_t*)(mv_dist + ef_search + max_m);
    float* tmp_dist = (float*)(tmp_id + ef_search + max_m);

    int offset = (max_m + ef_search + 31) / 32 * 32 * bid;
    Data& ctx = data[bid];
    int sz = ctx.size;
    int edge_offset = nodeid_u % nodes_per_page * node_len + data_len;
    const int psrc = page_src ? page_src[bid] : -1;
    const uint8_t* page_base = (psrc >= 0)
                                   ? (gpu_page_cache + (size_t)psrc * 4096)
                                   : (buffer + (size_t)bid * 4096);
    int* buffer_u = (int*)(page_base + edge_offset);

    for (int i = tid; i < sz; i += blockDim.x) {
      tmp_id[i] = neighbor_id[offset + i];
      tmp_dist[i] = neighbor_dist[offset + i];
    }
    __syncthreads();

    int deg = buffer_u[0];

    if (tid >= deg) {
      if (tid < max_m) {
        tmp_id[sz + tid] = 0xffffffff - tid;
        tmp_dist[sz + tid] = INFINITY;
      }
    } else {
      int nodeid_v = tmp_id[sz + tid] = buffer_u[threadIdx.x + 1];
      float* dist_vec = pq_dists + (size_t)(pq_offset + bid) * PQSearchData::num_pivots * num_chunks;
      float dist = 0;
      uint8_t* data = compressed_data + (long) nodeid_v * num_chunks;

#pragma unroll 32
      for (int j = 0; j < num_chunks; j++) {
        dist += dist_vec[j * PQSearchData::num_pivots + data[j]];
      }

      tmp_dist[sz + tid] = dist;
    }

    offset += sz;
    __syncthreads();

    for (int len = 2; len < 2 * deg; len *= 2) {
      int array_id = tid / len;
      int start = array_id * len;
      int mid = min(start + len / 2, deg);
      int end = min(start + len, deg);
      if (tid >= start && tid < mid) {
        int id = lower_bound(tmp_dist + sz + mid,
                             tmp_id + sz + mid,
                             0, end - mid,
                             tmp_dist[sz + tid],
                             tmp_id[sz + tid]);
        mv_pos[tid] = id + tid;
      }
      if (tid >= mid && tid < end) {
        int id = upper_bound(tmp_dist + sz,
                             tmp_id + sz,
                             start, mid,
                             tmp_dist[sz + tid],
                             tmp_id[sz + tid]);
        mv_pos[tid] = id + tid - mid;
      }
      __syncthreads();
      __threadfence_block();

      if (tid < deg) {
        mv_id[mv_pos[tid]] = tmp_id[sz + tid];
        mv_dist[mv_pos[tid]] = tmp_dist[sz + tid];
      }

      __syncthreads();
      if (tid < deg) {
        tmp_id[sz + tid] = mv_id[tid];
        tmp_dist[sz + tid] = mv_dist[tid];
      }
      __syncthreads();
    }

    offset -= sz;
    if (tid < deg) {
      int id = lower_bound(tmp_dist,
                           tmp_id,
                           0, sz,
                           tmp_dist[sz + tid],
                           tmp_id[sz + tid]
                           );
      if (id != sz &&
          ((tmp_id[id] ^ tmp_id[sz + tid])
           & 0x7fffffff) == 0) id++;
      mv_pos[sz + tid] = id + tid;
    }
    for (int i = tid; i < sz; i += blockDim.x) {
      int id = lower_bound(tmp_dist + sz,
                           tmp_id + sz,
                           0, deg,
                           tmp_dist[i],
                           tmp_id[i]);
      mv_pos[i] = id + i;
    }
    __syncthreads();

    for (int i = tid; i < sz + deg; i += blockDim.x) {
      mv_id[mv_pos[i]] = tmp_id[i];
      mv_dist[mv_pos[i]] = tmp_dist[i];
    }
    __syncthreads();

    int target = min(sz + deg, 2 * ef_search);
    for (int i = tid; i < target; i += blockDim.x) {
      neighbor_id[offset + i] = mv_id[i];
      neighbor_dist[offset + i] = mv_dist[i];
    }
    if (threadIdx.x == 0) ctx.size = target;
  }

  static constexpr int kConvergeNv = 5;

  template <class T>
  __global__ void unify_kernel
  (float* qdata, uint8_t* buffer, int32_t* page_request, int32_t* request,
   const uint8_t* gpu_page_cache, const int32_t* page_src,
   const int num_dims,
   const int max_m, const int ef_search,  const int topk,
   int* nns, float* distances, int* found_cnt,
   uint32_t* neighbor_id, float* neighbor_dist,
   int nodes_per_page, int node_len, int data_len, Data* data,
   int qcnt, bool select_next) {

    int bid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (bid >= qcnt) return;
    int tid = threadIdx.x % 32;
    int offset = (max_m + ef_search + 31) / 32 * 32 * bid;
    float* src_vec = qdata + num_dims * bid;

    if (request[bid] == -1) return;
    int node_u = page_request[bid];

    if (node_u != -1) {
      int buffer_offset = node_u % nodes_per_page * node_len;
      const int psrc = page_src ? page_src[bid] : -1;
      const uint8_t* page = (psrc >= 0) ? (gpu_page_cache + (size_t)psrc * 4096)
                                        : (buffer + (size_t)bid * 4096);
      T* buffer_u = (T *)(page + buffer_offset);
      float dist = square_sum_32(src_vec, buffer_u, num_dims);
      retset_push_32(distances + bid * topk, nns + bid * topk, found_cnt[bid],
                     topk, dist, node_u);
    } else if (!select_next) {
      return;
    }

    Data& ctx = data[bid];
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
    for (int offset = 32 / 2; offset > 0; offset /= 2) {
      int _id = __shfl_down_sync(0xffffffff, id, offset);
      id = min(_id, id);
    }
    if (tid == 0)  {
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
      if (select_next && id >= kConvergeNv) ctx.converged = 1;
    }
  }

}
