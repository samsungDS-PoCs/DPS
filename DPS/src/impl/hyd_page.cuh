#pragma once

#include "hyd.cuh"
#include "util.cuh"

namespace gustann {

  static constexpr int kMaxPageNodes = 32;

  __device__ __forceinline__ void page_bounds(
      int node_u, int nodes_per_page, int num_data, int &base_id, int &nslots) {
    base_id = (node_u / nodes_per_page) * nodes_per_page;
    nslots = nodes_per_page;
    if (base_id + nslots > num_data) nslots = num_data - base_id;
  }

  template <class T>
  __global__ void page_exact_kernel(
      const float *qdata, const uint8_t *buffer, const int32_t *request,
      const uint8_t *gpu_page_cache, const int32_t *page_src,
      int num_dims, int nodes_per_page, int node_len, int num_data,
      int topk, int n_expand, int32_t *top_slots,
      int *nns, float *distances, int *found_cnt, int qcnt) {
    int bid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (bid >= qcnt) return;
    int node_u = request[bid];
    if (node_u == -1) return;

    const int psrc = page_src[bid];
    const uint8_t *page = (psrc >= 0) ? (gpu_page_cache + (size_t)psrc * 4096)
                                      : (buffer + (size_t)bid * 4096);
    int base_id, nslots;
    page_bounds(node_u, nodes_per_page, num_data, base_id, nslots);
    const int slot_t = node_u - base_id;
    const int lane = threadIdx.x % 32;

    const int n_exact = (n_expand <= 1) ? 1 : nslots;

    extern __shared__ float shm_exact[];
    float *myd = shm_exact + (threadIdx.x / 32) * nodes_per_page;

    const float *q = qdata + (size_t)num_dims * bid;
    for (int si = 0; si < n_exact; si++) {
      const int slot = (n_exact == 1) ? slot_t : si;
      const T *vec = (const T *)(page + (size_t)slot * node_len);
      float dist = square_sum_32(q, (T *)vec, num_dims);
      if (lane == 0) myd[slot] = dist;
      if (found_cnt[bid] >= topk &&
          dist >= distances[(size_t)bid * topk + topk - 1]) continue;
      retset_push_32(distances + bid * topk, nns + bid * topk,
                     found_cnt[bid], topk, dist, base_id + slot);
    }

    __syncwarp();
    if (lane == 0) {
      int32_t *out = top_slots + (size_t)bid * nodes_per_page;
      if (n_expand <= 1) {
        out[0] = slot_t;
        for (int k = 1; k < nodes_per_page; k++) out[k] = -1;
        return;
      }
      if (n_expand >= nslots) {
        for (int k = 0; k < nslots; k++) out[k] = k;
        for (int k = nslots; k < nodes_per_page; k++) out[k] = -1;
      } else {
        out[0] = slot_t;
        int cnt = 1;
        uint32_t used = 1u << slot_t;
        while (cnt < n_expand) {
          int best = -1;
          float bd = INFINITY;
          for (int t = 0; t < nslots; t++) {
            if ((used >> t) & 1u) continue;
            if (myd[t] < bd) { bd = myd[t]; best = t; }
          }
          if (best < 0) break;
          used |= 1u << best;
          out[cnt++] = best;
        }
        for (int k = cnt; k < nodes_per_page; k++) out[k] = -1;
      }
    }
  }

  __global__ void page_merge_kernel(
      const uint8_t *buffer, const int32_t *request,
      const uint8_t *gpu_page_cache, const int32_t *page_src,
      int num_chunks, const float *pq_dists, const uint8_t *compressed_data,
      int nodes_per_page, int node_len, int data_len, int deg_stride,
      int num_data, int pq_offset, int n_expand, const int32_t *top_slots,
      const int page_work, const int ef_search, const int aligned_ef,
      uint32_t *neighbor_id, float *neighbor_dist, Data *data) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int nodeid_u = request[bid];
    if (nodeid_u == -1) return;

    const int psrc = page_src[bid];
    const uint8_t *page = (psrc >= 0) ? (gpu_page_cache + (size_t)psrc * 4096)
                                      : (buffer + (size_t)bid * 4096);
    Data &ctx = data[bid];
    const int32_t *slots = top_slots + (size_t)bid * nodes_per_page;

    const int work = n_expand * deg_stride;

    const int stride = ef_search + work;
    extern __shared__ uint8_t shm_pool[];
    int *mv_pos = (int *)shm_pool;
    uint32_t *mv_id = (uint32_t *)(mv_pos + stride);
    float *mv_dist = (float *)(mv_id + stride);
    uint32_t *tmp_id = (uint32_t *)(mv_dist + stride);
    float *tmp_dist = (float *)(tmp_id + stride);

    int offset = aligned_ef * bid;
    int sz = ctx.size;

    for (int i = tid; i < sz; i += blockDim.x) {
      tmp_id[i] = neighbor_id[offset + i];
      tmp_dist[i] = neighbor_dist[offset + i];
    }
    __syncthreads();

    int nodeid_v = -1;
    {
      const int j = tid / deg_stride;
      const int k = tid - j * deg_stride;
      const int slot = (j < n_expand) ? slots[j] : -1;
      if (slot >= 0) {
        const int *rec =
            (const int *)(page + (size_t)slot * node_len + data_len);
        const int deg = rec[0];
        if (k < deg) nodeid_v = rec[1 + k];
      }
    }

    if (nodeid_v < 0) {
      if (tid < work) {
        tmp_id[sz + tid] = 0xffffffff - tid;
        tmp_dist[sz + tid] = INFINITY;
      }
    } else {
      tmp_id[sz + tid] = (uint32_t)nodeid_v;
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

    int nnew = work;
    if (n_expand > 1) {
      const int lane = tid & 31;
      const int warp = tid >> 5;
      const int nwarps = (work + 31) / 32;
      const int dup =
          (tid > 0 && tid < work &&
           ((tmp_id[sz + tid] ^ tmp_id[sz + tid - 1]) & 0x7fffffff) == 0) ? 1 : 0;
      const int real = (nodeid_v >= 0) ? 1 : 0;
      const unsigned mask = __ballot_sync(0xffffffff, dup);
      const unsigned rmask = __ballot_sync(0xffffffff, real);
      if (lane == 0 && warp < nwarps) {
        mv_pos[warp] = __popc(mask);
        mv_pos[nwarps + warp] = __popc(rmask);
      }
      __syncthreads();
      int before = 0, ndup = 0, nreal = 0;
      for (int w = 0; w < nwarps; w++) {
        const int c = mv_pos[w];
        if (w < warp) before += c;
        ndup += c;
        nreal += mv_pos[nwarps + w];
      }
      const int pos = tid - (before + __popc(mask & ((1u << lane) - 1)));
      __syncthreads();
      if (tid < work && !dup) {
        mv_id[pos] = tmp_id[sz + tid];
        mv_dist[pos] = tmp_dist[sz + tid];
      }
      nnew = nreal - ndup;
      __syncthreads();
      if (tid < nnew) {
        tmp_id[sz + tid] = mv_id[tid];
        tmp_dist[sz + tid] = mv_dist[tid];
      }
      __syncthreads();
    } else {
      const int lane = tid & 31;
      const int warp = tid >> 5;
      const int nwarps = (work + 31) / 32;
      const unsigned rmask = __ballot_sync(0xffffffff, nodeid_v >= 0);
      if (lane == 0 && warp < nwarps) {
        mv_pos[warp] = __popc(rmask);
      }
      __syncthreads();
      int nreal = 0;
      for (int w = 0; w < nwarps; w++) nreal += mv_pos[w];
      nnew = nreal;
      __syncthreads();
    }

    offset -= sz;
    if (tid < nnew) {
      int id = lower_bound(tmp_dist, tmp_id, 0, sz,
                           tmp_dist[sz + tid], tmp_id[sz + tid]);
      if (id != sz &&
          ((tmp_id[id] ^ tmp_id[sz + tid]) & 0x7fffffff) == 0) id++;
      mv_pos[sz + tid] = id + tid;
    }
    for (int i = tid; i < sz; i += blockDim.x) {
      int id = lower_bound(tmp_dist + sz, tmp_id + sz, 0, nnew,
                           tmp_dist[i], tmp_id[i]);
      mv_pos[i] = id + i;
    }
    __syncthreads();

    for (int i = tid; i < sz + nnew; i += blockDim.x) {
      mv_id[mv_pos[i]] = tmp_id[i];
      mv_dist[mv_pos[i]] = tmp_dist[i];
    }
    __syncthreads();

    int target = min(sz + nnew, 2 * ef_search);
    for (int i = tid; i < target; i += blockDim.x) {
      neighbor_id[offset + i] = mv_id[i];
      neighbor_dist[offset + i] = mv_dist[i];
    }
    if (threadIdx.x == 0) ctx.size = target;
  }

  __global__ void page_pick_kernel(
      int32_t *request, const int ef_search, int nodes_per_page, int num_data,
      int n_expand, const int32_t *top_slots,
      uint32_t *neighbor_id, float *neighbor_dist, int aligned_ef,
      Data *data, int qcnt) {
    int bid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (bid >= qcnt) return;
    int tid = threadIdx.x % 32;
    int node_u = request[bid];
    if (node_u == -1) return;
    int offset = aligned_ef * bid;

    Data &ctx = data[bid];
    int base_id, nslots;
    page_bounds(node_u, nodes_per_page, num_data, base_id, nslots);
    const int32_t *slots = top_slots + (size_t)bid * nodes_per_page;
    const uint32_t page_lo = (uint32_t)base_id;
    const uint32_t page_cnt = (uint32_t)nslots;

    int sz = ctx.size;
    int id = 0x7fffffff;
    int target = (sz + 31) / 32 * 32;
    int count = 0;
    for (int i = tid; i < target; i += 32) {
      bool flag = (i != 0) && (i < sz) &&
        (((neighbor_id[offset + i] ^ neighbor_id[offset + i - 1]) & 0x7fffffff) == 0);
      unsigned mask = __ballot_sync(0xffffffff, flag);
      int mv = i - count - __popc(mask & ((1u << tid) - 1));
      uint32_t tmp_id = neighbor_id[offset + i];
      float tmp_dist = neighbor_dist[offset + i];
      if (i < sz) {
        const uint32_t off = (tmp_id & 0x7fffffffu) - page_lo;
        if (off < page_cnt) {
          for (int k = 0; k < n_expand; k++) {
            if (slots[k] >= 0 && (uint32_t)slots[k] == off) {
              tmp_id |= 0x80000000u;
              break;
            }
          }
        }
      }
      __syncwarp();
      if (i < sz && !flag) {
        neighbor_id[offset + mv] = tmp_id;
        neighbor_dist[offset + mv] = tmp_dist;
      }
      __syncwarp();
      if (i < sz && !flag && id > mv && ((tmp_id & 0x80000000u) == 0)) {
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
      const int newsz = min(sz - count, ef_search);
      if (id >= newsz) {
        request[bid] = -1;
        ctx.size = 0;
      } else {
        request[bid] = (int)(neighbor_id[offset + id] & 0x7fffffffu);
        ctx.size = newsz;
        neighbor_id[offset + id] |= 0x80000000u;
      }
    }
  }

}
