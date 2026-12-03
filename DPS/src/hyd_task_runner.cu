#include "hyd_task_runner.cuh"

#include "impl/util.cuh"
#include "impl/nav.cuh"
#include "impl/pq.cuh"

#include "impl/hyd_search_v1.cuh"
#include "impl/hyd_search_v2.cuh"
#include "impl/hyd_union.cuh"
#include "impl/hyd_page.cuh"

#ifndef UNION_CHUNK
#define UNION_CHUNK 256
#endif

namespace gustann {

  static __global__ void init_search(float* qdata, PQSearchData* pq_data, int stream_offset, int dim) {
    pq_data->init_query(qdata + blockIdx.x * dim, stream_offset);
  }

  static __global__ void prepare_page_node_request(int32_t* dest, const int32_t* src,
                                                   int node_offset,
                                                   int nodes_per_page, int qcnt,
                                                   const Data* data, bool cond) {
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= qcnt) return;
    int node = src[bid];
    if (node == -1) {
      dest[bid] = -1;
      return;
    }
    if (cond && !data[bid].converged && node_offset != node % nodes_per_page) {
      dest[bid] = -1;
      return;
    }
    dest[bid] = (node / nodes_per_page) * nodes_per_page + node_offset;
  }

  static __global__ void copy_page(uint8_t* dest, uint8_t* src, int32_t* request, const int data_len, const int data_cnt) {
    int tid = threadIdx.x;
    assert(data_len % 4 == 0);

    int x = request[blockIdx.x];
    if (x == -1) return;
    uint32_t* local_dest = (uint32_t*)(dest + blockIdx.x * PAGE_SIZE);
    uint32_t* local_src = (uint32_t*)(src + blockIdx.x * PAGE_SIZE);
    int len = data_len / 4;
    int offset = x % data_cnt * len;
    for (int i = tid; i < len; i += blockDim.x) {
      local_dest[i + offset] = local_src[i + offset];
    }
  }

  void TaskRunner::init_query(const float* qdata, int _qcnt, int* _nns, float* _dis, int *_found_cnt, int *_start_pt) {
    time_init_issue -= elapsed();
    {
      const double t = elapsed();
      latency -= t;
      batch_t0_ = t;
    }
    cnt_query++;
    close_open_intervals();
    qcnt = _qcnt;
    nns = _nns;
    distances = _dis;
    found_cnt = _found_cnt;

    round = 0;
    iter_ = 0;
    if (page_expand_mode != COND_ALL_NODES) {
      n_expand_ = nodes_per_page_;
    }
    start_pt = _start_pt;

    CHECK_CUDA(cudaStreamSynchronize(stream));
    time_gpu -= elapsed();
    CHECK_CUDA(cudaMemsetAsync(d_found_cnt,
                               0, sizeof(int) * qcnt, stream));
    CHECK_CUDA(cudaMemsetAsync(thrust::raw_pointer_cast(d_ctx.data()),
                               0, sizeof(Data) * qcnt, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_qdata,
                               qdata, sizeof(float) * qcnt * num_dims,
                               cudaMemcpyHostToDevice, stream));
    init_search<<<qcnt, 64, 0, stream>>>
      (d_qdata,
       pq->get_device_ptr(),
       stream_offset, num_dims);
    if (nav_graph) {
      int init_ef = std::min(ef_search, 5);
      int dim = nav_graph->data_len;

      get_entry_kernel(data_type)<<<(qcnt + 1) / 2, 64, 0, stream>>>(
          d_qdata, nav_graph->data_dev, nav_graph->graph_dev, qcnt,
          nav_graph->num_node, dim, nav_graph->max_m, init_ef, nav_graph->start,
          request, thrust::raw_pointer_cast(d_neighbors_id.data()),
          thrust::raw_pointer_cast(d_neighbors_dist.data()));

    } else {

      for (int j = 0; j < qcnt; j++) {
#ifdef CACHE_START
        request[j] = start_pt[j] == -1 ? enter_point : start_pt[j];
#else
        memcpy(buffer + PAGE_SIZE * j, starter, PAGE_SIZE);
        request[j] = enter_point;
#endif
      }
#ifndef CACHE_START
      if (page_src) memset(page_src, 0xff, sizeof(int32_t) * qcnt);
#endif
    }

    state = Q_INIT;
    time_init_issue += elapsed();
  }

  void TaskRunner::finish_query() {
    time_fin_issue -= elapsed();
    CHECK_CUDA(cudaMemcpyAsync(nns, d_nns,
                               qcnt * topk * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(distances, d_distances,
                               qcnt * topk * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(found_cnt, d_found_cnt,
                               qcnt * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    time_res -= elapsed();
    state = Q_RES;
    time_fin_issue += elapsed();
  }

  template <class T>
  void TaskRunner::gpu_search_v1() {
    get_pq_dist_kernel<<<qcnt, tcnt, 0, stream>>>
      (buffer, request,
       thrust::raw_pointer_cast(d_tmp_dist.data()),
       thrust::raw_pointer_cast(d_tmp_id.data()),
       pq->get_device_ptr(),
       nodes_per_page_, node_size_, data_size_,
       stream_offset, max_m0
      );
    update_kernel<T><<<(qcnt + 1) / 2, 64, 0, stream>>>
      (d_qdata,
       buffer, request,
       thrust::raw_pointer_cast(d_tmp_dist.data()),
       thrust::raw_pointer_cast(d_tmp_id.data()),
       num_data, num_dims, max_m0, ef_search,
       topk,
       d_nns,
       d_distances,
       d_found_cnt,
       thrust::raw_pointer_cast(d_acc_visited_cnt.data()),
       thrust::raw_pointer_cast(d_neighbors_id.data()),
       thrust::raw_pointer_cast(d_neighbors_dist.data()),
       nodes_per_page_, node_size_, data_size_,
       thrust::raw_pointer_cast(d_ctx.data()), qcnt
      );
  }

  template <class T> void TaskRunner::gpu_search_v2() {
    uint8_t* buffer_t = buffer;
    int32_t* request_t = request;

    if (union_layout_) {
      CHECK_CUDA(cudaMemcpyAsync(request_dev, request, sizeof(int32_t) * qcnt,
                                 cudaMemcpyDefault, stream));
      CHECK_CUDA(cudaMemcpyAsync(buffer_dev, buffer, PAGE_SIZE * qcnt,
                                 cudaMemcpyDefault, stream));
      CHECK_CUDA(cudaMemcpyAsync(page_src_dev, page_src, sizeof(int32_t) * qcnt,
                                 cudaMemcpyDefault, stream));

      const int warps_per_block = 4;
      const int eblocks = (qcnt + warps_per_block - 1) / warps_per_block;
      union_exact_kernel<T><<<eblocks, warps_per_block * 32, 0, stream>>>(
          d_qdata, buffer_dev, request_dev, d_new_id2page_, d_page_start_,
          gpu_page_cache_, page_src_dev,
          num_dims, data_size_, union_header_bytes_, topk,
          d_nns, d_distances, d_found_cnt, qcnt);

      const size_t shm = (sizeof(int) * 3 + sizeof(float) * 2) *
                         (size_t)(ef_search + union_work_);
      union_merge_kernel<<<qcnt, tcnt, shm, stream>>>(
          buffer_dev, request_dev,
          gpu_page_cache_, page_src_dev,
          pq->device_data.num_chunks, pq->device_data.pq_dists,
          pq->device_data.compressed_data,
          data_size_, union_header_bytes_, 0, stream_offset,
          union_work_, ef_search,
          thrust::raw_pointer_cast(d_neighbors_id.data()),
          thrust::raw_pointer_cast(d_neighbors_dist.data()),
          thrust::raw_pointer_cast(d_ctx.data()));

      union_pick_kernel<<<eblocks, warps_per_block * 32, 0, stream>>>(
          buffer_dev, d_new_id2page_, d_page_start_,
          gpu_page_cache_, page_src_dev,
          request_dev, union_work_, ef_search,
          thrust::raw_pointer_cast(d_neighbors_id.data()),
          thrust::raw_pointer_cast(d_neighbors_dist.data()),
          aligned_ef, thrust::raw_pointer_cast(d_ctx.data()), qcnt,
          true);

      CHECK_CUDA(cudaMemcpyAsync(request, request_dev, sizeof(int32_t) * qcnt,
                                 cudaMemcpyDefault, stream));
      return;
    }

    if (page_expand_mode == ALL_NODES || page_expand_mode == COND_ALL_NODES) {
      CHECK_CUDA(cudaMemcpyAsync(request_dev, request, sizeof(int32_t) * qcnt,
                                 cudaMemcpyDefault, stream));
      CHECK_CUDA(cudaMemcpyAsync(page_src_dev, page_src, sizeof(int32_t) * qcnt,
                                 cudaMemcpyDefault, stream));

      const int n_expand = n_expand_;

      if (!never_stage_ && n_expand * 2 >= nodes_per_page_) {
        CHECK_CUDA(cudaMemcpyAsync(buffer_dev, buffer, PAGE_SIZE * qcnt,
                                   cudaMemcpyDefault, stream));
        buffer_t = buffer_dev;
      }
      exp_sum_ += (unsigned long long)n_expand;
      exp_cnt_++;
      exp_hist_[n_expand < kExpHist ? n_expand : kExpHist - 1]++;
      const int warps_per_block = 4;
      const int eblocks = (qcnt + warps_per_block - 1) / warps_per_block;

      const size_t eshm =
          sizeof(float) * (size_t)warps_per_block * (size_t)nodes_per_page_;
      page_exact_kernel<T><<<eblocks, warps_per_block * 32, eshm, stream>>>(
          d_qdata, buffer_t, request_dev, gpu_page_cache_, page_src_dev,
          num_dims, nodes_per_page_, node_size_, (int)num_data, topk,
          n_expand, top_slots_dev,
          d_nns, d_distances, d_found_cnt, qcnt);

      const int work = n_expand * deg_stride_;
      const size_t shm = (sizeof(int) * 3 + sizeof(float) * 2) *
                         (size_t)(ef_search + work);
      page_merge_kernel<<<qcnt, work, shm, stream>>>(
          buffer_t, request_dev, gpu_page_cache_, page_src_dev,
          pq->device_data.num_chunks, pq->device_data.pq_dists,
          pq->device_data.compressed_data,
          nodes_per_page_, node_size_, data_size_, deg_stride_,
          (int)num_data, stream_offset, n_expand, top_slots_dev,
          page_work_, ef_search, aligned_ef,
          thrust::raw_pointer_cast(d_neighbors_id.data()),
          thrust::raw_pointer_cast(d_neighbors_dist.data()),
          thrust::raw_pointer_cast(d_ctx.data()));

      page_pick_kernel<<<eblocks, warps_per_block * 32, 0, stream>>>(
          request_dev, ef_search, nodes_per_page_, (int)num_data,
          n_expand, top_slots_dev,
          thrust::raw_pointer_cast(d_neighbors_id.data()),
          thrust::raw_pointer_cast(d_neighbors_dist.data()),
          aligned_ef, thrust::raw_pointer_cast(d_ctx.data()), qcnt);

      CHECK_CUDA(cudaMemcpyAsync(request, request_dev, sizeof(int32_t) * qcnt,
                                 cudaMemcpyDefault, stream));
      return;
    }
    const int32_t *page_src_arg = nullptr;
    if (cache_enabled_) {
      CHECK_CUDA(cudaMemcpyAsync(page_src_dev, page_src, sizeof(int32_t) * qcnt,
                                 cudaMemcpyDefault, stream));
      page_src_arg = page_src_dev;
    }
#ifdef COPY_DATA
    CHECK_CUDA(cudaMemcpyAsync(request_dev, request, sizeof(int32_t) * qcnt, cudaMemcpyDefault, stream));
    copy_page<<<qcnt, 32, 0, stream>>>(buffer_dev, buffer, request_dev, node_size_, nodes_per_page_);
    buffer_t = buffer_dev;
    request_t = request_dev;
#endif
    merge_data_kernel<<<qcnt, tcnt,
      ((sizeof(int) * 3 + sizeof(float) * 2) * (ef_search + max_m0)
      ), stream>>>
      (buffer_t, request_t,
       pq->device_data.num_chunks, pq->device_data.pq_dists, pq->device_data.compressed_data,
       nodes_per_page_, node_size_, data_size_,
       stream_offset, max_m0, ef_search,
       thrust::raw_pointer_cast(d_neighbors_id.data()),
       thrust::raw_pointer_cast(d_neighbors_dist.data()),
       thrust::raw_pointer_cast(d_ctx.data()),
       gpu_page_cache_, page_src_arg);

    unify_kernel<T><<<(qcnt + 1 / 2), 64, 0, stream>>>
      (d_qdata, buffer_t, request_t, request_t,
       gpu_page_cache_, page_src_arg,
       num_dims, max_m0, ef_search, topk,
       d_nns, d_distances, d_found_cnt,
       thrust::raw_pointer_cast(d_neighbors_id.data()),
       thrust::raw_pointer_cast(d_neighbors_dist.data()),
       nodes_per_page_, node_size_, data_size_,
       thrust::raw_pointer_cast(d_ctx.data()), qcnt, true
      );

#ifdef COPY_DATA
    CHECK_CUDA(cudaMemcpyAsync(request, request_dev, sizeof(int32_t) * qcnt, cudaMemcpyDefault, stream));
#endif

  }
  void TaskRunner::submit_gpu() {
    time_gpu_issue -= elapsed();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    time_gpu -= elapsed();
#define gpu_search gpu_search_v2

    if (data_type == UINT8) {
      gpu_search<uint8_t>();
    } else if (data_type == FLOAT) {
      gpu_search<float>();
    } else if (data_type == INT8) {
      gpu_search<int8_t>();
    } else {
      ERROR("Invalid Data Type!");
      exit(-1);
    }

#undef gpu_search

    state = Q_GPU;
    time_gpu_issue += elapsed();
  }

  void TaskRunner::submit_ssd() {
    iter_++;
    time_ssd_issue -= elapsed();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    bool finished = true;
    time_ssd -= elapsed();

#ifdef LOAD_PROBE
    std::vector<int> ssd_cnt(sample_ssd);
#endif
    std::vector<std::pair<int, void*>> &pages = pages_;
    pages.clear();
    cache_copies_.clear();
    if (page_src) memset(page_src, 0xff, sizeof(int32_t) * qcnt);
    for (int j = 0; j < qcnt; j++) {
      if (request[j] != -1) {
        if (!(request[j] >= 0 && request[j] < num_data)) {
          fprintf(stderr, "??? %d\n", request[j]);
          throw;
        }
        finished = false;
        int blockid = union_layout_ ? h_new_id2page_[request[j]]
                                    : request[j] / nodes_per_page_;
        int cslot = (page_cache_slot_ && blockid < num_pages_cache_)
                        ? page_cache_slot_[blockid] : -1;
        if (cslot >= 0) {
          if (cslot < num_gpu_pages_cache_) {
            page_src[j] = cslot;
            cache_hits_gpu_++;
          } else {
            cache_copies_.emplace_back(
                page_cache_ + (size_t)(cslot - num_gpu_pages_cache_) * PAGE_SIZE,
                buffer + PAGE_SIZE * j);
            cache_hits_++;
          }
          continue;
        }
        pages.emplace_back(blockid, buffer + PAGE_SIZE * j);
        num_reads++;
#ifdef LOAD_PROBE
        int ssd = blockid % sample_ssd;
        ssd_cnt[ssd]++;
        freq[{round, request[j]}]++;
#endif
      }
    }
    loader->submit_task(pages, cache_copies_, tid, cid);

#ifdef LOAD_PROBE
    std::sort(ssd_cnt.begin(), ssd_cnt.end());
    int sum = std::accumulate(ssd_cnt.begin(), ssd_cnt.end(), 0);
    if (round == ssd_overall.size()) {
      ssd_overall.push_back(std::vector<double>(sample_ssd));
    }
    if (sum != 0) {
      for (int i = 0; i < sample_ssd; i++) {
        ssd_overall[round][i] += 1. * ssd_cnt[i] / sum;
      }
    }
#endif

    if (++round == 6) {
      for (int j = 0; j < qcnt; j++) {
        if (start_pt[j] == -1) start_pt[j] = request[j];
      }
    }
    if (finished) {
      time_ssd += elapsed();
      finish_query();
    } else {
      state = Q_SSD;
    }
    time_ssd_issue += elapsed();
  }

  bool TaskRunner::update_state(int gpu_load_pct) {
    switch(state) {
    case Q_INIT:
    case Q_GPU:
    case Q_RES: {
      auto err = cudaStreamQuery(stream);
      if (err == cudaSuccess) {
        poll_advance_++;
#ifdef PIPELINE_PROBE
        adv_by_iter_[bucket()]++;
#endif
        if (state == Q_INIT) {
          time_gpu += elapsed();

          if (nav_graph) {
            nav_graph->translate(request, qcnt);
            submit_ssd();
          } else {
#ifdef CACHE_START
            submit_ssd();
#else
            submit_gpu();
#endif
          }
        } else if (state == Q_GPU) {
          time_gpu += elapsed();
          submit_ssd();
        } else {
          {
            const double t = elapsed();
            latency += t;
            batch_times_.emplace_back(batch_t0_, t);
          }
          time_res += elapsed();
          time_fin -= elapsed();
          fin_open_ = true;
          state = Q_FIN;
#ifdef PIPELINE_PROBE
          batch_done_.push_back(elapsed());
          batch_qcnt_.push_back(qcnt);
#endif
          return true;
        }
      } else if (err == cudaErrorNotReady) {
        poll_gpu_wait_++;
      } else {
        CHECK_CUDA(err);
      }
      break;
    }
    case Q_SSD: {
      bool ready = loader->poll_task(cid);
      if (ready) {
        poll_advance_++;
#ifdef PIPELINE_PROBE
        adv_by_iter_[bucket()]++;
#endif
        if (page_expand_mode == COND_ALL_NODES && gpu_load_pct >= 0) {
          if (gpu_load_pct < gpu_busy_lo_) {
            n_expand_ = std::min(n_expand_ + 1, expand_cap_);
          } else if (gpu_load_pct > gpu_busy_hi_) {
            n_expand_ = std::max(n_expand_ - 1, 1);
          }
        }
        time_ssd += elapsed();
        submit_gpu();
      } else {
        poll_io_wait_++;
#ifdef PIPELINE_PROBE
        io_wait_by_iter_[bucket()]++;
#endif
      }
      break;
    }
    case Q_FIN: {
      return true;
    }
    }
    return false;
  }

  TaskRunner::TaskRunner(int _tid, int _cid, int _mini_batch, int _num_dims,
                         int _topk, int64_t _num_data, int _max_m0,
                         int _ef_search, int _enter_point, uint8_t *_starter,
                         PQSearch *_pq, int nodes_per_page, int node_size,
                         int data_size, DataType data_type_,
                         std::shared_ptr<IndexLoader> _loader,
                         NavGraph* _nav,
                         PageExpandMode _page_expand_mode,
                         bool union_layout, int union_header_bytes,
                         int max_page_nodes, int max_union,
                         int32_t *d_new_id2page, int32_t *d_page_start,
                         const int32_t *h_new_id2page,
                         const uint8_t *page_cache,
                         const int32_t *page_cache_slot,
                         int64_t num_pages_cache,
                         const uint8_t *gpu_page_cache,
                         int64_t num_gpu_pages_cache,
                         int gpu_busy_lo, int gpu_busy_hi,
                         int expand_max, bool never_stage) {
    gpu_busy_lo_ = gpu_busy_lo;
    gpu_busy_hi_ = gpu_busy_hi;
    expand_max_ = expand_max;
    never_stage_ = never_stage;

    tid = _tid;
    cid = _cid;
    mini_batch = _mini_batch;
    stream_offset = cid * mini_batch;

    num_dims = _num_dims;
    topk = _topk;
    num_data = _num_data;
    max_m0 = _max_m0;
    ef_search = _ef_search;

    union_layout_ = union_layout;
    union_header_bytes_ = union_header_bytes;
    max_page_nodes_ = max_page_nodes;
    max_union_ = max_union;
    d_new_id2page_ = d_new_id2page;
    d_page_start_ = d_page_start;
    h_new_id2page_ = h_new_id2page;
    page_cache_ = page_cache;
    page_cache_slot_ = page_cache_slot;
    num_pages_cache_ = num_pages_cache;
    gpu_page_cache_ = gpu_page_cache;
    num_gpu_pages_cache_ = num_gpu_pages_cache;
    cache_enabled_ = (page_cache != nullptr && num_pages_cache > 0) ||
                     (gpu_page_cache != nullptr && num_gpu_pages_cache > 0);

    union_work_ = (max_union_ + 31) / 32 * 32;
    if (union_work_ > 1024) union_work_ = 1024;
    deg_stride_ = (max_m0 + 31) / 32 * 32;
    page_work_ = nodes_per_page * deg_stride_;
    const bool page_mode = (_page_expand_mode == ALL_NODES ||
                            _page_expand_mode == COND_ALL_NODES);
    if (page_mode && nodes_per_page > 32) {
      ERROR("nodes_per_page({}) exceeds 32; the expansion selection uses a u32 "
            "slot bitmask", nodes_per_page);
      exit(-1);
    }
    if (page_mode && page_work_ > 1024) {
      ERROR("nodes_per_page({}) * warp-aligned max_degree({}) = {} exceeds the "
            "1024-thread block limit; page expansion needs chunking",
            nodes_per_page, deg_stride_, page_work_);
      exit(-1);
    }
    {
      if (page_mode && !union_layout_) {
        aligned_ef = (2 * ef_search + 31) / 32 * 32;
      } else {
        int cand = union_layout_ ? union_work_ : max_m0;
        aligned_ef = (ef_search + cand + 31) / 32 * 32;
      }
    }
    starter = _starter;
    enter_point = _enter_point;

    nodes_per_page_ = nodes_per_page;
    expand_cap_ = (expand_max_ > 0) ? std::min(expand_max_, nodes_per_page_)
                                    : nodes_per_page_;
    if (expand_cap_ < 1) expand_cap_ = 1;
    node_size_ = node_size;
    data_size_ = data_size;
    data_type = data_type_;
    loader = _loader;
    page_expand_mode = _page_expand_mode;

    nav_graph = _nav;
    pq = _pq;

    tcnt = (union_layout_ ? union_work_ : ((max_m0 + 31) / 32 * 32));
    if (tcnt > 1024) tcnt = 1024;

    state = Q_FIN;

    num_reads = 0;
    cache_hits_ = 0;
    cache_hits_gpu_ = 0;
    cache_copies_.reserve(mini_batch);
    pages_.reserve(mini_batch);
    time_cache_copy = 0;
    time_gpu = 0;
    time_ssd = 0;
    time_res = 0;
    time_fin = 0;
    fin_open_ = false;
    latency = 0;
    cnt_query = 0;

    seed = tid * 100000 + cid;

    CHECK_CUDA(cudaStreamCreate(&stream));
#ifdef MEM_PROFILE
    size_t free_mem, tot_mem;
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &tot_mem));
    INFO("Now {:.6f}/{:.6f} B free mem", 1.0 * free_mem, 1.0 * tot_mem);
#endif

    buffer = loader->create_buffer((int64_t)PAGE_SIZE * mini_batch);

    CHECK_CUDA(cudaHostRegister(buffer, sizeof(uint8_t) * PAGE_SIZE * mini_batch, cudaHostRegisterDefault));
#ifdef COPY_DATA
    CHECK_CUDA(cudaMalloc(&buffer_dev, PAGE_SIZE * mini_batch));
    CHECK_CUDA(cudaMalloc(&request_dev, sizeof(int32_t) * mini_batch));
#endif
    if (page_expand_mode == ALL_NODES || page_expand_mode == COND_ALL_NODES) {
      if (buffer_dev == nullptr) {
        CHECK_CUDA(cudaMalloc(&buffer_dev, PAGE_SIZE * mini_batch));
      }
      if (request_dev == nullptr) {
        CHECK_CUDA(cudaMalloc(&request_dev, sizeof(int32_t) * mini_batch));
      }
      CHECK_CUDA(cudaMalloc(&page_request_dev, sizeof(int32_t) * mini_batch));
    }

    CHECK_CUDA(cudaMallocHost(&request, sizeof(int32_t) * mini_batch));
    CHECK_CUDA(cudaMallocHost(&page_src, sizeof(int32_t) * mini_batch));
    memset(page_src, 0xff, sizeof(int32_t) * mini_batch);
    CHECK_CUDA(cudaMalloc(&page_src_dev, sizeof(int32_t) * mini_batch));
    CHECK_CUDA(cudaMalloc(&top_slots_dev,
                          sizeof(int32_t) * mini_batch * nodes_per_page));
    CHECK_CUDA(cudaMalloc(&d_qdata, sizeof(float) * mini_batch * num_dims));
    CHECK_CUDA(cudaMalloc(&d_nns, sizeof(int) * mini_batch * topk));
    CHECK_CUDA(cudaMalloc(&d_distances, sizeof(float) * mini_batch * topk));
    CHECK_CUDA(cudaMalloc(&d_found_cnt, sizeof(int) * mini_batch));
    d_tmp_dist.resize((size_t)mini_batch * max_m0);
    d_tmp_id.resize((size_t)mini_batch * max_m0);
    d_acc_visited_cnt.resize(mini_batch, 0);
    d_neighbors_id.resize(aligned_ef * mini_batch);
    d_neighbors_dist.resize(aligned_ef * mini_batch);
    d_ctx.resize(mini_batch, (Data){0, 0, 0});
#ifdef MEM_PROFILE
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &tot_mem));
    INFO("Now {:.6f}/{:.6f} B free mem", 1.0 * free_mem, 1.0 * tot_mem);
#endif
  }
}
