#pragma once

#include <cstdint>
#include <vector>

#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/random.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

#include "common.hpp"
#include "common_cuda.cuh"
#include "io/interface.hpp"

#include "nav_graph.hpp"
#include "impl/hyd.cuh"

namespace gustann {

  class TaskRunner {

  public:
    void init_query(const float* qdata, int _qcnt, int* _nns, float* _dis, int *_found_cnt, int *_start_pt);
    void finish_query();
    void submit_gpu();
    void submit_ssd();
    bool update_state(int gpu_load_pct);

    TaskRunner(int _tid, int _cid, int _mini_batch, int _num_dims, int _topk,
               int64_t _num_data, int _max_m0, int _ef_search, int _enter_point,
               uint8_t *_starter, PQSearch *_pq, int nodes_per_page,
               int node_size, int data_size, DataType data_type,
               std::shared_ptr<IndexLoader> _loader, NavGraph *_nav,
               PageExpandMode _page_expand_mode,
               bool union_layout = false, int union_header_bytes = 12,
               int max_page_nodes = 0, int max_union = 0,
               int32_t *d_new_id2page = nullptr, int32_t *d_page_start = nullptr,
               const int32_t *h_new_id2page = nullptr,
               const uint8_t *page_cache = nullptr,
               const int32_t *page_cache_slot = nullptr,
               int64_t num_pages_cache = 0,
               const uint8_t *gpu_page_cache = nullptr,
               int64_t num_gpu_pages_cache = 0,
               int gpu_busy_lo = 33, int gpu_busy_hi = 32,
               int expand_max = 0, bool never_stage = false);

  public:
    double time_gpu;
    double time_ssd;
    double latency;
    double batch_t0_ = 0;
    std::vector<std::pair<double, double>> batch_times_;
    int cnt_query;
    int num_reads = 0;
    long long cache_hits_ = 0;
    long long cache_hits_gpu_ = 0;
    double time_cache_copy = 0;
    double time_res = 0;
    double time_fin = 0;
    bool fin_open_ = false;
    void close_open_intervals() {
      if (fin_open_) {
        time_fin += elapsed();
        fin_open_ = false;
      }
    }
    void open_idle() {
      if (!fin_open_) {
        time_fin -= elapsed();
        fin_open_ = true;
      }
    }
    double time_init_issue;
    double time_gpu_issue;
    double time_ssd_issue;
    double time_fin_issue;

    unsigned long long poll_io_wait_ = 0;
    unsigned long long poll_gpu_wait_ = 0;
    unsigned long long poll_advance_ = 0;

    int n_expand_ = 1;
    unsigned long long exp_sum_ = 0, exp_cnt_ = 0;
    static constexpr int kExpHist = 33;
    unsigned long long exp_hist_[kExpHist] = {};
    int expand_max_ = 0;
    int expand_cap_ = 1;
    bool never_stage_ = false;
    std::vector<double> batch_done_;
    std::vector<int> batch_qcnt_;
    bool in_gpu_stage() const {
      return state == Q_INIT || state == Q_GPU || state == Q_RES;
    }
    bool in_io_stage() const { return state == Q_SSD; }
    const char *state_name() const {
      switch (state) {
      case Q_INIT: return "Q_INIT";
      case Q_GPU:  return "Q_GPU";
      case Q_SSD:  return "Q_SSD";
      case Q_RES:  return "Q_RES";
      case Q_FIN:  return "Q_FIN";
      }
      return "?";
    }
    int ctx_id() const { return cid; }
    int query_count() const { return qcnt; }
    int iter_ = 0;
    int iter() const { return iter_; }
    static constexpr int kIterBuckets = 256;
    unsigned long long io_wait_by_iter_[kIterBuckets] = {};
    unsigned long long adv_by_iter_[kIterBuckets] = {};
    int bucket() const {
      return iter_ < kIterBuckets ? iter_ : kIterBuckets - 1;
    }

  private:
    float* d_qdata;
    int* d_nns;
    float* d_distances;
    int* d_found_cnt;
    uint8_t* buffer_dev = nullptr;
    int32_t* request_dev = nullptr;
    int32_t* page_request_dev = nullptr;
    int32_t* page_src_dev = nullptr;

    thrust::device_vector<float> d_tmp_dist;
    thrust::device_vector<int> d_tmp_id;
    thrust::device_vector<int64_t> d_acc_visited_cnt;
    thrust::device_vector<uint32_t> d_neighbors_id;
    thrust::device_vector<float> d_neighbors_dist;
    thrust::device_vector<Data> d_ctx;
    std::vector<CopyRequest> cache_copies_;
    std::vector<IoRequest> pages_;

    DataType data_type;

    uint8_t* buffer;
    int32_t* request;
    int32_t* page_src = nullptr;
    bool cache_enabled_ = false;

    cudaStream_t stream;
    double t0;

    int mini_batch, num_dims, topk, max_m0, ef_search, aligned_ef;
    int enter_point;

    int qcnt;
    int nodes_per_page_, node_size_, data_size_;
    bool union_layout_ = false;
    int union_header_bytes_ = 12;
    int max_page_nodes_ = 0;
    int max_union_ = 0;
    int union_work_ = 0;
    int deg_stride_ = 0;
    int page_work_ = 0;
    int gpu_busy_lo_ = 33;
    int gpu_busy_hi_ = 32;
    int32_t *top_slots_dev = nullptr;
    int32_t *d_new_id2page_ = nullptr;
    int32_t *d_page_start_ = nullptr;
    const int32_t *h_new_id2page_ = nullptr;
    const uint8_t *page_cache_ = nullptr;
    const uint8_t *gpu_page_cache_ = nullptr;
    const int32_t *page_cache_slot_ = nullptr;
    int64_t num_pages_cache_ = 0;
    int64_t num_gpu_pages_cache_ = 0;
    int stream_offset;
    int cid;
    int tid;
    int *nns;
    float *distances;
    int *found_cnt;
    int tcnt;
    int64_t num_data;
    PQSearch* pq;
    PageExpandMode page_expand_mode;
    std::shared_ptr<IndexLoader> loader;

    enum {
      Q_INIT,
      Q_GPU,
      Q_SSD,
      Q_RES,
      Q_FIN,
    } state;
    uint8_t *starter;
    unsigned int seed;
    int round;

    int* start_pt;
    NavGraph* nav_graph;

    uint8_t* test_pool;
#ifdef LOAD_PROBE
    std::vector<std::vector<double>> ssd_overall;
    static constexpr int sample_ssd = 6;
    std::map<std::pair<int, int>, int> freq;
#endif
    template <class T> void gpu_search_v1();
    template <class T> void gpu_search_v2();

  };
}
