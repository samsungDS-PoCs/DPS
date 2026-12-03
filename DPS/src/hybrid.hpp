#pragma once
#include <cstdio>
#include <string>
#include <vector>

#include "layout.hpp"
#include "common.hpp"
#include "pq_search.hpp"
#include "nav_graph.hpp"
#include "io/interface.hpp"

namespace gustann {
  struct HybridExecutorConfig {
    int mini_batch;
    int thread_cnt;
    int ctx_per_thread;
    enum {
      SPDK,
      MEMORY,
    } use_backend;
    PageExpandMode page_expand_mode = TARGET_ONLY;
    int gpu_busy_pct = 33;
    int gpu_busy_pct_high = 33;
    BusyMode busy_mode = BUSY_DIRECT;
    int expand_max = 0;
    bool never_stage = false;
    std::vector<std::string> ssd_lists;
    std::string partition_file;
    double gpu_cache_percent = 0.0;
    double cache_percent = 0.0;
  };
  class HybridExecutor {
  public:
    HybridExecutor(const Layout &layout, const DataType &data_type, const std::string &fpath, const HybridExecutorConfig& config);
    void search(const float *qdata, const int num_queries, const int topk,
                const int ef_search, int *nns, float *distances, int *found_cnt,
                PQSearch *pq = nullptr, NavGraph *nav = nullptr);
  private:
    void build_page_cache(const HybridExecutorConfig &config,
                          const std::string &fpath, FILE *index_fp);
    Layout layout_;
    DataType data_type_;

    uint8_t* starter_;

    std::shared_ptr<IndexLoader> loader_;

    int mini_batch_;
    int thread_cnt_;
    int ctx_per_thread_;
    PageExpandMode page_expand_mode_;
    int gpu_busy_lo_ = 33;
    int gpu_busy_hi_ = 32;
    BusyMode busy_mode_ = BUSY_DIRECT;
    int expand_max_ = 0;
    bool never_stage_ = false;

    int32_t *d_new_id2page_ = nullptr;
    int32_t *d_page_start_  = nullptr;
    std::vector<int32_t> h_new_id2page_;

    uint8_t              *d_page_cache_ = nullptr;
    std::vector<uint8_t>  page_cache_;
    std::vector<int32_t>  page_cache_slot_;
    int64_t               num_gpu_cached_pages_ = 0;
    int64_t               num_cached_pages_ = 0;
  };
}
