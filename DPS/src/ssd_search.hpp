#pragma once
#include "pq_search.hpp"
#include "common.hpp"
#include "layout.hpp"
#include "hybrid.hpp"

namespace gustann {

  class GustANNConfig {
  public:
    std::string index_file;
    std::string pq_file_prefix;
    std::string nav_graph_prefix;
    std::string partition_file;
    double cache_percent = 0.0;
    double gpu_cache_percent = 0.0;
  };

  class GustANN {
    Layout layout_;

    uint64_t page_size_;

    DataType data_type_;

    union {
      HybridExecutor* hybrid;
    } executor_;

    PQSearch *pq_ = nullptr;
    NavGraph *nav_ = nullptr;

    enum SearchType {
      UNINITED,
      HYBRID
    } search_type = UNINITED;

    size_t get_data_size() const {
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch"
      switch (data_type_) {
      case FLOAT: return sizeof(float);
      case UINT8: return sizeof(uint8_t);
      case INT8: return sizeof(int8_t);
      }
      return 0;
#pragma GCC diagnostic pop
    }
    void parse_diskann_metadata(const std::string &fpath);

    void init_gustann_internal(const GustANNConfig& config);
  public:
    GustANN(DataType = FLOAT);
    void init_hybrid(const GustANNConfig& gustann_config, const HybridExecutorConfig& hybrid_config);

    void search(const float *qdata, const int num_queries, const int topk,
                const int ef_search, int *nns, float *distances,
                int *found_cnt);

    ~GustANN() {
      if (pq_)
        delete pq_;
      if (nav_)
        delete nav_;
      if (search_type == HYBRID) {
        if (executor_.hybrid) delete executor_.hybrid;
      }
    }
  };
}
