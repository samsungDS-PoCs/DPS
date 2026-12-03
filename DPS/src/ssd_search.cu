#include <iostream>
#include <fstream>
#include <cassert>
#include <sstream>
#include <algorithm>
#include <numeric>

#include "common.hpp"
#include "common_cuda.cuh"
#include "hybrid.hpp"
#include "ssd_search.hpp"

#include "nav_graph.hpp"

void init_opt();

namespace gustann {

  GustANN::GustANN(DataType data_type) {
    data_type_ = data_type;
  }

#define READ_U64(stream, val) stream.read((char *)&val, sizeof(uint64_t))
#define READ_U32(stream, val) stream.read((char *)&val, sizeof(uint32_t))
#define READ_UNSIGNED(stream, val) stream.read((char *)&val, sizeof(unsigned))
  void GustANN::parse_diskann_metadata(const std::string& fpath) {
    std::ifstream input(fpath, std::ios::binary);
    if (!input.is_open()) {
      ERROR("Failed to open file {}", fpath);
      exit(-1);
    }

    INFO("load DiskANN index from {}", fpath);

    DEBUG("read meta values");

    // from: https://github.com/microsoft/DiskANN/blob/main/src/pq_flash_index.cpp#L1043

    uint32_t nr, nc;
    READ_U32(input, nr);
    READ_U32(input, nc);

    uint64_t disk_nnodes;
    uint64_t disk_ndims;
    READ_U64(input, disk_nnodes);
    READ_U64(input, disk_ndims);

    layout_.num_data = disk_nnodes;
    layout_.num_dims = disk_ndims;
    uint64_t _disk_bytes_per_point = layout_.num_dims * get_data_size();

    uint64_t medoid_id_on_file;
    uint64_t _max_node_len, _nnodes_per_sector;
    READ_U64(input, medoid_id_on_file);
    layout_.enter_point = medoid_id_on_file;

    READ_U64(input, _max_node_len);
    READ_U64(input, _nnodes_per_sector);
    layout_.max_m0 = ((_max_node_len - _disk_bytes_per_point) / sizeof(uint32_t)) - 1;

    size_t _num_frozen_points, _reorder_data_exists;
    READ_U64(input, _num_frozen_points);
    uint64_t file_frozen_id;
    READ_U64(input, file_frozen_id);

    READ_U64(input, _reorder_data_exists);

    INFO("meta values loaded, num_data: {}, num_dims: {}, max_m0: {}, enter_point: {}",
         layout_.num_data, layout_.num_dims, layout_.max_m0, layout_.enter_point);

    layout_.node_size = _max_node_len;
    layout_.data_size = _disk_bytes_per_point;

    if (_nnodes_per_sector == 0) {
      layout_.union_layout = true;
      layout_.nodes_per_page = 0;
      layout_.num_pages = 0;
      INFO("UNION layout detected: node fixed-stride disabled; page map from "
           "_partition.bin. node size (max_node_len): {}, data size: {}",
           layout_.node_size, layout_.data_size);
    } else {
      layout_.nodes_per_page = _nnodes_per_sector;
      layout_.num_pages =
          (layout_.num_data + layout_.nodes_per_page - 1) / layout_.nodes_per_page;
      INFO("node size: {}, data size: {}, nodes_per_page: {}, tot_pages: {}",
           layout_.node_size, layout_.data_size, layout_.nodes_per_page,
           layout_.num_pages);
    }
  }

  void GustANN::init_gustann_internal(const GustANNConfig &config) {
    parse_diskann_metadata(config.index_file);
    INFO("PQ {}, NAV {}", config.pq_file_prefix, config.nav_graph_prefix);
    if (!config.pq_file_prefix.empty()) {
      pq_ = new PQSearch();
      std::string pq_pivots_file = config.pq_file_prefix + "_pivots.bin";
      std::string pq_compressed_file = config.pq_file_prefix + "_compressed.bin";
      pq_->read_data(pq_pivots_file, pq_compressed_file);
    } else {
      ERROR("PQ file not set!");
      throw;
    }

    if (!config.nav_graph_prefix.empty()) {
      nav_ = new NavGraph();
      std::string nav_index_file = config.nav_graph_prefix + "/" + "nav_index";
      std::string nav_data_file = config.nav_graph_prefix + "/" + "nav_index.data";
      std::string nav_map_file = config.nav_graph_prefix + "/" + "map.txt";
      nav_->init(nav_index_file, nav_data_file, nav_map_file, get_data_size());
    } else {
      INFO("Not using Nav Graph!");
    }
  }

  void GustANN::init_hybrid(const GustANNConfig &gustann_config,
                            const HybridExecutorConfig &hybrid_config) {
    init_gustann_internal(gustann_config);
    search_type = HYBRID;

    executor_.hybrid = new HybridExecutor(layout_, data_type_, gustann_config.index_file, hybrid_config);

    DEBUG("Initialization finished");
  }

  void GustANN::search(const float *qdata, const int num_queries_,
                       const int topk, const int ef_search, int *nns,
                       float *distances, int *found_cnt) {

    if (search_type == HYBRID) {
      executor_.hybrid->search(qdata, num_queries_, topk, ef_search, nns,
                               distances, found_cnt, pq_, nav_);
      return;
    }

    ERROR("UnInited!");
    throw;
  }

}
