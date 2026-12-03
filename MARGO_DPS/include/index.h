// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <atomic>
#include <cassert>
#include <map>
#include <shared_mutex>
#include <sstream>
#include <stack>
#include <string>
#include "tsl/robin_set.h"
#include "tsl/robin_map.h"
#include "tsl/sparse_map.h"

#include "boost_dynamic_bitset_fwd.h"
#include "distance.h"
#include "locking.h"
#include "natural_number_map.h"
#include "natural_number_set.h"
#include "neighbor.h"
#include "parameters.h"
#include "utils.h"
#include "concurrent_queue.h"
#include "windows_customizations.h"

#define GRAPH_SLACK_FACTOR 1.3
#define OVERHEAD_FACTOR 1.1
#define EXPAND_IF_FULL 0

namespace diskann {
  inline double estimate_ram_usage(_u64 size, _u32 dim, _u32 datasize,
                                   _u32 degree) {
    double size_of_data = ((double) size) * ROUND_UP(dim, 8) * datasize;
    double size_of_graph =
        ((double) size) * degree * sizeof(unsigned) * GRAPH_SLACK_FACTOR;
    double size_of_locks = ((double) size) * sizeof(non_recursive_mutex);
    double size_of_outer_vector = ((double) size) * sizeof(ptrdiff_t);

    return OVERHEAD_FACTOR * (size_of_data + size_of_graph + size_of_locks +
                              size_of_outer_vector);
  }

  template<typename T>
  struct InMemQueryScratch {
    std::vector<Neighbor> *   _pool = nullptr;
    tsl::robin_set<unsigned> *_visited = nullptr;
    std::vector<unsigned> *   _des = nullptr;
    std::vector<Neighbor> *   _best_l_nodes = nullptr;
    tsl::robin_set<unsigned> *_inserted_into_pool_rs = nullptr;
    boost::dynamic_bitset<> * _inserted_into_pool_bs = nullptr;

    T *       aligned_query = nullptr;
    uint32_t *indices = nullptr;
    float *   interim_dists = nullptr;

    uint32_t search_l;
    uint32_t indexing_l;
    uint32_t r;

    InMemQueryScratch();
    void setup(uint32_t search_l, uint32_t indexing_l, uint32_t r, size_t dim);
    void clear();
    void resize_for_query(uint32_t new_search_l);
    void destroy();

    std::vector<Neighbor> &pool() {
      return *_pool;
    }
    std::vector<unsigned> &des() {
      return *_des;
    }
    tsl::robin_set<unsigned> &visited() {
      return *_visited;
    }
    std::vector<Neighbor> &best_l_nodes() {
      return *_best_l_nodes;
    }
    tsl::robin_set<unsigned> &inserted_into_pool_rs() {
      return *_inserted_into_pool_rs;
    }
    boost::dynamic_bitset<> &inserted_into_pool_bs() {
      return *_inserted_into_pool_bs;
    }
  };

  struct consolidation_report {
    enum status_code {
      SUCCESS = 0,
      FAIL = 1,
      LOCK_FAIL = 2,
      INCONSISTENT_COUNT_ERROR = 3
    };
    status_code _status;
    size_t      _active_points, _max_points, _empty_slots, _slots_released,
        _delete_set_size;
    double _time;

    consolidation_report(status_code status, size_t active_points,
                         size_t max_points, size_t empty_slots,
                         size_t slots_released, size_t delete_set_size,
                         double time_secs)
        : _status(status), _active_points(active_points),
          _max_points(max_points), _empty_slots(empty_slots),
          _slots_released(slots_released), _delete_set_size(delete_set_size),
          _time(time_secs) {
    }
  };

  template<typename T, typename TagT = uint32_t>
  class Index {
   public:
    DISKANN_DLLEXPORT Index(Metric m, const size_t dim,
                            const size_t max_points = 1,
                            const bool   dynamic_index = false,
                            const bool   enable_tags = false,
                            const bool   support_eager_delete = false,
                            const bool   concurrent_consolidate = false);

    DISKANN_DLLEXPORT Index(Metric m, const size_t dim, const size_t max_points,
                            const bool        dynamic_index,
                            const Parameters &indexParameters,
                            const Parameters &searchParameters,
                            const bool        enable_tags = false,
                            const bool        support_eager_delete = false,
                            const bool        concurrent_consolidate = false);

    DISKANN_DLLEXPORT ~Index();

    DISKANN_DLLEXPORT void save(const char *filename,
                                bool        compact_before_save = false);

    DISKANN_DLLEXPORT void load(const char *index_file, uint32_t num_threads,
                                uint32_t search_l);

    DISKANN_DLLEXPORT size_t get_num_points();
    DISKANN_DLLEXPORT size_t get_max_points();

    DISKANN_DLLEXPORT void build(
        const char *filename, const size_t num_points_to_load,
        Parameters &             parameters,
        const std::vector<TagT> &tags = std::vector<TagT>());

    DISKANN_DLLEXPORT void build(const char * filename,
                                 const size_t num_points_to_load,
                                 Parameters & parameters,
                                 const char * tag_filename);

    DISKANN_DLLEXPORT void build(const T *data, const size_t num_points_to_load,
                                 Parameters &             parameters,
                                 const std::vector<TagT> &tags);

    DISKANN_DLLEXPORT void set_start_point(T *data);
    DISKANN_DLLEXPORT void set_start_point_at_random(T radius);

    DISKANN_DLLEXPORT void optimize_index_layout();

    DISKANN_DLLEXPORT void search_with_optimized_layout(const T *query,
                                                        size_t K, size_t L,
                                                        unsigned *indices);

    template<typename IDType>
    DISKANN_DLLEXPORT std::pair<uint32_t, uint32_t> search(
        const T *query, const size_t K, const unsigned L, IDType *indices,
        float *distances = nullptr);

    DISKANN_DLLEXPORT size_t search_with_tags(const T *query, const uint64_t K,
                                              const unsigned L, TagT *tags,
                                              float *           distances,
                                              _u32 *            return_indices,
                                              std::vector<T *> &res_vectors);

    DISKANN_DLLEXPORT void bfs_with_tags(const T* query,
                                    const double range,
                                    std::vector<MemNavNeighbor> &nbrs);

    DISKANN_DLLEXPORT int insert_point(const T *point, const TagT tag);

    DISKANN_DLLEXPORT int enable_delete();

    DISKANN_DLLEXPORT int lazy_delete(const TagT &tag);

    DISKANN_DLLEXPORT void lazy_delete(const std::vector<TagT> &tags,
                                       std::vector<TagT> &      failed_tags);

    DISKANN_DLLEXPORT consolidation_report
    consolidate_deletes(const Parameters &parameters);

    DISKANN_DLLEXPORT int eager_delete(const TagT        tag,
                                       const Parameters &parameters,
                                       int               delete_mode = 1);

    DISKANN_DLLEXPORT void prune_all_nbrs(const Parameters &parameters);

    DISKANN_DLLEXPORT bool is_index_saved();

    DISKANN_DLLEXPORT void reposition_frozen_point_to_end();
    DISKANN_DLLEXPORT void reposition_point(unsigned old_location,
                                            unsigned new_location);

    DISKANN_DLLEXPORT void get_active_tags(tsl::robin_set<TagT> &active_tags);

    DISKANN_DLLEXPORT int get_vector_by_tag(TagT &tag, T *vec);

    DISKANN_DLLEXPORT void print_status() const;

    DISKANN_DLLEXPORT static const int METADATA_ROWS = 5;

    Index(const Index<T, TagT> &) = delete;
    Index<T, TagT> &operator=(const Index<T, TagT> &) = delete;

    void build_with_data_populated(Parameters &             parameters,
                                   const std::vector<TagT> &tags);

    int generate_frozen_point();

    unsigned calculate_entry_point();

    void update_in_graph();

    template<typename IDType>
    std::pair<uint32_t, uint32_t> search_impl(const T *query, const size_t K,
                                              const unsigned L, IDType *indices,
                                              float *               distances,
                                              InMemQueryScratch<T> &scratch);

    std::pair<uint32_t, uint32_t> iterate_to_fixed_point(
        const T *node_coords, const unsigned Lindex,
        const std::vector<unsigned> &init_ids,
        std::vector<Neighbor> &      expanded_nodes_info,
        tsl::robin_set<unsigned> &   expanded_nodes_ids,
        std::vector<Neighbor> &best_L_nodes, std::vector<unsigned> &des,
        tsl::robin_set<unsigned> &inserted_into_pool_rs,
        boost::dynamic_bitset<> &inserted_into_pool_bs, bool ret_frozen = true,
        bool search_invocation = false);

    void get_expanded_nodes(const size_t node, const unsigned Lindex,
                            std::vector<unsigned>     init_ids,
                            std::vector<Neighbor> &   expanded_nodes_info,
                            tsl::robin_set<unsigned> &expanded_nodes_ids,
                            std::vector<unsigned> &   des,
                            std::vector<Neighbor> &   best_L_nodes,
                            tsl::robin_set<unsigned> &inserted_into_pool_rs,
                            boost::dynamic_bitset<> & inserted_into_pool_bs);

    void get_expanded_nodes(const size_t node_id, const unsigned Lindex,
                            std::vector<unsigned>     init_ids,
                            std::vector<Neighbor> &   expanded_nodes_info,
                            tsl::robin_set<unsigned> &expanded_nodes_ids);

    void prune_neighbors(const unsigned location, std::vector<Neighbor> &pool,
                         std::vector<unsigned> &pruned_list);

    void prune_neighbors(const unsigned location, std::vector<Neighbor> &pool,
                         const _u32 range, const _u32 max_candidate_size,
                         const float alpha, std::vector<unsigned> &pruned_list);

    void occlude_list(std::vector<Neighbor> &pool, const float alpha,
                      const unsigned degree, const unsigned maxc,
                      std::vector<Neighbor> &result);

    void batch_inter_insert(unsigned                     n,
                            const std::vector<unsigned> &pruned_list,
                            const _u32                   range,
                            std::vector<unsigned> &      need_to_sync);

    void batch_inter_insert(unsigned                     n,
                            const std::vector<unsigned> &pruned_list,
                            std::vector<unsigned> &      need_to_sync);

    void inter_insert(unsigned n, std::vector<unsigned> &pruned_list,
                      const _u32 range, bool update_in_graph);

    void inter_insert(unsigned n, std::vector<unsigned> &pruned_list,
                      bool update_in_graph);

    void link(Parameters &parameters);

    int    reserve_location();
    size_t release_location(int location);
    size_t release_locations(tsl::robin_set<unsigned> &locations);

    void resize(size_t new_max_points);

    DISKANN_DLLEXPORT void compact_data();
    DISKANN_DLLEXPORT void compact_frozen_point();

    void process_delete(const tsl::robin_set<unsigned> &old_delete_set,
                        size_t i, const unsigned &range, const unsigned &maxc,
                        const float &alpha);

    void initialize_query_scratch(uint32_t num_threads, uint32_t search_l,
                                  uint32_t indexing_l, uint32_t r, size_t dim);

    DISKANN_DLLEXPORT _u64   save_graph(std::string filename);
    DISKANN_DLLEXPORT _u64   save_data(std::string filename);
    DISKANN_DLLEXPORT _u64   save_tags(std::string filename);
    DISKANN_DLLEXPORT _u64   save_delete_list(const std::string &filename);
    DISKANN_DLLEXPORT size_t load_graph(const std::string filename,
                                        size_t            expected_num_points);
    DISKANN_DLLEXPORT size_t load_data(std::string filename0);
    DISKANN_DLLEXPORT size_t load_tags(const std::string tag_file_name);
    DISKANN_DLLEXPORT size_t load_delete_set(const std::string &filename);

    Metric       _dist_metric = diskann::L2;
    Distance<T> *_distance = nullptr;

    T *   _data = nullptr;
    char *_opt_graph;

    std::vector<std::vector<unsigned>> _final_graph;
    std::vector<std::vector<unsigned>> _in_graph;

    size_t _dim = 0;
    size_t _aligned_dim = 0;
    size_t _nd = 0;
    size_t _max_points = 0;
    size_t _num_frozen_pts = 0;
    size_t _max_range_of_loaded_graph = 0;
    size_t _node_size;
    size_t _data_len;
    size_t _neighbor_len;

    unsigned _max_observed_degree = 0;
    unsigned _start = 0;

    bool _has_built = false;
    bool _saturate_graph = false;
    bool _save_as_one_file = false;
    bool _dynamic_index = false;
    bool _enable_tags = false;
    bool _normalize_vecs = false;

    uint32_t _indexingQueueSize;
    uint32_t _indexingRange;
    uint32_t _indexingMaxC;
    float    _indexingAlpha;
    uint32_t _search_queue_size;

    ConcurrentQueue<InMemQueryScratch<T>> _query_scratch;

    tsl::sparse_map<TagT, unsigned>    _tag_to_location;
    natural_number_map<unsigned, TagT> _location_to_tag;

    tsl::robin_set<unsigned>     _delete_set;
    natural_number_set<unsigned> _empty_slots;

    bool _support_eager_delete =
        false;

    bool _eager_done = false;
    bool _lazy_done = false;
    bool _data_compacted = true;
    bool _is_saved = false;
    bool _conc_consolidate = false;

    std::vector<non_recursive_mutex>
                                     _locks;
    std::vector<non_recursive_mutex> _locks_in;

    std::shared_timed_mutex
        _update_lock;
    std::shared_timed_mutex
        _consolidate_lock;
    std::shared_timed_mutex
        _tag_lock;
    std::shared_timed_mutex
        _delete_lock;

    static const float INDEX_GROWTH_FACTOR;
  };
}
