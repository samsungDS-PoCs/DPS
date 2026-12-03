#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <memory>
#include <utility>
#include <assert.h>
#include <omp.h>
#include <cstring>
#include <algorithm>
#include <float.h>
#include <chrono>
#include <unordered_map>
#include <mutex>
#include <queue>
#include <type_traits>
#include <stdexcept>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "aux_utils.h"
#include "partition_and_pq.h"
#include "math_utils.h"

#define BLOCK_SIZE 5000000

struct my_timer {
    std::chrono::time_point<std::chrono::high_resolution_clock> begin_time_;
    std::chrono::time_point<std::chrono::high_resolution_clock> end_time_;

    my_timer() {
        begin_time_ = std::chrono::high_resolution_clock::now();
    }

    void reset() {
        begin_time_ = std::chrono::high_resolution_clock::now();
    }

    void timing( const std::string &message) {
        end_time_ = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::seconds>( end_time_ - begin_time_);
        std::cout << message << " in " << duration.count() << "s" << std::endl;
    }
};

struct edge {
    unsigned u_;
    unsigned v_;
    float w_;

    edge() : u_(0), v_(0), w_(0.0f) {}
    edge( unsigned u, unsigned v, float w) :
          u_(u), v_(v), w_(w) {}

    bool operator < ( const edge &other) const {
        if( w_ != other.w_) {
            return w_ > other.w_;
        }
        if( u_ != other.u_) {
            return u_ < other.u_;
        }
        return v_ < other.v_;
    }
};

struct MappedGraph {
    static constexpr size_t kIndexHeader = 24;
    static constexpr size_t kWeightHeader = 20;
    MappedGraph() = default;
    MappedGraph( const MappedGraph &) = delete;
    MappedGraph &operator=( const MappedGraph &) = delete;

    const uint8_t *idx = nullptr;
    const uint8_t *wgt = nullptr;
    size_t idx_len = 0, wgt_len = 0;
    std::vector<uint64_t> off;

    static const uint8_t *map_file( const std::string &path, size_t &len) {
        int fd = ::open( path.c_str(), O_RDONLY);
        if( fd < 0) {
            perror( path.c_str());
            exit( -1);
        }
        struct stat st;
        if( fstat( fd, &st) != 0) {
            perror( path.c_str());
            exit( -1);
        }
        len = (size_t) st.st_size;
        void *p = mmap( nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        ::close( fd);
        if( p == MAP_FAILED) {
            perror( ("mmap " + path).c_str());
            exit( -1);
        }
        return (const uint8_t *) p;
    }

    void open( const std::string &index_path, const std::string &weight_path,
               unsigned npts) {
        idx = map_file( index_path, idx_len);
        wgt = map_file( weight_path, wgt_len);
        madvise( (void *) idx, idx_len, MADV_SEQUENTIAL);
        madvise( (void *) wgt, wgt_len, MADV_SEQUENTIAL);
        off.resize( (size_t) npts + 1);
        uint64_t o = 0;
        for( unsigned i = 0; i < npts; i++) {
            if( kIndexHeader + o + 4 > idx_len || kWeightHeader + o + 4 > wgt_len) {
                std::cerr << "graph files end before node " << i << std::endl;
                exit( -1);
            }
            const uint32_t d = *(const uint32_t *) (idx + kIndexHeader + o);
            const uint32_t dw = *(const uint32_t *) (wgt + kWeightHeader + o);
            if( d != dw) {
                std::cerr << "node " << i << ": degree " << d << " in the index but "
                          << dw << " in the weights file" << std::endl;
                exit( -1);
            }
            off[i] = o;
            o += 4 + 4ull * d;
        }
        off[npts] = o;
        if( kIndexHeader + o > idx_len || kWeightHeader + o > wgt_len) {
            std::cerr << "graph files are shorter than their degree lists" << std::endl;
            exit( -1);
        }
        madvise( (void *) idx, idx_len, MADV_RANDOM);
        madvise( (void *) wgt, wgt_len, MADV_RANDOM);
    }

    unsigned degree( unsigned i) const {
        return *(const uint32_t *) (idx + kIndexHeader + off[i]);
    }
    const unsigned *nbrs( unsigned i) const {
        return (const unsigned *) (idx + kIndexHeader + off[i] + 4);
    }
    const float *weights( unsigned i) const {
        return (const float *) (wgt + kWeightHeader + off[i] + 4);
    }
    uint64_t num_edges() const { return off.empty() ? 0 : off.back() / 4 - (off.size() - 1); }

    ~MappedGraph() {
        if( idx) munmap( (void *) idx, idx_len);
        if( wgt) munmap( (void *) wgt, wgt_len);
    }
};

class cluster {

public:

    cluster( std::vector<unsigned> &points, unsigned *id_in_cluster) {
        size_ = points.size();
        ori_ids_.resize( size_);
        undir_graph_.resize( size_);
        undir_weight_.resize( size_);
        #pragma omp parallel for
        for( unsigned i = 0; i < size_; i++) {
            ori_ids_[i] = points[i];
            id_in_cluster[points[i]] = i;
        }
    }

    void get_direct_graph( const MappedGraph &g,
                           uint32_t *labels, unsigned *id_in_cluster) {
        #pragma omp parallel for
        for( unsigned i = 0; i < size_; i++) {
            unsigned ori_id = ori_ids_[i];
            const unsigned degree = g.degree( ori_id);
            const unsigned *nbrs = g.nbrs( ori_id);
            const float *w = g.weights( ori_id);
            for( unsigned j = 0; j < degree; j++) {
                unsigned nbr = nbrs[j];
                if( labels[nbr] != labels[ori_id]) {
                    continue;
                }
                unsigned local_id = id_in_cluster[nbr];
                undir_graph_[i].push_back( local_id);
                undir_weight_[i].push_back( w[j]);
            }
        }
    }

    void release_graph() {
        std::vector<std::vector<unsigned>>().swap( undir_graph_);
        std::vector<std::vector<float>>().swap( undir_weight_);
    }

    void trans2undirect() {

        std::vector<std::vector<unsigned>> in_graph( size_);
        std::vector<std::vector<float>> in_weight( size_);
        std::vector<std::mutex> mtxs( size_);
        #pragma omp parallel for
        for( unsigned i = 0; i < size_; i++) {
            unsigned degree = undir_graph_[i].size();
            for( unsigned j = 0; j < degree; j++) {
                unsigned nbr = undir_graph_[i][j];
                std::lock_guard<std::mutex> lock( mtxs[nbr]);
                in_graph[nbr].push_back( i);
                in_weight[nbr].push_back( undir_weight_[i][j]);
            }
        }

        #pragma omp parallel for
        for( unsigned i = 0; i < size_; i++) {
            unsigned degree = in_graph[i].size();
            std::vector<unsigned> append_nbrs;
            std::vector<float> append_weights;
            append_nbrs.reserve( degree);
            append_weights.reserve( degree);
            for( unsigned j = 0; j < degree; j++) {
                unsigned nbr = in_graph[i][j];
                auto iter = std::find(undir_graph_[i].begin(), undir_graph_[i].end(), nbr);
                if( iter == undir_graph_[i].end()) {
                    append_nbrs.push_back( nbr);
                    append_weights.push_back( in_weight[i][j]);
                }
                else {
                    undir_weight_[i][iter-undir_graph_[i].begin()] += in_weight[i][j];
                }
            }
            undir_graph_[i].insert( undir_graph_[i].end(),
                                    std::make_move_iterator( append_nbrs.begin()),
                                    std::make_move_iterator( append_nbrs.end()));
            undir_weight_[i].insert( undir_weight_[i].end(),
                                     std::make_move_iterator( append_weights.begin()),
                                     std::make_move_iterator( append_weights.end()));
        }
    }

    void push_nbrs( unsigned id, unsigned slot, std::vector<bool> &vis,
                    std::unordered_map<unsigned, float> &map,
                    std::unordered_map<unsigned, uint32_t> &near) {
        unsigned degree = undir_graph_[id].size();
        for( unsigned j = 0; j < degree; j++) {
            unsigned nbr = undir_graph_[id][j];
            if( vis[nbr]) {
                continue;
            }
            auto iter = map.find( nbr);
            if( iter == map.end()) {
                map[nbr] = undir_weight_[id][j];
            }
            else {
                iter->second += undir_weight_[id][j];
            }
            near[nbr] |= (1u << slot);
        }
    }

    float cohesion( uint32_t near, const uint32_t *page_adj, unsigned npage,
                    float gamma) const {
        uint32_t reach = near;
        uint32_t m = near;
        while( m) {
            unsigned y = __builtin_ctz( m);
            m &= m - 1;
            reach |= page_adj[y];
        }
        unsigned n_near = __builtin_popcount( reach);
        if( n_near > npage) {
            n_near = npage;
        }
        if( npage <= 2) {
            return 1.0f;
        }
        const unsigned eff = (n_near > 2) ? (n_near - 2) : 0;
        const unsigned denom = npage - 2;
        return (eff + gamma * (denom - eff)) / (float) denom;
    }

    bool find_next( unsigned &id, std::unordered_map<unsigned, float> &map,
                    const std::unordered_map<unsigned, uint32_t> &near,
                    const uint32_t *page_adj, unsigned npage, float gamma) {
        float benefit = -1.0f;
        float raw_of_best = 0.0f;
        float top_raw = -1.0f;
        unsigned top_raw_id = 0;
        bool found = false;
        for( auto &pair : map) {
            float raw = pair.second;
            float score = raw;
            if( gamma < 1.0f) {
                auto it = near.find( pair.first);
                uint32_t nm = (it == near.end()) ? 0u : it->second;
                score *= cohesion( nm, page_adj, npage, gamma);
            }
            if( raw > top_raw) {
                top_raw = raw;
                top_raw_id = pair.first;
            }
            if( score > benefit) {
                id = pair.first;
                benefit = score;
                raw_of_best = raw;
                found = true;
            }
        }
        if( found) {
            coh_selections_++;
            if( raw_of_best <= 0.0f) {
                zero_weight_picks_++;
            }
            if( gamma < 1.0f && id != top_raw_id) {
                coh_flips_++;
                if( top_raw > 0.0f) {
                    raw_sacrifice_ += (top_raw - raw_of_best) / top_raw;
                }
            }
            map.erase( id);
        }
        return found;
    }

    bool extend_boundary( unsigned page_id, std::vector<bool> &vis,
                          std::unordered_map<unsigned, float> &map) {
        bool added = false;
        for( unsigned &x : p2id_[page_id]) {
            unsigned dx = undir_graph_[x].size();
            for( unsigned a = 0; a < dx; a++) {
                unsigned y = undir_graph_[x][a];
                float wxy = undir_weight_[x][a];
                unsigned dy = undir_graph_[y].size();
                for( unsigned b = 0; b < dy; b++) {
                    unsigned v = undir_graph_[y][b];
                    if( vis[v]) {
                        continue;
                    }
                    float wyv = undir_weight_[y][b];
                    float w = (wxy < wyv) ? wxy : wyv;
                    auto it = map.find( v);
                    if( it == map.end()) {
                        map[v] = w;
                        added = true;
                    }
                    else if( it->second < w) {
                        it->second = w;
                    }
                }
            }
        }
        return added;
    }

    void greedy_layout( unsigned page_capacity, bool post=false,
                        float gamma = 1.0f, bool fill_fallback = false) {
        if( post) {
            gamma = 1.0f;
        }
        unfull_pages_ = 0;
        unfull_slots_ = 0;
        fallback_hits_ = 0;
        zero_weight_picks_ = 0;
        coh_selections_ = 0;
        coh_flips_ = 0;
        raw_sacrifice_ = 0.0;
        if( page_capacity > 32) {
            std::cerr << "greedy_layout: page_capacity " << page_capacity
                      << " exceeds 32; the page-slot bitmask does not fit"
                      << std::endl;
            exit( -1);
        }
        unsigned num_pages = size_ / page_capacity + (size_ % page_capacity != 0);
        id2p_.resize( size_);
        p2id_.resize( num_pages);
        for( auto &page : p2id_) {
            page.reserve( page_capacity);
        }
        unsigned num_edge = 0;
        for( unsigned i = 0; i < size_; i++) {
            num_edge += undir_graph_[i].size();
        }
        num_edge /= 2;
        std::vector<edge> all_edges;
        all_edges.reserve( num_edge);
        for( unsigned i = 0; i < size_; i++) {
            unsigned degree = undir_graph_[i].size();
            for( unsigned j = 0; j < degree; j++) {
                unsigned nbr = undir_graph_[i][j];
                if( nbr < i) {
                    continue;
                }
                all_edges.emplace_back( i, nbr, undir_weight_[i][j]);
            }
        }
        std::sort( all_edges.begin(), all_edges.end());

        std::vector<bool> vis( size_, false);
        unsigned page_id = 0;
        unsigned cur_capacity = page_capacity;
        unsigned unfull_cnt = 0;
        unsigned added_cnt = 0;
        for( unsigned edge_id = 0; page_id < num_pages && edge_id < num_edge;) {
            edge cur_edge = all_edges[edge_id];
            unsigned u = cur_edge.u_;
            unsigned v = cur_edge.v_;
            if( cur_capacity == page_capacity) {
                if( vis[u] || vis[v]) {
                    edge_id++;
                    continue;
                }
                id2p_[u] = page_id;
                id2p_[v] = page_id;
                p2id_[page_id].push_back(u);
                p2id_[page_id].push_back(v);
                vis[u] = true;
                vis[v] = true;
                cur_capacity -= 2;
                added_cnt += 2;
                continue;
            }
            if( cur_capacity == 0) {
                cur_capacity = page_capacity;
                page_id++;
                continue;
            }

            std::unordered_map<unsigned, float> id2benefit;
            std::unordered_map<unsigned, uint32_t> id2near;
            uint32_t page_adj[32] = {0};
            page_adj[0] = 2u;
            page_adj[1] = 1u;
            unsigned npage = p2id_[page_id].size();
            for( unsigned s = 0; s < npage; s++) {
                push_nbrs( p2id_[page_id][s], s, vis, id2benefit, id2near);
            }
            while( cur_capacity > 0) {
                unsigned target_id;
                if( !find_next( target_id, id2benefit, id2near, page_adj, npage,
                                gamma)) {
                    if( !fill_fallback ||
                        !extend_boundary( page_id, vis, id2benefit)) {
                        break;
                    }
                    fallback_hits_++;
                    if( !find_next( target_id, id2benefit, id2near, page_adj, npage,
                                    gamma)) {
                        break;
                    }
                }
                unsigned slot = npage;
                uint32_t am = 0u;
                auto itn = id2near.find( target_id);
                if( itn != id2near.end()) {
                    am = itn->second;
                    id2near.erase( itn);
                }
                page_adj[slot] = am;
                uint32_t m = am;
                while( m) {
                    unsigned y = __builtin_ctz( m);
                    m &= m - 1;
                    page_adj[y] |= (1u << slot);
                }
                id2p_[target_id] = page_id;
                p2id_[page_id].push_back(target_id);
                vis[target_id] = true;
                cur_capacity--;
                added_cnt++;
                npage++;
                push_nbrs( target_id, slot, vis, id2benefit, id2near);
            }
            if( cur_capacity > 0) {
                unfull_cnt++;
                unfull_slots_ += cur_capacity;
            }
            page_id++;
            cur_capacity = page_capacity;
        }
        unfull_pages_ = unfull_cnt;
        tmp_cnt_ = size_ - added_cnt;
        for( auto &page : p2id_) {
            if( page.size() < page_capacity) {
                tmp_cnt_ += page.size();
            }
        }

        if( !post) {
            get_unassigned( vis, page_capacity);
        }
        else {
            unsigned pid = 0;
            for( unsigned i = 0; i < size_; i++) {
                if( !vis[i]) {
                    while( p2id_[pid].size() == page_capacity) {
                        pid++;
                    }
                    p2id_[pid].push_back( i);
                }
            }
        }
    }

    void get_unassigned( std::vector<bool> &vis, unsigned page_capacity) {
        unassigned_.reserve( tmp_cnt_);
        for( unsigned i = 0; i < size_; i++) {
            if( !vis[i] || p2id_[id2p_[i]].size() < page_capacity) {
                unassigned_.push_back( ori_ids_[i]);
            }
        }
        assert( unassigned_.size() == tmp_cnt_);
    }

    unsigned size_;
    std::vector<unsigned> ori_ids_;
    std::vector<std::vector<unsigned>> undir_graph_;
    std::vector<std::vector<float>> undir_weight_;
    std::vector<unsigned> id2p_;
    std::vector<std::vector<unsigned>> p2id_;
    unsigned tmp_cnt_;
    unsigned unfull_pages_ = 0;
    unsigned unfull_slots_ = 0;
    unsigned fallback_hits_ = 0;
    unsigned long long zero_weight_picks_ = 0;
    unsigned long long coh_selections_ = 0;
    unsigned long long coh_flips_ = 0;
    double raw_sacrifice_ = 0.0;
    std::vector<unsigned> unassigned_;
};

class mincut {

public:

    void load_meta_data( std::string &disk_path) {
        std::ifstream meta_reader( disk_path, std::ios::binary);
        int meta_n, meta_dim;
        std::vector<uint64_t> meta_data;
        meta_reader.read((char*) &meta_n, sizeof(int));
        meta_reader.read((char*) &meta_dim, sizeof(int));
        meta_data.resize( meta_n);
        meta_reader.read((char*) meta_data.data(), meta_n * sizeof(uint64_t));
        this->npts_ = (unsigned) meta_data[0];
        this->page_capacity_ = (unsigned) meta_data[4];
        this->n_pages_ = (unsigned) DIV_ROUND_UP( this->npts_, this->page_capacity_);
        std::cout << "npts: " << this->npts_ << ", #nodes per page: "
        << this->page_capacity_ << ", #pages: " << this->n_pages_ << std::endl;
        meta_reader.close();
    }

    void load_index_graph( std::string &index_path) {
        my_timer timer;
        const std::string weight_path = index_path + ".weights";
        {
            std::ifstream weight_reader( weight_path, std::ios::binary);
            std::ifstream index_reader( index_path, std::ios::binary);
            float max_weight = 0;
            uint64_t npts = 0, num_edges = 0;
            unsigned max_degree = 0;
            weight_reader.read((char*) &max_weight, sizeof(float));
            weight_reader.read((char*) &num_edges, sizeof(uint64_t));
            weight_reader.read((char*) &npts, sizeof(uint64_t));
            index_reader.seekg( sizeof(uint64_t), std::ios::beg);
            index_reader.read((char*) &max_degree, sizeof(unsigned));
            std::cout << "read " << npts << " vetices, "
                      << num_edges << " edges, with max weight: "
                      << max_weight << ", max degree: "
                      << max_degree << std::endl;
        }
        this->graph_.open( index_path, weight_path, this->npts_);
        std::cout << "graph mapped: " << this->graph_.num_edges() << " edges, "
                  << "offset table " << (this->graph_.off.size() * sizeof(uint64_t)) / (1 << 20)
                  << " MB resident; neighbour lists and weights stay in page cache"
                  << std::endl;
        timer.timing("Load index graph");
    }

    template<typename T>
    float *load_base_as_float( const std::string &base_path, size_t dim) {
        std::ifstream base_reader( base_path, std::ios::binary);
        if( !base_reader) {
            throw std::runtime_error("cannot open base file: " + base_path);
        }
        base_reader.seekg( 2 * sizeof(int), std::ios::beg);
        uint64_t npts = this->npts_;
        float *base_vectors = new float [npts * dim];
        if( std::is_same<T, float>::value) {
            base_reader.read((char*) base_vectors, npts * dim * sizeof(float));
            if( !base_reader) {
                throw std::runtime_error("failed to read base vectors (float)");
            }
            return base_vectors;
        }
        const uint64_t block_rows = 1000000;
        std::vector<T> block( block_rows * dim);
        for( uint64_t start = 0; start < npts; start += block_rows) {
            uint64_t rows = std::min<uint64_t>( block_rows, npts - start);
            base_reader.read((char*) block.data(), rows * dim * sizeof(T));
            if( !base_reader) {
                delete [] base_vectors;
                throw std::runtime_error("failed to read base vectors block");
            }
            #pragma omp parallel for schedule(static)
            for( int64_t r = 0; r < (int64_t) rows; r++) {
                float *dst = base_vectors + (start + r) * dim;
                const T *src = block.data() + (uint64_t) r * dim;
                for( size_t d = 0; d < dim; d++) dst[d] = (float) src[d];
            }
        }
        return base_vectors;
    }

    template<typename T>
    void assign_labels_streamed( const std::string &base_path, size_t dim,
                                 const float *centroids, size_t n_clusters,
                                 uint32_t *labels) {
        std::ifstream base_reader( base_path, std::ios::binary);
        if( !base_reader) {
            throw std::runtime_error("cannot open base file: " + base_path);
        }
        int32_t file_npts = 0, file_dim = 0;
        base_reader.read( (char *) &file_npts, sizeof(int32_t));
        base_reader.read( (char *) &file_dim, sizeof(int32_t));
        if( !base_reader || (uint64_t) (uint32_t) file_npts != (uint64_t) this->npts_ ||
            (size_t) file_dim != dim) {
            throw std::runtime_error("base file header (" + std::to_string(file_npts) +
                                     " x " + std::to_string(file_dim) +
                                     ") does not match the index (" +
                                     std::to_string(this->npts_) + " x " +
                                     std::to_string(dim) + ")");
        }
        const uint64_t npts = this->npts_;
        const uint64_t block_rows = 1 << 20;
        std::vector<T> raw( std::is_same<T, float>::value ? 0 : block_rows * dim);
        std::vector<float> rows_f( block_rows * dim);
        uint64_t next_log = npts / 10;
        for( uint64_t start = 0; start < npts; start += block_rows) {
            const uint64_t rows = std::min<uint64_t>( block_rows, npts - start);
            if( std::is_same<T, float>::value) {
                base_reader.read( (char *) rows_f.data(), rows * dim * sizeof(float));
            } else {
                base_reader.read( (char *) raw.data(), rows * dim * sizeof(T));
                #pragma omp parallel for schedule(static)
                for( int64_t r = 0; r < (int64_t) rows; r++) {
                    float *dst = rows_f.data() + (uint64_t) r * dim;
                    const T *src = raw.data() + (uint64_t) r * dim;
                    for( size_t d = 0; d < dim; d++) dst[d] = (float) src[d];
                }
            }
            if( !base_reader) {
                throw std::runtime_error("failed to read base vectors at row " +
                                         std::to_string(start));
            }
            math_utils::compute_closest_centers( rows_f.data(), rows, dim,
                                                 const_cast<float *>( centroids),
                                                 n_clusters, 1, labels + start);
            if( start + rows >= next_log) {
                std::cout << "labels: " << (start + rows) << " / " << npts << std::endl;
                next_log += npts / 10;
            }
        }
    }

    void my_kmeans( std::string &base_path, uint32_t *labels,
                    size_t n_clusters, const std::string &data_type,
                    size_t max_k_means_reps = 12) {
        my_timer timer;
        size_t train_dim;
        size_t train_size;
        float *train_data;
        double p_val = ((double) 25600UL / (double) this->npts_);
        if( data_type == "float") {
            gen_random_slice<float>(base_path, p_val, train_data, train_size, train_dim);
        } else if( data_type == "uint8") {
            gen_random_slice<uint8_t>(base_path, p_val, train_data, train_size, train_dim);
        } else if( data_type == "int8") {
            gen_random_slice<int8_t>(base_path, p_val, train_data, train_size, train_dim);
        } else {
            throw std::runtime_error("unsupported data_type: " + data_type);
        }
        float *centroids = new float[n_clusters * train_dim];
        kmeans::kmeanspp_selecting_pivots(train_data, train_size, train_dim,
                                          centroids, n_clusters);
        kmeans::run_lloyds(train_data, train_size, train_dim, centroids,
                           n_clusters, max_k_means_reps, NULL, NULL);
        delete [] train_data;
        timer.timing("Cluster");

        timer.reset();
        if( data_type == "float") {
            assign_labels_streamed<float>( base_path, train_dim, centroids, n_clusters, labels);
        } else if( data_type == "uint8") {
            assign_labels_streamed<uint8_t>( base_path, train_dim, centroids, n_clusters, labels);
        } else if( data_type == "int8") {
            assign_labels_streamed<int8_t>( base_path, train_dim, centroids, n_clusters, labels);
        } else {
            throw std::runtime_error("unsupported data_type: " + data_type);
        }
        delete [] centroids;
        timer.timing("Load base vectors + get labels (streamed)");
    }

    void merge_unassigned( cluster **clusters, unsigned n_cluster,
                           std::vector<unsigned> &ivf, uint32_t *labels) {
        unsigned cnt = 0;
        for( unsigned i = 0; i < n_cluster; i++) {
            cnt += clusters[i]->tmp_cnt_;
        }
        std::cout << cnt << std::endl;
        ivf.reserve( cnt);
        for( unsigned i = 0; i < n_cluster; i++) {
            ivf.insert( ivf.end(),
                        std::make_move_iterator( clusters[i]->unassigned_.begin()),
                        std::make_move_iterator( clusters[i]->unassigned_.end()));
        }
        #pragma omp parallel for
        for( unsigned i = 0; i < cnt; i++) {
            labels[ivf[i]] = n_cluster;
        }
    }

    void concat_one_cluster( cluster *cur_cluster, unsigned &page_id, bool post=false) {
        unsigned theta = post ? 1 : this->page_capacity_;
        std::vector<std::vector<unsigned>> &cur_p2id = cur_cluster->p2id_;
        std::vector<unsigned> &cur_ori_ids = cur_cluster->ori_ids_;
        for( auto &page : cur_p2id) {
            if( page.size() >= theta) {
                for( auto &local_id : page) {
                    this->p2id_[page_id].push_back( cur_ori_ids[local_id]);
                }
                page_id++;
            }
        }
    }

    void concatenate_pages( cluster **clusters, cluster *post_cluster, unsigned n_cluster) {
        this->p2id_.resize( this->n_pages_);
        unsigned page_id = 0;
        for( unsigned i = 0; i < n_cluster; i++) {
            concat_one_cluster( clusters[i], page_id);
        }
        concat_one_cluster( post_cluster, page_id, true);
        std::cout << page_id << std::endl;
        assert( page_id == this->n_pages_);
        this->id2p_.resize( this->npts_);
        #pragma omp parallel for
        for( unsigned i = 0; i < this->n_pages_; i++) {
            for( auto &cur_id : this->p2id_[i]) {
                this->id2p_[cur_id] = i;
            }
        }
    }

    void partition( std::string &base_path, size_t n_clusters,
                    const std::string &data_type = "float",
                    float gamma = 1.0f, bool fill_fallback = false,
                    const std::string &label_cache = "") {
        uint32_t *labels;
        labels = new uint32_t [this->npts_];
        bool loaded = false;
        if( !label_cache.empty()) {
            std::ifstream in( label_cache, std::ios::binary);
            if( in.good()) {
                uint64_t n = 0, k = 0;
                in.read( (char *) &n, sizeof( n));
                in.read( (char *) &k, sizeof( k));
                if( in.good() && n == (uint64_t) this->npts_ &&
                    k == (uint64_t) n_clusters) {
                    in.read( (char *) labels, sizeof( uint32_t) * this->npts_);
                    loaded = in.good();
                }
                if( !loaded) {
                    std::cout << "kmeans label cache does not match this index,"
                                 " reclustering" << std::endl;
                }
            }
        }
        if( loaded) {
            std::cout << "reusing kmeans labels from " << label_cache << std::endl;
        }
        else {
            my_kmeans( base_path, labels, n_clusters, data_type);
            if( !label_cache.empty()) {
                std::ofstream out( label_cache, std::ios::binary);
                uint64_t n = this->npts_, k = n_clusters;
                out.write( (char *) &n, sizeof( n));
                out.write( (char *) &k, sizeof( k));
                out.write( (char *) labels, sizeof( uint32_t) * this->npts_);
                std::cout << "saved kmeans labels to " << label_cache << std::endl;
            }
        }

        my_timer timer;
        std::vector<std::vector<unsigned>> cluster_ivf( n_clusters);
        std::vector<std::mutex> cluster_locks( n_clusters);
        #pragma omp parallel for
        for( unsigned i = 0; i < this->npts_; i++) {
            uint32_t cluster_id = labels[i];
            std::lock_guard<std::mutex> lock(cluster_locks[cluster_id]);
            cluster_ivf[cluster_id].push_back( i);
        }
        #pragma omp parallel for
        for( unsigned i = 0; i < n_clusters; i++) {
            std::sort( cluster_ivf[i].begin(), cluster_ivf[i].end());
        }
        timer.timing("Get cluster ivf");

        timer.reset();
        cluster **clusters = new cluster *[n_clusters];
        unsigned *id_in_cluster = new unsigned [this->npts_];
        int layout_threads = std::min( omp_get_max_threads(), 32);
        if( const char *env = std::getenv( "MARGO_LAYOUT_THREADS")) {
            layout_threads = std::max( 1, std::atoi( env));
        }
        std::cout << "layout: " << layout_threads << " clusters in flight"
                  << " (MARGO_LAYOUT_THREADS to change)" << std::endl;
        std::vector<unsigned> order( n_clusters);
        for( unsigned i = 0; i < n_clusters; i++) order[i] = i;
        std::stable_sort( order.begin(), order.end(), [&]( unsigned a, unsigned b) {
            return cluster_ivf[a].size() > cluster_ivf[b].size();
        });
        const int saved_levels = omp_get_max_active_levels();
        omp_set_max_active_levels( 1);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(layout_threads)
        for( unsigned k = 0; k < n_clusters; k++) {
            const unsigned i = order[k];
            cluster *cur_cluster = new cluster( cluster_ivf[i], id_in_cluster);
            std::vector<unsigned>().swap( cluster_ivf[i]);
            cur_cluster->get_direct_graph( this->graph_, labels, id_in_cluster);
            cur_cluster->trans2undirect();
            cur_cluster->greedy_layout( this->page_capacity_, false, gamma,
                                        fill_fallback);
            cur_cluster->release_graph();
            clusters[i] = cur_cluster;
        }
        omp_set_max_active_levels( saved_levels);
        {
            unsigned long long up = 0, us = 0, fb = 0;
            for( unsigned i = 0; i < n_clusters; i++) {
                up += clusters[i]->unfull_pages_;
                us += clusters[i]->unfull_slots_;
                fb += clusters[i]->fallback_hits_;
            }
            std::cout << "greedy layout: " << up << " unfull pages, " << us
                      << " empty slots (filled arbitrarily by the post pass), "
                      << fb << " two-hop boundary extensions" << std::endl;
            unsigned long long sel = 0, flip = 0;
            double sac = 0.0;
            for( unsigned i = 0; i < n_clusters; i++) {
                sel += clusters[i]->coh_selections_;
                flip += clusters[i]->coh_flips_;
                sac += clusters[i]->raw_sacrifice_;
            }
            unsigned long long zw = 0;
            for( unsigned i = 0; i < n_clusters; i++) {
                zw += clusters[i]->zero_weight_picks_;
            }
            std::cout << "zero-weight picks: " << zw
                      << "  (the reference build corrupts a page slot on each of these)"
                      << std::endl;
            std::cout << "cohesion: " << flip << " / " << sel << " selections overrode"
                      << " plain MARGO (" << (sel ? 100.0 * flip / sel : 0.0) << "%)";
            if( flip) {
                std::cout << ", mean MARGO weight given up on those: "
                          << (100.0 * sac / flip) << "%";
            }
            std::cout << std::endl;
        }
        timer.timing("Init clusters");

        timer.reset();
        std::vector<unsigned> tmp_ivf;
        merge_unassigned( clusters, n_clusters, tmp_ivf, labels);
        cluster *post_process = new cluster( tmp_ivf, id_in_cluster);
        post_process->get_direct_graph( this->graph_, labels, id_in_cluster);
        post_process->trans2undirect();
        post_process->greedy_layout( this->page_capacity_, true, gamma,
                                     fill_fallback);
        post_process->release_graph();
        timer.timing("Postprocess");
        std::cout << post_process->tmp_cnt_ << std::endl;

        timer.reset();
        concatenate_pages( clusters, post_process, n_clusters);
        timer.timing("Concatenate pages");

        delete post_process;

        #pragma omp parallel for
        for( unsigned i = 0; i < n_clusters; i++) {
            delete clusters[i];
        }
        delete [] clusters;
        delete [] id_in_cluster;
        delete [] labels;

    }

    void trans_and_trunc( unsigned trunc_size) {
        my_timer timer;

        this->undir_graph_.resize( this->npts_);
        this->undir_weight_.resize( this->npts_);
        std::vector<std::vector<unsigned>> append_graph( this->npts_);
        std::vector<std::vector<float>> append_weight( this->npts_);
        std::vector<std::mutex> mtxs( this->npts_);
        #pragma omp parallel for
        for( unsigned i = 0; i < this->npts_; i++) {
            unsigned degree = this->index_graph_[i].size();
            for( unsigned j = 0; j < degree; j++) {
                unsigned nbr = this->index_graph_[i][j];
                auto iter = std::find( this->index_graph_[nbr].begin(),
                                       this->index_graph_[nbr].end(),
                                       i);
                float cur_w = this->index_weight_[i][j];
                if( iter != this->index_graph_[nbr].end()) {
                    cur_w += this->index_weight_[nbr][iter-this->index_graph_[nbr].begin()];
                }
                else {
                    std::lock_guard<std::mutex> lock( mtxs[nbr]);
                    append_graph[nbr].push_back(i);
                    append_weight[nbr].push_back(cur_w);
                }
                std::lock_guard<std::mutex> lock( mtxs[i]);
                this->undir_graph_[i].push_back( nbr);
                this->undir_weight_[i].push_back( cur_w);
            }
        }
        #pragma omp parallel for
        for( unsigned i = 0; i < this->npts_; i++) {
            this->undir_graph_[i].insert( this->undir_graph_[i].end(),
                                          std::make_move_iterator( append_graph[i].begin()),
                                          std::make_move_iterator( append_graph[i].end()));
            this->undir_weight_[i].insert( this->undir_weight_[i].end(),
                                           std::make_move_iterator( append_weight[i].begin()),
                                           std::make_move_iterator( append_weight[i].end()));
        }
        timer.timing("Generate undirected graph");

        timer.reset();
        #pragma omp parallel for
        for( unsigned i = 0; i < this->npts_; i++) {
            unsigned degree = this->undir_graph_[i].size();
            std::priority_queue<std::pair<float, unsigned>,
                                std::vector<std::pair<float, unsigned>>,
                                std::greater<std::pair<float, unsigned>>> pq;
            for( unsigned j = 0; j < degree; j++) {
                float cur_w = this->undir_weight_[i][j];
                unsigned nbr = this->undir_graph_[i][j];
                if( pq.size() < trunc_size) {
                    pq.push( std::make_pair( cur_w, nbr));
                }
                else if( pq.top().first < cur_w) {
                    pq.pop();
                    pq.push( std::make_pair( cur_w, nbr));
                }
            }
            this->undir_graph_[i].clear();
            this->undir_weight_[i].clear();
            this->undir_graph_[i].reserve( pq.size());
            this->undir_weight_[i].reserve( pq.size());
            while( !pq.empty()) {
                this->undir_graph_[i].push_back( pq.top().second);
                this->undir_weight_[i].push_back( pq.top().first);
                pq.pop();
            }
        }
        timer.timing("Truncate graph");
    }

    float get_one_tightness( unsigned i, unsigned page_id, unsigned exclude) {
        float tight = 0.0f;
        for( unsigned &pt_id : this->p2id_[page_id]) {
            if( pt_id == exclude) {
                continue;
            }
            auto iter = std::find( this->undir_graph_[i].begin(),
                                   this->undir_graph_[i].end(),
                                   pt_id);
            if( iter != this->undir_graph_[i].end()) {
                tight += this->undir_weight_[i][iter-this->undir_graph_[i].begin()];
            }
        }
        return tight;
    }

    void get_all_tightness() {
        my_timer timer;
        this->tightness_.resize( this->npts_, 0.0f);
        #pragma omp parallel for
        for( unsigned i = 0; i < this->npts_; i++) {
            this->tightness_[i] = get_one_tightness( i, this->id2p_[i], i);
        }
        timer.timing("Get all tightness");
    }

    void calc_obj() {
        float obj = 0.0f;
        for( unsigned i = 0; i < this->npts_; i++) {
            obj += this->tightness_[i];
        }
        std::cout << "Obj value: " << obj << std::endl;
    }

    void run_iteration() {
        unsigned trunc_size = 0;
        for( unsigned i = 0; i < this->npts_; i++) {
            if( trunc_size < this->undir_graph_[i].size()) {
                trunc_size = this->undir_graph_[i].size();
            }
        }
        std::cout << trunc_size << std::endl;
        std::vector<float> all_profits( trunc_size);
        std::vector<unsigned> all_targets( trunc_size);
        std::vector<float> all_tights_i( trunc_size);
        std::vector<float> all_tights_targets( trunc_size);
        unsigned cnt = 0;
        for( unsigned i = 0; i < this->npts_; i++) {
            unsigned degree = this->undir_graph_[i].size();
            #pragma omp parallel for
            for( unsigned j = 0; j < degree; j++) {
                unsigned nbr = this->undir_graph_[i][j];
                unsigned pid_i = this->id2p_[i];
                unsigned pid_nbr = this->id2p_[nbr];
                if( pid_i == pid_nbr) {
                    all_profits[j] = 0.0f;
                    continue;
                }
                float tight = get_one_tightness( i, pid_nbr, nbr)
                            + this->undir_weight_[i][j];
                unsigned target_id;
                float max_profit = 0.0f, new_tight_i, new_tight_target;
                for( unsigned &pt_id : this->p2id_[pid_nbr]) {
                    if( pt_id == nbr) {
                        continue;
                    }
                    float benefit_i = tight;
                    auto iter_i = std::find( this->undir_graph_[i].begin(),
                                             this->undir_graph_[i].end(),
                                             pt_id);
                    if( iter_i != this->undir_graph_[i].end()) {
                        benefit_i -= this->undir_weight_[i][iter_i-this->undir_graph_[i].begin()];
                    }
                    float benefit_target = get_one_tightness( pt_id, pid_i, i);
                    float profit = benefit_i + benefit_target
                                 - this->tightness_[i] - this->tightness_[pt_id];
                    if( profit > max_profit) {
                        max_profit = profit;
                        target_id = pt_id;
                        new_tight_i = benefit_i;
                        new_tight_target = benefit_target;
                    }
                }
                if( max_profit < 0.1f) {
                    all_profits[j] = 0.0f;
                }
                else {
                    all_profits[j] = max_profit;
                    all_targets[j] = target_id;
                    all_tights_i[j] = new_tight_i;
                    all_tights_targets[j] = new_tight_target;
                }
            }
            float change_profit = 0.0f;
            unsigned change_id;
            float tight_i, tight_change;
            for( unsigned j = 0; j < degree; j++) {
                if( change_profit < all_profits[j]) {
                    change_profit = all_profits[j];
                    change_id = all_targets[j];
                    tight_i = all_tights_i[j];
                    tight_change = all_tights_targets[j];
                }
            }
            if( change_profit > 0.1f) {
                unsigned pid_i = this->id2p_[i];
                unsigned pid_change = this->id2p_[change_id];
                std::swap( this->id2p_[i], this->id2p_[change_id]);
                auto iter_i = std::find( this->p2id_[pid_i].begin(),
                                         this->p2id_[pid_i].end(),
                                         i);
                assert( iter_i != this->p2id_[pid_i].end());
                auto iter_change = std::find( this->p2id_[pid_change].begin(),
                                              this->p2id_[pid_change].end(),
                                              change_id);
                assert( iter_change != this->p2id_[change_id].end());
                this->p2id_[pid_i][iter_i-this->p2id_[pid_i].begin()] = change_id;
                this->p2id_[pid_change][iter_change-this->p2id_[pid_change].begin()] = i;
                this->tightness_[i] = tight_i;
                this->tightness_[change_id] = tight_change;
                cnt++;
            }
        }
        std::cout << cnt << std::endl;
    }

    void optimize( unsigned num_iteration = 4) {
        calc_obj();
        for( unsigned i = 0; i < num_iteration; i++) {
            run_iteration();
            calc_obj();
        }
    }

    void save_partition( std::string &file) {
        std::ofstream partition_writer( file, std::ios::binary);
        uint64_t u64_capacity = this->page_capacity_;
        uint64_t u64_npage = this->n_pages_;
        uint64_t u64_npts = this->npts_;
        partition_writer.write((char*) &u64_capacity, sizeof(uint64_t));
        partition_writer.write((char*) &u64_npage, sizeof(uint64_t));
        partition_writer.write((char*) &u64_npts, sizeof(uint64_t));
        for( unsigned i = 0; i< this->n_pages_; i++) {
            unsigned s = this->p2id_[i].size();
            if( s != this->page_capacity_) {
                std::cout << i << " " << s << std::endl;
            }
            partition_writer.write((char*) &s, sizeof(unsigned));
            partition_writer.write((char*) this->p2id_[i].data(), s * sizeof(unsigned));
        }
        partition_writer.write((char*) this->id2p_.data(), this->npts_ * sizeof(unsigned));
    }

    unsigned npts_;
    unsigned page_capacity_;
    unsigned n_pages_;
    MappedGraph graph_;
    std::vector<std::vector<unsigned>> index_graph_;
    std::vector<std::vector<float>> index_weight_;
    std::vector<std::vector<unsigned>> undir_graph_;
    std::vector<std::vector<float>> undir_weight_;
    std::vector<unsigned> id2p_;
    std::vector<std::vector<unsigned>> p2id_;
    std::vector<float> tightness_;
};
