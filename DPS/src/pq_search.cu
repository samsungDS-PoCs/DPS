#include "pq_search.hpp"
#include <fstream>

#include "common.hpp"
#include "common_cuda.cuh"

namespace gustann {
  template <class T>
  static void read_bin(std::string file, int &npts, int &ndim, size_t offset,
                       T *&data);

  void PQSearch::read_data(std::string table_file, std::string vec_file) {
    DEBUG("Reading Compressed data");
    read_bin(vec_file, host_data.num_pts, host_data.num_chunks, 0,
            host_data.compressed_data);

    size_t* basic_offsets;
    int nr, nc;

    DEBUG("Reading metadata");
    read_bin(table_file, nr, nc, 0, basic_offsets);
    ASSERT((nr == 4 || nr == 5) && nc == 1);
    const bool use_old_filetype = (nr == 5);

    DEBUG("Reading pivots");
    float* raw_pivots = nullptr;
    read_bin(table_file, nr, host_data.dim, basic_offsets[0], raw_pivots);
    ASSERT(nr == host_data.num_pivots);

    DEBUG("Reading centroid");
    read_bin(table_file, nr, nc, basic_offsets[1], host_data.centroid);
    ASSERT(nr == host_data.dim && nc == 1);

    int* rearrangement = new int[host_data.dim];
    if (use_old_filetype) {
      DEBUG("Reading rearrangement");
      read_bin(table_file, nr, nc, basic_offsets[2], rearrangement);
      ASSERT(nr == host_data.dim && nc == 1);
    } else {
      for (int j = 0; j < host_data.dim; j++) {
        rearrangement[j] = j;
      }
    }

    DEBUG("Reading chunk offsets");
    const int chunk_offsets_index = use_old_filetype ? 3 : 2;
    int* chunk_offsets;
    read_bin(table_file, nr, nc, basic_offsets[chunk_offsets_index], chunk_offsets);
    ASSERT(nr == host_data.num_chunks + 1 && nc == 1);

    host_data.pivots =
        new float[(size_t) host_data.num_pivots * host_data.dim];
    host_data.pivots_t =
        new float[(size_t) host_data.num_pivots * host_data.dim];

    memset(host_data.pivots, 0,
          sizeof(float) * (size_t) host_data.num_pivots * host_data.dim);
    memset(host_data.pivots_t, 0,
          sizeof(float) * (size_t) host_data.num_pivots * host_data.dim);

    for (int i = 0; i < host_data.num_pivots; i++) {
      for (int pq_dim = 0; pq_dim < host_data.dim; pq_dim++) {
        const int original_dim = rearrangement[pq_dim];
        ASSERT(original_dim >= 0 && original_dim < host_data.dim);

        const float value = raw_pivots[(size_t) i * host_data.dim + pq_dim];

        host_data.pivots[(size_t) i * host_data.dim + original_dim] = value;
        host_data.pivots_t[(size_t) original_dim * host_data.num_pivots + i] =
            value;
      }
    }

    delete[] raw_pivots;

    host_data.chunk_id = new int[host_data.dim];
    memset(host_data.chunk_id, -1, sizeof(int) * host_data.dim);

    for (int i = 0; i < host_data.num_chunks; i++) {
      for (int pq_dim = chunk_offsets[i];
          pq_dim < chunk_offsets[i + 1];
          pq_dim++) {
        const int original_dim = rearrangement[pq_dim];
        ASSERT(original_dim >= 0 && original_dim < host_data.dim);
        host_data.chunk_id[original_dim] = i;
      }
    }

    for (int d = 0; d < host_data.dim; d++) {
      ASSERT(host_data.chunk_id[d] >= 0 &&
            host_data.chunk_id[d] < host_data.num_chunks);
    }

    delete[] basic_offsets;
    delete[] chunk_offsets;
    delete[] rearrangement;

    DEBUG("PQ data load ok: dim: {}, num_pts: {}, num_chunks: {}",
          host_data.dim, host_data.num_pts, host_data.num_chunks);
  }

  void PQSearch::init_device(int dim, int num_pts, int num_thread_blocks, int ef_search) {
    ASSERT(dim == host_data.dim);
    ASSERT(num_pts == host_data.num_pts);

#ifdef MEM_PROFILE
    size_t free_mem, tot_mem;
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &tot_mem));
    INFO("Now {:.6f}/{:.6f} B free mem", 1.0 * free_mem, 1.0 * tot_mem);
#endif

    device_data = host_data;
    copy_to_dev(host_data.centroid, device_data.centroid, host_data.dim);
    copy_to_dev(host_data.pivots, device_data.pivots,
                (size_t) host_data.num_pivots * host_data.dim);
    copy_to_dev(host_data.pivots_t, device_data.pivots_t,
                (size_t) host_data.num_pivots * host_data.dim);
    copy_to_dev(host_data.chunk_id, device_data.chunk_id, host_data.dim);

#ifdef MEM_PROFILE
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &tot_mem));
    INFO("Now {:.6f}/{:.6f} B free mem", 1.0 * free_mem, 1.0 * tot_mem);
#endif
    copy_to_dev(host_data.compressed_data, device_data.compressed_data,
                (size_t) host_data.num_pts * host_data.num_chunks);
#ifdef MEM_PROFILE
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &tot_mem));
    INFO("Now {:.6f}/{:.6f} B free mem", 1.0 * free_mem, 1.0 * tot_mem);
#endif
    CHECK_CUDA(cudaMalloc(&device_data.pq_dists, sizeof(float) * num_thread_blocks * host_data.num_pivots * host_data.num_chunks));

    DEBUG("F");
    copy_to_dev(&device_data, device_ptr, 1);
    DEBUG("PQ data moved to device");

#ifdef MEM_PROFILE
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &tot_mem));
    INFO("Now {:.6f}/{:.6f} B free mem", 1.0 * free_mem, 1.0 * tot_mem);
#endif
  }

  template<class T>
  static void read_bin(std::string filename, int& npts, int& ndim, size_t offset, T* &data) {
    std::ifstream ifile(filename);
    if (!ifile.is_open()) {
      ERROR("Cannot open file: {}", filename);
      exit(-1);
    }
    ifile.seekg(offset, std::ios::beg);
    ifile.read((char*)&npts, sizeof(int));
    ifile.read((char*)&ndim, sizeof(int));
    size_t len = (size_t)npts * ndim;
    data = new T [len];
    ifile.read((char*)data, sizeof(T) * len);
    DEBUG("Read {} x {} data from file: {}", npts, ndim, filename);
  }
}
