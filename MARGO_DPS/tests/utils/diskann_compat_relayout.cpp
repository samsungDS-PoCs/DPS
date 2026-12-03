#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "aux_utils.h"
#include "cached_io.h"
#include "utils.h"

namespace {
constexpr size_t kSectorLen = 4096;
constexpr uint64_t kLogEvery = 1000000;

uint64_t file_size(const std::string &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Cannot open file: " + path);
  }
  return static_cast<uint64_t>(in.tellg());
}

uint64_t bytes_per_point(const std::string &data_type, uint64_t dim) {
  if (data_type == "float") {
    return dim * sizeof(float);
  }
  if (data_type == "uint8" || data_type == "int8") {
    return dim;
  }
  throw std::runtime_error("Unsupported data_type: " + data_type);
}

std::vector<unsigned> load_partition_order(const std::string &partition_file,
                                           uint64_t &nodes_per_page,
                                           uint64_t &num_points) {
  std::ifstream part(partition_file, std::ios::binary);
  if (!part) {
    throw std::runtime_error("Cannot open partition file: " + partition_file);
  }

  uint64_t partition_count = 0;
  part.read(reinterpret_cast<char *>(&nodes_per_page), sizeof(uint64_t));
  part.read(reinterpret_cast<char *>(&partition_count), sizeof(uint64_t));
  part.read(reinterpret_cast<char *>(&num_points), sizeof(uint64_t));
  if (!part) {
    throw std::runtime_error("Failed to read partition metadata: " +
                             partition_file);
  }

  std::vector<unsigned> order;
  order.reserve(num_points);
  std::vector<uint8_t> seen(num_points, 0);

  for (uint64_t page = 0; page < partition_count; page++) {
    unsigned page_size = 0;
    part.read(reinterpret_cast<char *>(&page_size), sizeof(unsigned));
    if (!part) {
      throw std::runtime_error("Failed to read partition page size");
    }
    if (page_size > nodes_per_page) {
      throw std::runtime_error(
          "Partition page size exceeds nodes-per-page metadata");
    }
    for (unsigned slot = 0; slot < page_size; slot++) {
      unsigned id = 0;
      part.read(reinterpret_cast<char *>(&id), sizeof(unsigned));
      if (!part) {
        throw std::runtime_error("Failed to read partition page entry");
      }
      if (id >= num_points) {
        throw std::runtime_error("Partition contains out-of-range id");
      }
      if (seen[id] != 0) {
        throw std::runtime_error("Partition contains duplicate id");
      }
      seen[id] = 1;
      order.push_back(id);
    }
  }

  if (order.size() != num_points) {
    throw std::runtime_error("Partition layout does not contain every point");
  }

  return order;
}

void rewrite_pq_streaming(const std::string &input_pq,
                          const std::string &output_pq,
                          const std::vector<unsigned> &new_to_old) {
  std::ifstream input(input_pq, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot open input PQ file: " + input_pq);
  }

  uint32_t num_points = 0, num_chunks = 0;
  input.read(reinterpret_cast<char *>(&num_points), sizeof(uint32_t));
  input.read(reinterpret_cast<char *>(&num_chunks), sizeof(uint32_t));
  if (!input) {
    throw std::runtime_error("Failed to read input PQ header");
  }
  if (num_points != new_to_old.size()) {
    throw std::runtime_error(
        "PQ point count does not match partition point count");
  }

  const uint64_t payload_offset = 2 * sizeof(uint32_t);
  const uint64_t expected_size =
      payload_offset + static_cast<uint64_t>(num_points) * num_chunks;
  if (expected_size != file_size(input_pq)) {
    throw std::runtime_error(
        "Input PQ file size does not match header metadata");
  }

  std::ofstream output(output_pq, std::ios::binary);
  if (!output) {
    throw std::runtime_error("Cannot open output PQ file: " + output_pq);
  }
  output.write(reinterpret_cast<const char *>(&num_points), sizeof(uint32_t));
  output.write(reinterpret_cast<const char *>(&num_chunks), sizeof(uint32_t));

  std::vector<uint8_t> row(num_chunks);
  for (uint64_t new_id = 0; new_id < new_to_old.size(); new_id++) {
    const unsigned old_id = new_to_old[new_id];
    input.seekg(payload_offset + static_cast<uint64_t>(old_id) * num_chunks,
                std::ios::beg);
    input.read(reinterpret_cast<char *>(row.data()), num_chunks);
    if (!input) {
      throw std::runtime_error("Failed to read input PQ row");
    }
    output.write(reinterpret_cast<const char *>(row.data()), num_chunks);
    if ((new_id + 1) % kLogEvery == 0) {
      std::cout << "PQ relayout rows: " << (new_id + 1) << "/"
                << new_to_old.size() << std::endl;
    }
  }
}

void write_id_map(const std::string &output_map,
                  const std::vector<unsigned> &mapping) {
  std::ofstream output(output_map, std::ios::binary);
  if (!output) {
    throw std::runtime_error("Cannot open output id map file: " + output_map);
  }
  const uint32_t rows = static_cast<uint32_t>(mapping.size());
  const uint32_t cols = 1;
  output.write(reinterpret_cast<const char *>(&rows), sizeof(uint32_t));
  output.write(reinterpret_cast<const char *>(&cols), sizeof(uint32_t));
  output.write(reinterpret_cast<const char *>(mapping.data()),
               sizeof(unsigned) * mapping.size());
}

void write_identity_partition(const std::string &output_partition,
                              uint64_t nodes_per_page, uint64_t num_points) {
  if (nodes_per_page == 0) {
    throw std::runtime_error("Cannot write partition with zero nodes per page");
  }

  std::ofstream output(output_partition, std::ios::binary);
  if (!output) {
    throw std::runtime_error("Cannot open output partition file: " +
                             output_partition);
  }

  const uint64_t partition_count =
      (num_points + nodes_per_page - 1) / nodes_per_page;
  output.write(reinterpret_cast<const char *>(&nodes_per_page),
               sizeof(uint64_t));
  output.write(reinterpret_cast<const char *>(&partition_count),
               sizeof(uint64_t));
  output.write(reinterpret_cast<const char *>(&num_points), sizeof(uint64_t));

  for (uint64_t page = 0; page < partition_count; page++) {
    const uint64_t begin = page * nodes_per_page;
    const uint64_t end = std::min(num_points, begin + nodes_per_page);
    const unsigned page_size = static_cast<unsigned>(end - begin);
    output.write(reinterpret_cast<const char *>(&page_size), sizeof(unsigned));
    for (uint64_t id = begin; id < end; id++) {
      const unsigned new_id = static_cast<unsigned>(id);
      output.write(reinterpret_cast<const char *>(&new_id), sizeof(unsigned));
    }
  }

  for (uint64_t id = 0; id < num_points; id++) {
    const unsigned page = static_cast<unsigned>(id / nodes_per_page);
    output.write(reinterpret_cast<const char *>(&page), sizeof(unsigned));
  }
}

void write_page_indeg(const std::string &partition_file, uint64_t nodes_per_page,
                      uint64_t num_points,
                      const std::vector<uint32_t> &indeg) {
  const std::string f = partition_file + ".pageindeg";
  std::ofstream out(f, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Cannot open page-indeg file: " + f);
  }
  const uint64_t partition_count =
      (num_points + nodes_per_page - 1) / nodes_per_page;
  const uint32_t version = 1;
  const uint32_t num_pages = static_cast<uint32_t>(partition_count);
  out.write(reinterpret_cast<const char *>(&version), sizeof(uint32_t));
  out.write(reinterpret_cast<const char *>(&num_pages), sizeof(uint32_t));

  std::vector<uint32_t> page_indeg(num_pages, 0);
  for (uint64_t page = 0; page < partition_count; page++) {
    const uint64_t begin = page * nodes_per_page;
    const uint64_t end = std::min(num_points, begin + nodes_per_page);
    uint64_t sum = 0;
    for (uint64_t id = begin; id < end; id++) sum += indeg[id];
    page_indeg[page] = static_cast<uint32_t>(sum);
  }
  out.write(reinterpret_cast<const char *>(page_indeg.data()),
            sizeof(uint32_t) * num_pages);
  std::cout << "Wrote page in-degree sidecar: " << f << " (" << num_pages
            << " pages)" << std::endl;
}

}

int main(int argc, char **argv) {
  if (argc != 9 && argc != 10) {
    std::cerr
        << "Usage: " << argv[0]
        << " <old_disk.index> <partition.bin> <input_pq_compressed.bin>"
        << " <output_disk.index> <output_pq_compressed.bin> <data_type>"
        << " <output_new_to_old_id_map.bin> <output_old_to_new_id_map.bin>"
        << " [output_relayout_partition.bin]" << std::endl;
    return -1;
  }

  const std::string old_index = argv[1];
  const std::string partition_file = argv[2];
  const std::string input_pq = argv[3];
  const std::string output_index = argv[4];
  const std::string output_pq = argv[5];
  const std::string data_type = argv[6];
  const std::string output_new_to_old_id_map = argv[7];
  const std::string output_old_to_new_id_map = argv[8];
  const std::string output_relayout_partition = argc == 10 ? argv[9] : "";

  try {
    uint64_t partition_nodes_per_page = 0, partition_points = 0;
    const std::vector<unsigned> new_to_old = load_partition_order(
        partition_file, partition_nodes_per_page, partition_points);

    std::vector<unsigned> old_to_new(partition_points,
                                     std::numeric_limits<unsigned>::max());
    for (uint64_t new_id = 0; new_id < new_to_old.size(); new_id++) {
      old_to_new[new_to_old[new_id]] = static_cast<unsigned>(new_id);
    }

    auto meta_pair = diskann::get_disk_index_meta(old_index);
    std::vector<uint64_t> meta = meta_pair.second;
    const uint64_t actual_index_size = file_size(old_index);
    const uint64_t expected_file_size =
        meta_pair.first ? meta.back() : meta.front();
    const uint64_t num_points = meta_pair.first ? meta.front() : meta[1];
    if (expected_file_size != actual_index_size) {
      throw std::runtime_error(
          "Input disk index file size does not match metadata");
    }
    if (num_points != partition_points) {
      throw std::runtime_error(
          "Disk index point count does not match partition");
    }

    const uint64_t dim = meta_pair.first ? meta[1] : meta[2];
    const uint64_t old_medoid = meta_pair.first ? meta[2] : meta[3];
    const uint64_t max_node_len = meta_pair.first ? meta[3] : meta[4];
    const uint64_t nnodes_per_sector = meta_pair.first ? meta[4] : meta[5];
    const uint64_t frozen_points = meta_pair.first ? meta[5] : meta[6];
    const uint64_t frozen_id = meta_pair.first ? meta[6] : meta[7];
    const uint64_t reorder_data_exists = meta_pair.first ? meta[7] : meta[8];
    if (reorder_data_exists != 0) {
      throw std::runtime_error(
          "Disk indexes with appended reorder data are not supported");
    }
    if (partition_nodes_per_page != nnodes_per_sector) {
      throw std::runtime_error(
          "Partition C does not match disk index nodes-per-sector");
    }

    const uint64_t disk_bytes_per_point = bytes_per_point(data_type, dim);
    if (disk_bytes_per_point + sizeof(unsigned) > max_node_len) {
      throw std::runtime_error(
          "Invalid data type/dimension for disk node length");
    }
    const uint64_t max_degree =
        ((max_node_len - disk_bytes_per_point) / sizeof(unsigned)) - 1;

    const uint64_t output_sectors =
        (num_points + nnodes_per_sector - 1) / nnodes_per_sector;
    const uint64_t output_file_size = (output_sectors + 1) * kSectorLen;

    std::ifstream input_index(old_index, std::ios::binary);
    if (!input_index) {
      throw std::runtime_error("Cannot open input disk index: " + old_index);
    }
    std::vector<char> header(kSectorLen, 0);
    input_index.read(header.data(), header.size());
    if (!input_index) {
      throw std::runtime_error("Failed to read input disk index header");
    }

    if (old_medoid >= old_to_new.size()) {
      throw std::runtime_error("Medoid id is out of range");
    }
    if (meta_pair.first) {
      meta[2] = old_to_new[old_medoid];
      if (frozen_points == 1) {
        meta[6] = old_to_new[frozen_id];
      }
      meta.back() = output_file_size;
      uint32_t nr = static_cast<uint32_t>(meta.size());
      uint32_t nc = 1;
      std::memcpy(header.data(), &nr, sizeof(uint32_t));
      std::memcpy(header.data() + sizeof(uint32_t), &nc, sizeof(uint32_t));
      std::memcpy(header.data() + 2 * sizeof(uint32_t), meta.data(),
                  sizeof(uint64_t) * meta.size());
    } else {
      meta[0] = output_file_size;
      meta[3] = old_to_new[old_medoid];
      if (frozen_points == 1) {
        meta[7] = old_to_new[frozen_id];
      }
      std::memcpy(header.data(), meta.data(), sizeof(uint64_t) * meta.size());
    }

    cached_ofstream writer(output_index, 64 * 1024 * 1024);
    writer.write(header.data(), kSectorLen);

    std::vector<char> sector(kSectorLen, 0);
    std::vector<char> node(max_node_len, 0);
    std::vector<uint32_t> indeg(num_points, 0);
    for (uint64_t sector_id = 0; sector_id < output_sectors; sector_id++) {
      std::fill(sector.begin(), sector.end(), 0);
      for (uint64_t slot = 0; slot < nnodes_per_sector; slot++) {
        const uint64_t new_id = sector_id * nnodes_per_sector + slot;
        if (new_id >= num_points) {
          break;
        }
        const unsigned old_id = new_to_old[new_id];
        const uint64_t old_offset =
            (old_id / nnodes_per_sector + 1) * kSectorLen +
            (old_id % nnodes_per_sector) * max_node_len;
        if (old_offset + max_node_len > actual_index_size) {
          throw std::runtime_error(
              "Input disk index node offset is out of range");
        }
        input_index.seekg(old_offset, std::ios::beg);
        input_index.read(node.data(), max_node_len);
        if (!input_index) {
          throw std::runtime_error("Failed to read input disk index node");
        }

        unsigned *nnbrs =
            reinterpret_cast<unsigned *>(node.data() + disk_bytes_per_point);
        if (*nnbrs > max_degree) {
          throw std::runtime_error("Node has degree larger than max_degree");
        }
        unsigned *nbrs = nnbrs + 1;
        for (unsigned i = 0; i < *nnbrs; i++) {
          const unsigned old_nbr = nbrs[i];
          if (old_nbr >= old_to_new.size()) {
            throw std::runtime_error("Neighbor id is out of range");
          }
          const unsigned new_nbr = old_to_new[old_nbr];
          nbrs[i] = new_nbr;
          indeg[new_nbr]++;
        }

        std::memcpy(sector.data() + slot * max_node_len, node.data(),
                    max_node_len);
      }
      writer.write(sector.data(), kSectorLen);
      const uint64_t done =
          std::min(num_points, (sector_id + 1) * nnodes_per_sector);
      if (done % kLogEvery < nnodes_per_sector || done == num_points) {
        std::cout << "Disk relayout nodes: " << done << "/" << num_points
                  << std::endl;
      }
    }

    rewrite_pq_streaming(input_pq, output_pq, new_to_old);
    write_id_map(output_new_to_old_id_map, new_to_old);
    write_id_map(output_old_to_new_id_map, old_to_new);
    if (!output_relayout_partition.empty()) {
      write_identity_partition(output_relayout_partition, nnodes_per_sector,
                               num_points);
      write_page_indeg(output_relayout_partition, nnodes_per_sector, num_points,
                       indeg);
    }

    std::cout << "Wrote DiskANN-compatible relayout index: " << output_index
              << std::endl;
    std::cout << "Wrote DiskANN-compatible relayout PQ: " << output_pq
              << std::endl;
    std::cout << "Wrote new-id to original-id map: " << output_new_to_old_id_map
              << std::endl;
    std::cout << "Wrote original-id to new-id map: " << output_old_to_new_id_map
              << std::endl;
    if (!output_relayout_partition.empty()) {
      std::cout << "Wrote relayout new-id partition: "
                << output_relayout_partition << std::endl;
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return -1;
  }

  return 0;
}
