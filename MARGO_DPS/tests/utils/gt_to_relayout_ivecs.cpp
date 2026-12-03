#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template <typename T>
void read_bin(const std::string &path, uint32_t &rows, uint32_t &cols,
              std::vector<T> &data) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Cannot open file: " + path);
  }
  const uint64_t file_size = static_cast<uint64_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char *>(&rows), sizeof(uint32_t));
  in.read(reinterpret_cast<char *>(&cols), sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed to read header: " + path);
  }
  const uint64_t expected_size =
      2 * sizeof(uint32_t) + static_cast<uint64_t>(rows) * cols * sizeof(T);
  if (file_size != expected_size) {
    throw std::runtime_error("Unexpected bin file size: " + path);
  }
  data.resize(static_cast<uint64_t>(rows) * cols);
  in.read(reinterpret_cast<char *>(data.data()), sizeof(T) * data.size());
  if (!in) {
    throw std::runtime_error("Failed to read payload: " + path);
  }
}

void load_truthset_ids(const std::string &path, uint32_t &num_queries,
                       uint32_t &topk, std::vector<uint32_t> &ids) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Cannot open truthset file: " + path);
  }
  const uint64_t file_size = static_cast<uint64_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char *>(&num_queries), sizeof(uint32_t));
  in.read(reinterpret_cast<char *>(&topk), sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed to read truthset header: " + path);
  }

  const uint64_t id_only_size =
      2 * sizeof(uint32_t) +
      static_cast<uint64_t>(num_queries) * topk * sizeof(uint32_t);
  const uint64_t id_and_dist_size =
      2 * sizeof(uint32_t) +
      2 * static_cast<uint64_t>(num_queries) * topk * sizeof(uint32_t);
  if (file_size != id_only_size && file_size != id_and_dist_size) {
    throw std::runtime_error(
        "Truthset size does not match DiskANN id-only or id+float-distance "
        "format");
  }

  ids.resize(static_cast<uint64_t>(num_queries) * topk);
  in.read(reinterpret_cast<char *>(ids.data()), sizeof(uint32_t) * ids.size());
  if (!in) {
    throw std::runtime_error("Failed to read truthset ids: " + path);
  }
}
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr
        << "Usage: " << argv[0]
        << " <old_to_new_id_map.bin> <input_gt10> <output_gt_relayout.ivecs>"
        << std::endl;
    return -1;
  }

  try {
    uint32_t map_rows = 0, map_cols = 0;
    std::vector<uint32_t> old_to_new;
    read_bin(argv[1], map_rows, map_cols, old_to_new);
    if (map_cols != 1) {
      throw std::runtime_error("ID map must have one column");
    }

    uint32_t num_queries = 0, topk = 0;
    std::vector<uint32_t> gt_ids;
    load_truthset_ids(argv[2], num_queries, topk, gt_ids);

    std::ofstream out(argv[3], std::ios::binary);
    if (!out) {
      throw std::runtime_error("Cannot open output ivecs file: " +
                               std::string(argv[3]));
    }

    const int32_t dim = static_cast<int32_t>(topk);
    for (uint32_t q = 0; q < num_queries; q++) {
      out.write(reinterpret_cast<const char *>(&dim), sizeof(int32_t));
      for (uint32_t k = 0; k < topk; k++) {
        const uint32_t old_id = gt_ids[static_cast<uint64_t>(q) * topk + k];
        if (old_id >= old_to_new.size()) {
          throw std::runtime_error(
              "Ground-truth id is out of range for old-to-new map");
        }
        const int32_t new_id = static_cast<int32_t>(old_to_new[old_id]);
        out.write(reinterpret_cast<const char *>(&new_id), sizeof(int32_t));
      }
    }

    std::cout << "Wrote relayout ivecs ground truth: " << argv[3]
              << " (#queries=" << num_queries << ", k=" << topk << ")"
              << std::endl;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return -1;
  }

  return 0;
}
