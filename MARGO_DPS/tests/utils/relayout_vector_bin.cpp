#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint64_t kLogEvery = 1000000;

uint64_t file_size(const std::string &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Cannot open file: " + path);
  }
  return static_cast<uint64_t>(in.tellg());
}

uint64_t element_size(const std::string &data_type) {
  if (data_type == "float") {
    return sizeof(float);
  }
  if (data_type == "uint8" || data_type == "int8") {
    return sizeof(uint8_t);
  }
  throw std::runtime_error("Unsupported data_type: " + data_type);
}

template <typename T>
void read_bin(const std::string &path, uint32_t &rows, uint32_t &cols,
              std::vector<T> &data) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Cannot open file: " + path);
  }
  const uint64_t size = static_cast<uint64_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char *>(&rows), sizeof(uint32_t));
  in.read(reinterpret_cast<char *>(&cols), sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed to read header: " + path);
  }
  const uint64_t expected_size =
      2 * sizeof(uint32_t) + static_cast<uint64_t>(rows) * cols * sizeof(T);
  if (size != expected_size) {
    throw std::runtime_error("Unexpected bin file size: " + path);
  }
  data.resize(static_cast<uint64_t>(rows) * cols);
  in.read(reinterpret_cast<char *>(data.data()), sizeof(T) * data.size());
  if (!in) {
    throw std::runtime_error("Failed to read payload: " + path);
  }
}
}

int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "Usage: " << argv[0]
              << " <new_to_old_id_map.bin> <input_vectors.bin>"
              << " <output_vectors_relayout.bin> <data_type>" << std::endl;
    return -1;
  }

  try {
    uint32_t map_rows = 0, map_cols = 0;
    std::vector<uint32_t> new_to_old;
    read_bin(argv[1], map_rows, map_cols, new_to_old);
    if (map_cols != 1) {
      throw std::runtime_error("ID map must have one column");
    }

    const std::string input_vectors = argv[2];
    const std::string output_vectors = argv[3];
    const uint64_t elem_size = element_size(argv[4]);

    std::ifstream input(input_vectors, std::ios::binary);
    if (!input) {
      throw std::runtime_error("Cannot open input vector file: " +
                               input_vectors);
    }
    uint32_t rows = 0, cols = 0;
    input.read(reinterpret_cast<char *>(&rows), sizeof(uint32_t));
    input.read(reinterpret_cast<char *>(&cols), sizeof(uint32_t));
    if (!input) {
      throw std::runtime_error("Failed to read input vector header");
    }
    if (rows != new_to_old.size()) {
      throw std::runtime_error("Vector row count does not match id map size");
    }
    const uint64_t row_bytes = static_cast<uint64_t>(cols) * elem_size;
    const uint64_t header_bytes = 2 * sizeof(uint32_t);
    const uint64_t expected_size =
        header_bytes + static_cast<uint64_t>(rows) * row_bytes;
    if (file_size(input_vectors) != expected_size) {
      throw std::runtime_error(
          "Input vector file size does not match metadata");
    }

    std::ofstream output(output_vectors, std::ios::binary);
    if (!output) {
      throw std::runtime_error("Cannot open output vector file: " +
                               output_vectors);
    }
    output.write(reinterpret_cast<const char *>(&rows), sizeof(uint32_t));
    output.write(reinterpret_cast<const char *>(&cols), sizeof(uint32_t));

    std::vector<char> row(row_bytes);
    for (uint64_t new_id = 0; new_id < new_to_old.size(); new_id++) {
      const uint32_t old_id = new_to_old[new_id];
      if (old_id >= rows) {
        throw std::runtime_error("ID map contains out-of-range old id");
      }
      input.seekg(header_bytes + static_cast<uint64_t>(old_id) * row_bytes,
                  std::ios::beg);
      input.read(row.data(), row_bytes);
      if (!input) {
        throw std::runtime_error("Failed to read input vector row");
      }
      output.write(row.data(), row_bytes);
      if ((new_id + 1) % kLogEvery == 0) {
        std::cout << "Vector relayout rows: " << (new_id + 1) << "/"
                  << new_to_old.size() << std::endl;
      }
    }

    std::cout << "Wrote relayout vector file: " << output_vectors
              << " (#points=" << rows << ", dim=" << cols << ")" << std::endl;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return -1;
  }

  return 0;
}
