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
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Cannot open file: " + path);
  }
  in.read(reinterpret_cast<char *>(&rows), sizeof(uint32_t));
  in.read(reinterpret_cast<char *>(&cols), sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed to read header: " + path);
  }
  data.resize(static_cast<uint64_t>(rows) * cols);
  in.read(reinterpret_cast<char *>(data.data()), sizeof(T) * data.size());
  if (!in) {
    throw std::runtime_error("Failed to read payload: " + path);
  }
}

template <typename T>
void write_bin(const std::string &path, uint32_t rows, uint32_t cols,
               const std::vector<T> &data) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Cannot open output file: " + path);
  }
  out.write(reinterpret_cast<const char *>(&rows), sizeof(uint32_t));
  out.write(reinterpret_cast<const char *>(&cols), sizeof(uint32_t));
  out.write(reinterpret_cast<const char *>(data.data()),
            sizeof(T) * data.size());
}
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr
        << "Usage: " << argv[0]
        << " <new_to_old_id_map.bin> <input_results.bin> <output_results.bin>"
        << std::endl;
    return -1;
  }

  try {
    uint32_t map_rows = 0, map_cols = 0;
    std::vector<uint32_t> new_to_old;
    read_bin(argv[1], map_rows, map_cols, new_to_old);
    if (map_cols != 1) {
      throw std::runtime_error("ID map must have one column");
    }

    uint32_t result_rows = 0, result_cols = 0;
    std::vector<uint32_t> results;
    read_bin(argv[2], result_rows, result_cols, results);
    for (uint32_t &id : results) {
      if (id >= new_to_old.size()) {
        throw std::runtime_error("Result id is out of range for id map");
      }
      id = new_to_old[id];
    }
    write_bin(argv[3], result_rows, result_cols, results);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return -1;
  }

  return 0;
}
