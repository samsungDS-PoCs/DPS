// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

#include "logger.h"
#include "ann_exception.h"

class cached_ifstream {
 public:
  cached_ifstream() {
  }
  cached_ifstream(const std::string& filename, uint64_t cacheSize)
      : cache_size(cacheSize), cur_off(0) {
    reader.exceptions(std::ifstream::failbit | std::ifstream::badbit);
    this->open(filename, cache_size);
  }
  ~cached_ifstream() {
    delete[] cache_buf;
    reader.close();
  }

  void open(const std::string& filename, uint64_t cacheSize) {
    this->cur_off = 0;

    try {
      reader.open(filename, std::ios::binary | std::ios::ate);
      fsize = reader.tellg();
      reader.seekg(0, std::ios::beg);
      assert(reader.is_open());
      assert(cacheSize > 0);
      cacheSize = (std::min)(cacheSize, fsize);
      this->cache_size = cacheSize;
      cache_buf = new char[cacheSize];
      reader.read(cache_buf, cacheSize);
      diskann::cout << "Opened: " << filename.c_str() << ", size: " << fsize
                    << ", cache_size: " << cacheSize << std::endl;
    } catch (std::system_error& e) {
      throw diskann::FileException(filename, e, __FUNCSIG__, __FILE__,
                                   __LINE__);
    }
  }

  size_t get_file_size() {
    return fsize;
  }

  void read(char* read_buf, uint64_t n_bytes) {
    assert(cache_buf != nullptr);
    assert(read_buf != nullptr);

    if (n_bytes <= (cache_size - cur_off)) {
      memcpy(read_buf, cache_buf + cur_off, n_bytes);
      cur_off += n_bytes;
    } else {
      uint64_t cached_bytes = cache_size - cur_off;
      if (n_bytes - cached_bytes > fsize - reader.tellg()) {
        std::stringstream stream;
        stream << "Reading beyond end of file" << std::endl;
        stream << "n_bytes: " << n_bytes << " cached_bytes: " << cached_bytes
               << " fsize: " << fsize << " current pos:" << reader.tellg()
               << std::endl;
        diskann::cout << stream.str() << std::endl;
        throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__,
                                    __LINE__);
      }
      memcpy(read_buf, cache_buf + cur_off, cached_bytes);

      reader.read(read_buf + cached_bytes, n_bytes - cached_bytes);
      cur_off = cache_size;

      uint64_t size_left = fsize - reader.tellg();

      if (size_left >= cache_size) {
        reader.read(cache_buf, cache_size);
        cur_off = 0;
      }
    }
  }

 private:
  std::ifstream reader;
  uint64_t cache_size = 0;
  char* cache_buf = nullptr;
  uint64_t cur_off = 0;
  uint64_t fsize = 0;
};

class cached_ofstream {
 public:
  cached_ofstream(const std::string& filename, uint64_t cache_size)
      : cache_size(cache_size), cur_off(0) {
    writer.exceptions(std::ifstream::failbit | std::ifstream::badbit);
    try {
      writer.open(filename, std::ios::binary);
      assert(writer.is_open());
      assert(cache_size > 0);
      cache_buf = new char[cache_size];
      diskann::cout << "Opened: " << filename.c_str()
                    << ", cache_size: " << cache_size << std::endl;
    } catch (std::system_error& e) {
      throw diskann::FileException(filename, e, __FUNCSIG__, __FILE__,
                                   __LINE__);
    }
  }

  ~cached_ofstream() {
    this->close();
  }

  void close() {
    if (cur_off > 0) {
      this->flush_cache();
    }

    if (cache_buf != nullptr) {
      delete[] cache_buf;
      cache_buf = nullptr;
    }

    if (writer.is_open())
      writer.close();
    diskann::cout << "Finished writing " << fsize << "B" << std::endl;
  }

  size_t get_file_size() {
    return fsize;
  }
  void write(char* write_buf, uint64_t n_bytes) {
    assert(cache_buf != nullptr);
    if (n_bytes <= (cache_size - cur_off)) {
      memcpy(cache_buf + cur_off, write_buf, n_bytes);
      cur_off += n_bytes;
    } else {
      writer.write(cache_buf, cur_off);
      fsize += cur_off;
      writer.write(write_buf, n_bytes);
      fsize += n_bytes;
      memset(cache_buf, 0, cache_size);
      cur_off = 0;
    }
  }

  void flush_cache() {
    assert(cache_buf != nullptr);
    writer.write(cache_buf, cur_off);
    fsize += cur_off;
    memset(cache_buf, 0, cache_size);
    cur_off = 0;
  }

  void reset() {
    flush_cache();
    writer.seekp(0);
  }

 private:
  std::ofstream writer;
  uint64_t cache_size = 0;
  char* cache_buf = nullptr;
  uint64_t cur_off = 0;

  uint64_t fsize = 0;
};
