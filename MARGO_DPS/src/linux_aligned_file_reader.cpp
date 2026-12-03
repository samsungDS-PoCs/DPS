// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "linux_aligned_file_reader.h"

#include <cassert>
#include <cstdio>
#include <iostream>
#include "tsl/robin_map.h"
#include "utils.h"
#define MAX_EVENTS 1024

namespace {
  typedef struct io_event io_event_t;
  typedef struct iocb     iocb_t;

  void execute_io(io_context_t ctx, int fd, std::vector<AlignedRead> &read_reqs,
                  uint64_t n_retries = 0) {
#ifdef DEBUG
    for (auto &req : read_reqs) {
      assert(IS_ALIGNED(req.len, 512));
      assert(IS_ALIGNED(req.offset, 512));
      assert(IS_ALIGNED(req.buf, 512));
    }
#endif

    uint64_t n_iters = ROUND_UP(read_reqs.size(), MAX_EVENTS) / MAX_EVENTS;
    for (uint64_t iter = 0; iter < n_iters; iter++) {
      uint64_t n_ops =
          std::min((uint64_t) read_reqs.size() - (iter * MAX_EVENTS),
                   (uint64_t) MAX_EVENTS);
      std::vector<iocb_t *>    cbs(n_ops, nullptr);
      std::vector<io_event_t>  evts(n_ops);
      std::vector<struct iocb> cb(n_ops);
      for (uint64_t j = 0; j < n_ops; j++) {
        io_prep_pread(cb.data() + j, fd, read_reqs[j + iter * MAX_EVENTS].buf,
                      read_reqs[j + iter * MAX_EVENTS].len,
                      read_reqs[j + iter * MAX_EVENTS].offset);
      }

      for (uint64_t i = 0; i < n_ops; i++) {
        cbs[i] = cb.data() + i;
      }

      uint64_t n_tries = 0;
      while (n_tries <= n_retries) {
        int64_t ret = io_submit(ctx, (int64_t) n_ops, cbs.data());
        if (ret != (int64_t) n_ops) {
          std::cerr << "io_submit() failed; returned " << ret
                    << ", expected=" << n_ops << ", ernno=" << errno << "="
                    << ::strerror(-ret) << ", try #" << n_tries + 1;
          std::cout << "ctx: " << ctx << "\n";
          exit(-1);
        } else {
          ret = io_getevents(ctx, (int64_t) n_ops, (int64_t) n_ops, evts.data(),
                             nullptr);
          if (ret != (int64_t) n_ops) {
            std::cerr << "io_getevents() failed; returned " << ret
                      << ", expected=" << n_ops << ", ernno=" << errno << "="
                      << ::strerror(-ret) << ", try #" << n_tries + 1;
            exit(-1);
          } else {
            break;
          }
        }
      }
    }
  }
}

LinuxAlignedFileReader::LinuxAlignedFileReader() {
  this->file_desc = -1;
}

LinuxAlignedFileReader::~LinuxAlignedFileReader() {
  int64_t ret;
  ret = ::fcntl(this->file_desc, F_GETFD);
  if (ret == -1) {
    if (errno != EBADF) {
      std::cerr << "close() not called" << std::endl;
      ret = ::close(this->file_desc);
      if (ret == -1) {
        std::cerr << "close() failed; returned " << ret << ", errno=" << errno
                  << ":" << ::strerror(errno) << std::endl;
      }
    }
  }
}

io_context_t &LinuxAlignedFileReader::get_ctx() {
  std::unique_lock<std::mutex> lk(ctx_mut);
  if (ctx_map.find(std::this_thread::get_id()) == ctx_map.end()) {
    std::cerr << "bad thread access; returning -1 as io_context_t" << std::endl;
    return this->bad_ctx;
  } else {
    return ctx_map[std::this_thread::get_id()];
  }
}

void LinuxAlignedFileReader::register_thread() {
  auto                         my_id = std::this_thread::get_id();
  std::unique_lock<std::mutex> lk(ctx_mut);
  if (ctx_map.find(my_id) != ctx_map.end()) {
    std::cerr << "multiple calls to register_thread from the same thread"
              << std::endl;
    return;
  }
  io_context_t ctx = 0;
  int          ret = io_setup(MAX_EVENTS, &ctx);
  if (ret != 0) {
    lk.unlock();
    assert(errno != EAGAIN);
    assert(errno != ENOMEM);
    std::cerr << "io_setup() failed; returned " << ret << ", errno=" << errno
              << ":" << ::strerror(errno) << std::endl;
  } else {
    diskann::cout << "allocating ctx: " << ctx << " to thread-id:" << my_id
                  << std::endl;
    ctx_map[my_id] = ctx;
  }
  lk.unlock();
}

void LinuxAlignedFileReader::deregister_thread() {
  auto                         my_id = std::this_thread::get_id();
  std::unique_lock<std::mutex> lk(ctx_mut);
  assert(ctx_map.find(my_id) != ctx_map.end());

  lk.unlock();
  io_context_t ctx = this->get_ctx();
  io_destroy(ctx);
  lk.lock();
  ctx_map.erase(my_id);
  std::cerr << "returned ctx from thread-id:" << my_id << std::endl;
  lk.unlock();
}

void LinuxAlignedFileReader::deregister_all_threads() {
  std::unique_lock<std::mutex> lk(ctx_mut);
  for (auto x = ctx_map.begin(); x != ctx_map.end(); x++) {
    io_context_t ctx = x.value();
    io_destroy(ctx);
  }
  ctx_map.clear();
}

void LinuxAlignedFileReader::open(const std::string &fname) {
  int flags = O_DIRECT | O_RDONLY | O_LARGEFILE;
  this->file_desc = ::open(fname.c_str(), flags);
  assert(this->file_desc != -1);
  std::cerr << "Opened file : " << fname << std::endl;
}

void LinuxAlignedFileReader::close() {

  ::fcntl(this->file_desc, F_GETFD);

  ::close(this->file_desc);
}

void LinuxAlignedFileReader::read(std::vector<AlignedRead> &read_reqs,
                                  io_context_t &ctx, bool async) {
  if (async == true) {
    diskann::cout << "Async currently not supported in linux." << std::endl;
  }
  assert(this->file_desc != -1);
  execute_io(ctx, this->file_desc, read_reqs);
}

int LinuxAlignedFileReader::submit_reqs(std::vector<AlignedRead> &read_reqs,
                                         io_context_t &ctx) {
  assert(this->file_desc != -1);

  if (read_reqs.size() > MAX_EVENTS) {
    std::cerr << "The number of requests should not exceed " << MAX_EVENTS << std::endl;
    exit(-1);
  }
  int n_ops = read_reqs.size();
  std::vector<iocb_t *>    cbs(n_ops, nullptr);
  std::vector<io_event_t>  evts(n_ops);
  std::vector<struct iocb> cb(n_ops);
  for (int j = 0; j < n_ops; j++) {
    io_prep_pread(cb.data() + j, this->file_desc, read_reqs[j].buf,
                  read_reqs[j].len,
                  read_reqs[j].offset);
  }
  for (int i = 0; i < n_ops; i++) {
    cbs[i] = cb.data() + i;
  }

  int ret = io_submit(ctx, (int64_t) n_ops, cbs.data());
  if (ret != n_ops) {
    std::cerr << "io_submit() failed; returned " << ret
              << ", expected=" << n_ops << ", ernno=" << errno << "="
              << ::strerror(-ret);
    std::cout << "ctx: " << ctx << "\n";
    exit(-1);
  }
  return n_ops;
}

void LinuxAlignedFileReader::get_events(IOContext& ctx, int n_ops) {
  std::vector<io_event_t> evts(n_ops);
  auto ret = io_getevents(ctx, (int64_t) n_ops, (int64_t) n_ops,
                          evts.data(), nullptr);
  if (ret != (int64_t) n_ops) {
    std::cerr << "io_getevents() failed; returned " << ret;
    exit(-1);
  }
}
