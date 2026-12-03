#pragma once
#include <vector>
#include <utility>
#include <memory>

namespace gustann {
  using IoRequest = std::pair<int, void *>;
  using CopyRequest = std::pair<const void *, void *>;

  static constexpr int64_t PAGE_SIZE = 4096;
  class IndexLoader {
  public:
    virtual void submit_task(const std::vector<IoRequest>& reads,
                             const std::vector<CopyRequest>& copies,
                             int thread_id, int ctx_id) = 0;
    virtual int worker_core(int thread_id) const { return thread_id * 2 + 21; }
    virtual bool poll_task(int ctx_id) = 0;
    virtual void log_latency(const std::vector<double> &percentages) {}
    virtual void clear_stats() {}
    virtual uint8_t *create_buffer(int64_t size) = 0;
    virtual void destroy_buffer(uint8_t *) = 0;
    virtual ~IndexLoader() {}
  };

  std::shared_ptr<IndexLoader> create_mem_loader_sync(const char* filename, int64_t num_pages);

#ifdef USE_SPDK
  std::shared_ptr<IndexLoader>
  create_spdk_loader(const std::vector<std::string> &ssds, int queue_cap,
                     int thread_cnt, int ctx_cnt
  );
#endif
}
