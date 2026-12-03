#include "../interface.hpp"
#include "../../common.hpp"

#include "spdk/env.h"
#include "spdk_wrapper.h"
#include <atomic>
#include <cstring>
#include <ctime>
#include <mutex>
#include <queue>
#include <thread>
#include <algorithm>
#include <numeric>

#include <tuple>
#include <set>
#include <unistd.h>

template <class T>
struct Queue {
  int head, tail, size, cap;
  T* data;
  Queue(int cap): cap(cap) {
    data = new T[cap];
    head = 0, tail = 0, size = 0;
  }
  bool empty() {
    return size == 0;
  }
  void push(const T &x) {
    data[tail] = x;
    tail = (tail + 1) % cap;
    size++;
  }
  T pop() {
    int r = head;
    head = (head + 1) % cap;
    size--;
    return data[r];
  }
};

template <class T> struct SPSCQueue {
  alignas(64) std::atomic<int> head;
  int cached_tail;
  alignas(64) std::atomic<int> tail;
  alignas(64) int cap;
  T* data;
  SPSCQueue(int cap): head(0), cached_tail(0), tail(0), cap(cap) {
    data = new T[cap];
  }
  void push(const T &x) {
    int t = tail.load(std::memory_order_relaxed);
    data[t] = x;
    tail.store((t + 1 == cap) ? 0 : t + 1, std::memory_order_release);
  }
  void push_bulk(const T *xs, int n) {
    if (n <= 0) return;
    int t = tail.load(std::memory_order_relaxed);
    for (int i = 0; i < n; i++) {
      data[t] = xs[i];
      t = (t + 1 == cap) ? 0 : t + 1;
    }
    tail.store(t, std::memory_order_release);
  }
  bool pop(T &x) {
    int h = head.load(std::memory_order_relaxed);
    if (h == cached_tail) {
      cached_tail = tail.load(std::memory_order_acquire);
      if (h == cached_tail) return false;
    }
    x = data[h];
    head.store((h + 1 == cap) ? 0 : h + 1, std::memory_order_release);
    return true;
  }
};

template <class T>
struct MPSCQueue {
  int threads;
  int cur;
  std::vector<SPSCQueue<T>*> q;
  MPSCQueue(int cap, int thread): threads(thread), cur(0) {
    for (int i = 0; i < threads; i++) {
      q.push_back(new SPSCQueue<T>(cap + 1));
    }
  }
  void push(const T &x, int t) {
    q[t]->push(x);
  }
  void push_bulk(const T *xs, int n, int t) {
    q[t]->push_bulk(xs, n);
  }
  bool pop(T &x) {
    for (int i = 0; i < threads; i++) {
      int t = cur;
      cur = (cur + 1) % threads;
      if (q[t]->pop(x)) return true;

    }
    return false;
  }

};

static void bind_core(int core_num) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core_num, &set);
  if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set) != 0) {
    perror("pthread_setaffinity_np");
    exit(-1);
  }
}

namespace gustann {
  class SpdkIOImpl: public IndexLoader {
  public:
    static const int RUNNERS_PER_SSD = 2;

    void submit_task(const std::vector<IoRequest> & req,
                     const std::vector<CopyRequest> & copies,
                     int tid, int cid) override {
      ready[cid].v.fetch_add(req.size() + copies.size());
      ProducerState &ps = producers[tid];
      const int nshard = num_ssd * RUNNERS_PER_SSD;
      for (auto [blk, dst]: req) {
        int ssd = blk % num_ssd;
        int off = blk / num_ssd;
        int rid = (ps.rr[ssd]++) % RUNNERS_PER_SSD;
        ps.bucket[ssd * RUNNERS_PER_SSD + rid].emplace_back(cid, off, dst);
      }
      for (int g = 0; g < nshard; g++) {
        auto &b = ps.bucket[g];
        if (b.empty()) continue;
        submit_queue[g / RUNNERS_PER_SSD][g % RUNNERS_PER_SSD]
            ->push_bulk(b.data(), (int) b.size(), tid);
        b.clear();
      }
      if (!copies.empty()) {
        for (auto [src, dst]: copies) {
          int g = (ps.rr_copy++) % nshard;
          ps.copy_bucket[g].emplace_back(cid, 0, dst, src);
        }
        for (int g = 0; g < nshard; g++) {
          auto &b = ps.copy_bucket[g];
          if (b.empty()) continue;
          copy_queue[g / RUNNERS_PER_SSD][g % RUNNERS_PER_SSD]
              ->push_bulk(b.data(), (int) b.size(), tid);
          b.clear();
        }
      }
    }
    int worker_core(int thread_id) const override {
      return (num_ssd * RUNNERS_PER_SSD) * 2 + 3 + thread_id * 2;
    }
    bool poll_task(int cid) override {
      return ready[cid].v.load(std::memory_order_acquire) == 0;
    }

    void init(const std::vector<std::string>& ssds,
              int queue_cap,
              int thread_cnt,
              int ctx_cnt) {
      spdk = spdk_wrapper::SpdkWrapper::create(RUNNERS_PER_SSD);
      spdk->Init(ssds);
      ready = new CtxCounter[ctx_cnt];
      num_ssd = ssds.size();
      thread_cnt_ = thread_cnt;
      submit_queue.resize(num_ssd);
      copy_queue.resize(num_ssd);
      producers.resize(thread_cnt);
      for (auto &ps : producers) {
        ps.rr.assign(num_ssd, 0);
        ps.rr_copy = 0;
        ps.bucket.resize(num_ssd * RUNNERS_PER_SSD);
        ps.copy_bucket.resize(num_ssd * RUNNERS_PER_SSD);
      }
      for (int i = 0; i < num_ssd; i++) {
        for (int r = 0; r < RUNNERS_PER_SSD; r++) {
          submit_queue[i].push_back(new MPSCQueue<Req>(queue_cap, thread_cnt));
          copy_queue[i].push_back(new MPSCQueue<Req>(queue_cap, thread_cnt));
        }
      }
      worker_thread();
    }

    void log_latency(const std::vector<double> &percentages) override {
      printf("\t\t");
      for (auto percentage: percentages) {
        printf("%lf\t", percentage*100);
      }
      printf("\n");
      for (int i = 0; i < num_ssd; i++) {
        if (latency[i].empty()) continue;
        std::sort(latency[i].begin(), latency[i].end());
        printf("[REPORT] SSD %d\t", i);
        int size = latency[i].size();
        if (size == 0) continue;

        for (auto percentage: percentages) {
          const auto& ret = latency[i][size * percentage];
          printf("%lf\t", ret.first);
        }

        std::set<int> f;
        for (int j = size * 0.9; j < size; j++) {
          f.insert(latency[i][j].second);
        }
        printf("\n");

        printf("\n");
      }
    }
    void clear_stats() override {
      for (int i = 0; i < num_ssd; i++) {
        latency[i].clear();
      }
    }
    ~SpdkIOImpl() {

      finished.store(true);
      for (auto &th: worker) {
        th.join();
      }
#ifdef DATA_PROBE
      std::vector<double> percentages;
      for (int i = 900; i < 1000; i += 5) {
        percentages.push_back(1. * i / 1000);
      }

      print_stats(percentages);
#endif
    }

  private:
    struct alignas(64) RunnerStat {
      std::atomic<long> reads{0};
      std::atomic<long> idle{0};
    };
    static inline void bump(std::atomic<long> &c) {
      c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    }
    struct alignas(64) CtxCounter {
      std::atomic<int> v{0};
    };
    struct Ctx {
      int ns_id;
      int qp_id;
      int cid;
      long r;
      void* buffer;
      RunnerStat* stat;
      Queue<Ctx*>* wait_queue;
      Queue<Ctx*>* idle_queue;
      SpdkIOImpl* ctx;

      std::chrono::time_point<std::chrono::high_resolution_clock> start;
    };

    struct Req {
      int cid;
      int r;
      void* dst;
      const void* src;
      Req() {}
      Req(int cid, int r, void* dst, const void* src = nullptr)
        : cid(cid), r(r), dst(dst), src(src) {}
    };
    int num_ssd;
    int thread_cnt_;
    std::unique_ptr<spdk_wrapper::SpdkWrapper> spdk;
    std::vector<std::vector<MPSCQueue<Req>*>> submit_queue;
    std::vector<std::vector<MPSCQueue<Req>*>> copy_queue;
    struct alignas(64) ProducerState {
      std::vector<int> rr;
      int rr_copy = 0;
      std::vector<std::vector<Req>> bucket;
      std::vector<std::vector<Req>> copy_bucket;
    };
    std::vector<ProducerState> producers;
    CtxCounter* ready;
    std::unique_ptr<RunnerStat[]> runner_stat;
    std::vector<std::thread> worker;

    std::vector<std::vector<std::pair<double, int>>> latency;
    std::vector<int> fail;

    int b;
    static const int PG_SIZE = 4096;
    static void callback(void* ctx, const struct spdk_nvme_cpl *cpl) {
      if (spdk_nvme_cpl_is_error(cpl)) {
        ERROR("SPDK write completion reported an error");
        return;
      }

      Ctx* cur = (Ctx*) ctx;

#ifdef DATA_PROBE
      auto end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> diff = end - cur->start;
      cur->ctx->latency[cur->ns_id].emplace_back(diff.count(), cur->r);
#endif

      if (cur->ctx->ready[cur->cid].v.fetch_sub(1) == 1) cur->ctx->fail[cur->ns_id]++;
      if (cur->ctx->find_ready(cur->ns_id, cur->qp_id, cur->cid, cur->r, cur->buffer)) {
        submit(cur);
      } else {
        bump(cur->stat->idle);
        cur->idle_queue->push(cur);
      }

    }

    static bool submit(Ctx* ctx) {
      int ret = ctx->ctx->spdk->TrySubmitReadCommand(ctx->buffer, PG_SIZE, ctx->r, callback, ctx,
                                                     ctx->ns_id, ctx->qp_id);
      if (ret != 0) {
        if (ret == -ENOMEM) {
          ctx->wait_queue->push(ctx);
          return false;
        } else {
          ERROR("SPDK read completion reported an error");
        }
      }
#ifdef DATA_PROBE
      ctx->start = std::chrono::high_resolution_clock::now();
#endif
      bump(ctx->stat->reads);
      return true;
    }

    bool find_ready(int ns_id, int runner_id, int &cid, long& blk, void* &dest) {

      Req res;

      if (submit_queue[ns_id][runner_id]->pop(res)) {
        dest = res.dst;
        blk = res.r;
        cid = res.cid;
        return true;
      }
      return false;

    }

    std::atomic<int> finished;
    void worker_thread() {
      runner_stat.reset(new RunnerStat[num_ssd * RUNNERS_PER_SSD]);

      finished = false;
      latency.resize(num_ssd);
      fail.resize(num_ssd);

      auto monitor = [&]() {
        auto start = std::chrono::high_resolution_clock::now();
        auto last_t = start;
        long last_idle = 0;
        std::vector<long> last(num_ssd);
        while(!finished.load()) {
          sleep(1);

          auto end = std::chrono::high_resolution_clock::now();
          std::chrono::duration<double> elapsed = end - start;
          std::vector<long> rds;
          for (int i = 0; i < num_ssd; i++) {
            long cur = 0;
            for (int r = 0; r < RUNNERS_PER_SSD; r++)
              cur += runner_stat[i * RUNNERS_PER_SSD + r].reads.load(
                  std::memory_order_relaxed);
            long r = cur - last[i];
            last[i] = cur;
            rds.push_back(r);
          }

          long r = std::accumulate(rds.begin(), rds.end(), 0);

          INFO("Bandwidth: {:.6f} GB/s, {}",
               r * PG_SIZE / elapsed.count() / 1024 / 1024 / 1024, r);
          {
            std::string per_ssd;
            for (int i = 0; i < num_ssd; i++) {
              char b[32];
              snprintf(b, sizeof(b), "%ld, ", rds[i]);
              per_ssd += b;
            }
            INFO("IOPS: {}", per_ssd);
          }

          long idle_cur = 0;
          for (int k = 0; k < num_ssd * RUNNERS_PER_SSD; k++)
            idle_cur += runner_stat[k].idle.load(std::memory_order_relaxed);
          long val = idle_cur - last_idle;
          last_idle = idle_cur;
          INFO("Idle cnt: {}", val);

          std::string occupancy;
          for (auto& ssd_q: submit_queue) {
            int ssd_total = 0;
            for (auto& q: ssd_q) {
              for (auto& sq: q->q) {
                auto head = sq->head.load();
                auto tail = sq->tail.load();
                int size;
                if (head <= tail) {
                  size = tail - head;
                } else {
                  size = tail - head + sq->cap;
                }
                ssd_total += size;
              }
            }
            char b[32];
            snprintf(b, sizeof(b), "%d, ", ssd_total);
            occupancy += b;
          }
          INFO("Queue Occupacy: {}", occupancy);

          start = end;
        }
      };
      auto runner = [&](int nid, int rid) {
        const int BATCH_SIZE = 1024;
        const int COPY_PER_ROUND = 8;
        bind_core((nid * RUNNERS_PER_SSD + rid) * 2 + 3);
        INFO("TID: {} core {} (ssd {} runner {})", gettid(), sched_getcpu(),
             nid, rid);

        std::vector<Ctx> ctxs(BATCH_SIZE);
        Queue<Ctx*> idle_queue(BATCH_SIZE), wait_queue(BATCH_SIZE);

        char* buff = (char*) spdk_dma_zmalloc(BATCH_SIZE * PG_SIZE, PG_SIZE, nullptr);

        for (int i = 0; i < BATCH_SIZE; i++) {
          int id = i;
          ctxs[i].ns_id = nid;
          ctxs[i].qp_id = rid;
          ctxs[i].wait_queue = &wait_queue;
          ctxs[i].idle_queue = &idle_queue;
          ctxs[i].stat = &runner_stat[nid * RUNNERS_PER_SSD + rid];
          ctxs[i].ctx = this;
          ctxs[i].buffer = buff + i * PG_SIZE;
          ctxs[i].cid = 0;
          ctxs[i].r = i;
          ctxs[i].idle_queue->push(&ctxs[i]);
        }

        while(!finished.load()) {

          while(!wait_queue.empty()) {
            auto c = wait_queue.pop();
            if (!submit(c)) {
              break;
            }
          }

          spdk->PollCompleteQueue(nid, rid);

          {
            Req cp;
            for (int n = 0; n < COPY_PER_ROUND &&
                            copy_queue[nid][rid]->pop(cp); n++) {
              memcpy(cp.dst, cp.src, PG_SIZE);
              if (ready[cp.cid].v.fetch_sub(1) == 1) fail[nid]++;
            }
          }

          long r;
          void* dst;
          int tid;

          while (!idle_queue.empty() && find_ready(nid, rid, tid, r, dst)) {
            auto c = idle_queue.pop();
            c->cid = tid;
            c->r = r;
            c->buffer = dst;
            submit(c);
          }
        }
      };
      worker.emplace_back(monitor);
      for (int i = 0; i < num_ssd; i++) {
        for (int r = 0; r < RUNNERS_PER_SSD; r++) {
          worker.emplace_back(runner, i, r);
        }
      }
    }

    uint8_t* create_buffer(int64_t size) override {
      return (uint8_t *)spdk_dma_zmalloc_socket(sizeof(uint8_t) * size,
                                                PAGE_SIZE, NULL, 1);
    }

    void destroy_buffer(uint8_t* buf) override {
      spdk_free(buf);
    }
  };

  std::shared_ptr<IndexLoader>
  create_spdk_loader(const std::vector<std::string> &ssds, int queue_cap,
                     int thread_cnt, int ctx_cnt) {
    std::shared_ptr<SpdkIOImpl> spdk_io =
        std::make_shared<SpdkIOImpl>();
    spdk_io->init(ssds, queue_cap, thread_cnt, ctx_cnt);
    return spdk_io;
  }
}
