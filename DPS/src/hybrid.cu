#include <iostream>
#include <fstream>
#include <cassert>
#include <sstream>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include <thread>
#include <chrono>
#include <atomic>
#include <vector>
#include <utility>
#include <numeric>
#include <string>
#include <map>

#include <sys/time.h>

#include "hybrid.hpp"

#include "common.hpp"
#include "common_cuda.cuh"

#include "nav_graph.hpp"
#include "hyd_task_runner.cuh"

#include "io/interface.hpp"

namespace gustann {

  HybridExecutor::HybridExecutor(const Layout &layout,
                                 const DataType &data_type,
                                 const std::string &fpath,
                                 const HybridExecutorConfig &config)
    : layout_(layout), data_type_(data_type) {
    mini_batch_ = config.mini_batch;
    thread_cnt_ = config.thread_cnt;
    ctx_per_thread_ = config.ctx_per_thread;

    page_expand_mode_ = config.page_expand_mode;
    busy_mode_ = config.busy_mode;
    expand_max_ = config.expand_max;
    never_stage_ = config.never_stage;
    if (page_expand_mode_ == COND_ALL_NODES) {
      INFO("Stepped width: one node up below the threshold, one down above it, "
           "within [1, {}]", (expand_max_ > 0 && expand_max_ < (int) layout_.nodes_per_page)
                                 ? expand_max_ : (int) layout_.nodes_per_page);
    }
    if (never_stage_) {
      INFO("Page staging: never (every width reads the pinned buffer zero-copy)");
    }
    gpu_busy_lo_ = config.gpu_busy_pct;
    gpu_busy_hi_ = (busy_mode_ == BUSY_HYSTERESIS) ? config.gpu_busy_pct_high
                                                   : config.gpu_busy_pct - 1;
    if (page_expand_mode_ == COND_ALL_NODES) {
      if (busy_mode_ == BUSY_HYSTERESIS) {
        INFO("Busy mode: hysteresis, widen below {}%, narrow above {}%, hold in between",
             gpu_busy_lo_, gpu_busy_hi_);
      } else {
        INFO("Busy mode: direct, widen below {}%", gpu_busy_lo_);
      }
    }
    INFO("Page expand mode: {}",
         page_expand_mode_ == ALL_NODES ? "all_nodes"
         : page_expand_mode_ == COND_ALL_NODES
             ? "cond_all_nodes (adaptive width, see EXPAND_MEAN)"
             : "target_only");

    std::vector<int32_t> page_start;
    if (layout_.union_layout) {
      if (config.partition_file.empty()) {
        ERROR("Union layout requires --partition <_partition.bin>");
        exit(-1);
      }
      std::ifstream part(config.partition_file, std::ios::binary);
      if (!part) {
        ERROR("Failed to open partition file: {}", config.partition_file);
        exit(-1);
      }
      uint64_t C = 0, num_pages = 0, nd = 0;
      part.read(reinterpret_cast<char *>(&C), sizeof(uint64_t));
      part.read(reinterpret_cast<char *>(&num_pages), sizeof(uint64_t));
      part.read(reinterpret_cast<char *>(&nd), sizeof(uint64_t));
      if ((int64_t)nd != layout_.num_data) {
        ERROR("Partition nd {} != index num_data {}", nd, layout_.num_data);
        exit(-1);
      }
      layout_.num_pages = (int64_t)num_pages;
      layout_.max_page_nodes = (int64_t)C;
      layout_.max_union = layout_.max_page_nodes * layout_.max_m0;

      {
        std::ifstream umeta(config.partition_file + ".unionmeta",
                            std::ios::binary);
        if (umeta) {
          uint32_t uver = 0, umax = 0;
          umeta.read(reinterpret_cast<char *>(&uver), sizeof(uint32_t));
          umeta.read(reinterpret_cast<char *>(&umax), sizeof(uint32_t));
          if (umeta && uver == 1 && umax > 0 &&
              (int64_t)umax <= layout_.max_union) {
            layout_.max_union = (int64_t)umax;
            INFO("union meta: using observed max_union={}", umax);
          }
        } else {
          INFO("union meta sidecar not found; using loose max_union bound");
        }
      }

      page_start.resize(num_pages);
      uint32_t running = 0;
      for (uint64_t p = 0; p < num_pages; p++) {
        uint32_t s = 0;
        part.read(reinterpret_cast<char *>(&s), sizeof(uint32_t));
        page_start[p] = (int32_t)running;
        part.seekg((std::streamoff)s * sizeof(uint32_t), std::ios::cur);
        running += s;
      }
      if ((int64_t)running != layout_.num_data) {
        ERROR("Partition page sizes sum {} != num_data {}", running,
              layout_.num_data);
        exit(-1);
      }
      h_new_id2page_.resize(layout_.num_data);
      part.read(reinterpret_cast<char *>(h_new_id2page_.data()),
                sizeof(int32_t) * layout_.num_data);
      if (!part) {
        ERROR("Failed to read new_id2page from partition file");
        exit(-1);
      }
      INFO("UNION partition loaded: num_pages={}, max_page_nodes={}, "
           "max_union={}",
           layout_.num_pages, layout_.max_page_nodes, layout_.max_union);

      CHECK_CUDA(cudaMalloc(&d_new_id2page_, sizeof(int32_t) * layout_.num_data));
      CHECK_CUDA(cudaMalloc(&d_page_start_, sizeof(int32_t) * layout_.num_pages));
      CHECK_CUDA(cudaMemcpy(d_new_id2page_, h_new_id2page_.data(),
                            sizeof(int32_t) * layout_.num_data,
                            cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_page_start_, page_start.data(),
                            sizeof(int32_t) * layout_.num_pages,
                            cudaMemcpyHostToDevice));
    }

    FILE *input = fopen(fpath.c_str(), "rb");
    if (!input) {
      ERROR("Failed to open index file: {}", fpath);
      exit(-1);
    }

    long enter_page = layout_.union_layout
                          ? (long)h_new_id2page_[layout_.enter_point]
                          : (layout_.enter_point / layout_.nodes_per_page);
    starter_ = new uint8_t[PAGE_SIZE];
    fseek(input, (long) PAGE_SIZE * (enter_page + 1), SEEK_SET);
    size_t sr = fread((char *)starter_, sizeof(char), PAGE_SIZE, input);
    (void) sr;

    build_page_cache(config, fpath, input);

    fclose(input);

    if (config.use_backend == HybridExecutorConfig::SPDK) {
#ifdef USE_SPDK
      const auto& ssds = config.ssd_lists;
      if (ssds.empty()) {
        ERROR("NO SSD IN USE!");
        exit(-1);
      }
      loader_ = create_spdk_loader(ssds, mini_batch_ * ctx_per_thread_,
                                   thread_cnt_, thread_cnt_ * ctx_per_thread_);
#else
      ERROR("SPDK Not Supported! Please recompile with `cmake "
            "-DGUSTANN_USE_SPDK=ON`");
      exit(-1);
#endif
    } else if (config.use_backend == HybridExecutorConfig::MEMORY) {
      loader_ = create_mem_loader_sync(fpath.c_str(), layout_.num_pages);
    } else {
      ERROR("Wrong IO Backend setting!");
      exit(-1);
    }

  }

  void HybridExecutor::build_page_cache(const HybridExecutorConfig &config,
                                        const std::string &fpath, FILE *index_fp) {
    if (config.cache_percent <= 0.0 && config.gpu_cache_percent <= 0.0) {
      INFO("hot-page cache disabled (both cache percents are 0)");
      return;
    }
    const std::string f = config.partition_file + ".pageindeg";
    std::ifstream in(f, std::ios::binary);
    if (!in) {
      INFO("page-indeg sidecar not found ({}); caching disabled", f);
      return;
    }
    uint32_t version = 0, num_pages = 0;
    in.read(reinterpret_cast<char *>(&version), sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&num_pages), sizeof(uint32_t));
    if (!in || version != 1 || (int64_t)num_pages != layout_.num_pages) {
      INFO("page-indeg sidecar mismatch (ver={}, pages={} vs {}); caching disabled",
           version, num_pages, layout_.num_pages);
      return;
    }
    std::vector<uint32_t> indeg(num_pages);
    in.read(reinterpret_cast<char *>(indeg.data()), sizeof(uint32_t) * num_pages);
    if (!in) { INFO("failed to read page-indeg; caching disabled"); return; }

    int64_t n_gpu = (int64_t)(config.gpu_cache_percent / 100.0 * num_pages);
    int64_t n_dram = (int64_t)(config.cache_percent / 100.0 * num_pages);
    if (n_gpu < 0) n_gpu = 0;
    if (n_dram < 0) n_dram = 0;
    int64_t n_cache = n_gpu + n_dram;
    if (n_cache <= 0) { INFO("cache percents too small; caching disabled"); return; }
    if (n_cache > (int64_t)num_pages) {
      n_cache = num_pages;
      if (n_gpu > n_cache) n_gpu = n_cache;
      n_dram = n_cache - n_gpu;
    }

    std::vector<uint32_t> order(num_pages);
    for (uint32_t i = 0; i < num_pages; i++) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + n_cache, order.end(),
                      [&](uint32_t a, uint32_t b) { return indeg[a] > indeg[b]; });

    page_cache_slot_.assign(num_pages, -1);
    page_cache_.resize((size_t)n_dram * PAGE_SIZE);
    if (n_gpu > 0) {
      CHECK_CUDA(cudaMalloc(&d_page_cache_, (size_t)n_gpu * PAGE_SIZE));
    }

    const int64_t kStagePages = 4096;
    std::vector<uint8_t> stage;
    if (n_gpu > 0) stage.resize((size_t)kStagePages * PAGE_SIZE);
    int64_t staged = 0;

    for (int64_t s = 0; s < n_cache; s++) {
      uint32_t pg = order[s];
      page_cache_slot_[pg] = (int32_t)s;
      std::fseek(index_fp, (long)PAGE_SIZE * ((long)pg + 1), SEEK_SET);
      const bool to_gpu = (s < n_gpu);
      uint8_t *dst = to_gpu
                         ? stage.data() + (size_t)staged * PAGE_SIZE
                         : page_cache_.data() + (size_t)(s - n_gpu) * PAGE_SIZE;
      size_t got = std::fread(dst, 1, PAGE_SIZE, index_fp);
      if (got != (size_t)PAGE_SIZE) {
        ERROR("failed to read page {} into cache", pg);
        exit(-1);
      }
      if (to_gpu) {
        staged++;
        if (staged == kStagePages || s == n_gpu - 1) {
          CHECK_CUDA(cudaMemcpy(d_page_cache_ + (size_t)(s + 1 - staged) * PAGE_SIZE,
                                stage.data(), (size_t)staged * PAGE_SIZE,
                                cudaMemcpyHostToDevice));
          staged = 0;
        }
      }
    }
    num_gpu_cached_pages_ = n_gpu;
    num_cached_pages_ = n_cache;
    INFO("hot-page cache: {} / {} pages pinned ({:.2f}%)",
         n_cache, num_pages, 100.0 * n_cache / num_pages);
    INFO("  GPU tier : {} pages ({:.2f}%), {} MB device -- hit costs no CPU copy "
         "and no PCIe transfer",
         n_gpu, 100.0 * n_gpu / num_pages,
         (double)n_gpu * PAGE_SIZE / (1024.0 * 1024.0));
    INFO("  DRAM tier: {} pages ({:.2f}%), {} MB host -- hit avoids the SSD read "
         "but costs a 4KB CPU copy",
         n_dram, 100.0 * n_dram / num_pages,
         (double)page_cache_.size() / (1024.0 * 1024.0));
  }

  void HybridExecutor::search(const float *qdata, int num_queries, int topk,
                             int ef_search, int *nns, float *distances, int *found_cnt,
                              PQSearch *pq_, NavGraph *nav_
                             ) {
    int batch_cnt = mini_batch_ * thread_cnt_ * ctx_per_thread_;
    CHECK_CUDA(cudaHostRegister((void*)qdata, sizeof(float) * num_queries * layout_.num_dims, cudaHostRegisterDefault));

    if (pq_) {
      pq_->init_device(layout_.num_dims, layout_.num_data, batch_cnt,
                       ef_search);
    } else {
      ERROR("PQ is not inited!");
      throw;
    }

    std::atomic<int> tot_reads(0);
    std::vector<std::vector<std::pair<double, double>>> thread_batch_times(thread_cnt_);
    std::atomic<long long> tot_cache_hits(0);
    std::atomic<long long> tot_cache_hits_gpu(0);

    int* start_pts = new int [num_queries];
    memset(start_pts, -1, sizeof(int) * num_queries);

    std::atomic<unsigned long long> tot_poll_io_wait(0), tot_poll_gpu_wait(0);
    std::atomic<unsigned long long> tot_poll_advance(0);
    std::atomic<unsigned long long> tot_poll_starved(0);
    struct alignas(64) PaddedCount {
      std::atomic<int> v{0};
    };
    std::vector<PaddedCount> gpu_stage_cnt(thread_cnt_);
    std::vector<PaddedCount> io_stage_cnt(thread_cnt_);
    const bool need_census = (page_expand_mode_ == COND_ALL_NODES);
#ifdef PIPELINE_PROBE
    double t_sample_total = 0.0, t_gpu_idle = 0.0;
    double t_w_gpu = 0.0, t_w_io = 0.0;
    std::atomic<bool> sampler_stop(false);
#endif
#ifdef PIPELINE_PROBE
    const int gpu_hist_bins = thread_cnt_ * ctx_per_thread_ + 1;
    std::vector<std::atomic<unsigned long long>> gpu_stage_hist(gpu_hist_bins);
    for (auto &h : gpu_stage_hist) h.store(0, std::memory_order_relaxed);
#endif
#ifdef PIPELINE_PROBE
    std::vector<std::vector<std::pair<double, int>>> timelines(thread_cnt_);
#endif
#ifdef PIPELINE_PROBE
    const int kSpreadBins = 257;
    std::vector<std::atomic<unsigned long long>> iter_spread(kSpreadBins);
    for (auto &b : iter_spread) b.store(0, std::memory_order_relaxed);
    std::vector<std::vector<unsigned long long>> ctx_io_wait(thread_cnt_);
    std::vector<std::vector<double>> ctx_io_time(thread_cnt_), ctx_gpu_time(thread_cnt_);
    const int kIterBuckets = TaskRunner::kIterBuckets;
    std::vector<std::atomic<unsigned long long>> io_by_iter(kIterBuckets), adv_by_iter(kIterBuckets);
    for (int i = 0; i < kIterBuckets; i++) {
      io_by_iter[i].store(0, std::memory_order_relaxed);
      adv_by_iter[i].store(0, std::memory_order_relaxed);
    }
#endif

    std::atomic<unsigned long long> tot_exp_sum(0), tot_exp_cnt(0);
    std::vector<std::atomic<unsigned long long>> tot_exp_hist(TaskRunner::kExpHist);
    std::vector<double> thread_gpu_time(thread_cnt_, 0.0);
    std::vector<double> thread_ssd_time(thread_cnt_, 0.0);
    std::vector<double> thread_res_time(thread_cnt_, 0.0);
    std::vector<double> thread_fin_time(thread_cnt_, 0.0);
    std::vector<double> thread_load_sum(thread_cnt_, 0.0);
    std::vector<double> thread_load_cnt(thread_cnt_, 0.0);
    std::vector<double> thread_wide_cnt(thread_cnt_, 0.0);
    std::vector<double> thread_hold_cnt(thread_cnt_, 0.0);
    std::vector<double> thread_active(thread_cnt_, 0.0);

    std::atomic<int> cur(0);
    auto worker = [&](int threadid) {
      bind_core(loader_->worker_core(threadid));

      bool finished = false;
      int tot_task = 0;
      std::vector<TaskRunner> tasks;
      for (int i = 0; i < ctx_per_thread_; i++) {
        tasks.emplace_back(threadid, threadid * ctx_per_thread_ + i,
                           mini_batch_, (int)layout_.num_dims, topk,
                           layout_.num_data, (int)layout_.max_m0, ef_search,
                           (int)layout_.enter_point, starter_, pq_,
                           (int)layout_.nodes_per_page, (int)layout_.node_size,
                           (int)layout_.data_size, data_type_, loader_, nav_,
                           page_expand_mode_,
                           layout_.union_layout, (int)layout_.union_header_bytes,
                           (int)layout_.max_page_nodes, (int)layout_.max_union,
                           d_new_id2page_, d_page_start_,
                           layout_.union_layout ? h_new_id2page_.data() : nullptr,
                           num_cached_pages_ > 0 ? page_cache_.data() : nullptr,
                           num_cached_pages_ > 0 ? page_cache_slot_.data() : nullptr,
                           layout_.num_pages,
                           d_page_cache_, num_gpu_cached_pages_,
                           gpu_busy_lo_, gpu_busy_hi_, expand_max_, never_stage_);
      }
      double t0 = elapsed();
      for (auto &task : tasks) task.open_idle();
      unsigned long long wd_last_adv = ~0ull;
      double wd_last_time = 0.0;
      unsigned wd_tick = 0;
      unsigned long long sweeps = 0;
      int prev_gpu = 0;
      double load_sum = 0.0, load_cnt = 0.0, wide_cnt = 0.0, hold_cnt = 0.0;
      INFO("Thread {} started", threadid);

      while(!finished) {
        finished = true;
        const unsigned long long this_sweep = sweeps++;
        int gpu_load_pct = -1;
        if (need_census && this_sweep > 0) {
          gpu_load_pct = 100 * prev_gpu / ctx_per_thread_;
        }
        if (gpu_load_pct >= 0) {
          load_sum += gpu_load_pct;
          load_cnt += 1.0;
          if (gpu_load_pct < gpu_busy_lo_) wide_cnt += 1.0;
          else if (gpu_load_pct <= gpu_busy_hi_) hold_cnt += 1.0;
        }
        int my_gpu = 0;
#ifdef PIPELINE_PROBE
        int my_io = 0;
        int it_lo = 1 << 30, it_hi = -1;
        for (auto& task: tasks) {
          if (task.in_io_stage()) my_io++;
          if (task.in_gpu_stage() || task.in_io_stage()) {
            const int it = task.iter();
            if (it < it_lo) it_lo = it;
            if (it > it_hi) it_hi = it;
          }
        }
        gpu_stage_cnt[threadid].v.store(prev_gpu, std::memory_order_relaxed);
        io_stage_cnt[threadid].v.store(my_io, std::memory_order_relaxed);
        int gpu_busy_ctx = 0;
        for (auto &g : gpu_stage_cnt)
          gpu_busy_ctx += g.v.load(std::memory_order_relaxed);
        if (it_hi >= 0) {
          int sp = it_hi - it_lo;
          if (sp >= kSpreadBins) sp = kSpreadBins - 1;
          iter_spread[sp].fetch_add(1, std::memory_order_relaxed);
        }
        {
          int sum = gpu_busy_ctx;
          if (sum < 0) sum = 0;
          if (sum >= gpu_hist_bins) sum = gpu_hist_bins - 1;
          gpu_stage_hist[sum].fetch_add(1, std::memory_order_relaxed);
        }
#endif
        if ((++wd_tick & 0xFFF) == 0) {
          unsigned long long adv = 0;
          for (auto& task: tasks) adv += task.poll_advance_;
          const double now = elapsed();
          if (adv != wd_last_adv) {
            wd_last_adv = adv;
            wd_last_time = now;
          } else if (wd_last_time > 0 && now - wd_last_time > 60.0) {
            ERROR("WATCHDOG: thread {} saw no state transition for {:.1f}s. "
                  "cur={} / {} queries, tot_task={}", threadid,
                  now - wd_last_time, cur.load(), num_queries, tot_task);
            for (auto& task: tasks) {
              ERROR("  ctx {}: state {}, iter {}, qcnt {}, io_wait {}, gpu_wait {}",
                    task.ctx_id(), task.state_name(), task.iter(),
                    task.query_count(), task.poll_io_wait_, task.poll_gpu_wait_);
            }
            ERROR("WATCHDOG: aborting so the state above is not lost.");
            std::abort();
          }
        }
        for (auto& task: tasks) {
          if (task.in_gpu_stage()) my_gpu++;
          if (task.update_state(gpu_load_pct)) {
            if (cur.load() < num_queries) {
              int qstart = cur.fetch_add(mini_batch_);
              int qend = std::min(qstart + mini_batch_, num_queries);
              int qcnt = qend - qstart;
              if (qstart < num_queries) {
#ifdef CACHE_START
                for (int i = qstart; i < qend; i++) {
                  if (start_pts[i % 10000] != -1) {
                    start_pts[i] = start_pts[i % 10000];
                  }
                }
#endif
                task.init_query(qdata + (int64_t) qstart * layout_.num_dims, qcnt,
                                nns + qstart * topk,
                                distances + qstart * topk,
                                found_cnt + qstart,
                                start_pts + qstart);
                finished = false;
              }
              tot_task += qcnt;
            } else {
              tot_poll_starved.fetch_add(1, std::memory_order_relaxed);
            }
          } else {
            finished = false;
          }
        }
        prev_gpu = my_gpu;
      }

      double tot_gpu = 0;
      double tot_ssd = 0;
      double tot_res = 0;
      double tot_fin = 0;

      double tot_init_issue = 0;
      double tot_gpu_issue = 0;
      double tot_ssd_issue = 0;
      double tot_fin_issue = 0;

      double tot_cache_copy = 0;
      double tot_lat = 0;
      int cnt_batch = 0;
#ifdef LOAD_PROBE
      std::vector<std::vector<double>> round_probe;
      std::map<std::pair<int, int>, int> tot_freq;
#endif
      for (auto& task: tasks) {
        tot_poll_io_wait.fetch_add(task.poll_io_wait_);
        tot_poll_gpu_wait.fetch_add(task.poll_gpu_wait_);
        tot_poll_advance.fetch_add(task.poll_advance_);
        tot_exp_sum.fetch_add(task.exp_sum_);
        tot_exp_cnt.fetch_add(task.exp_cnt_);
        for (int w = 0; w < TaskRunner::kExpHist; w++) {
          if (task.exp_hist_[w]) tot_exp_hist[w].fetch_add(task.exp_hist_[w]);
        }
#ifdef PIPELINE_PROBE
        ctx_io_wait[threadid].push_back(task.poll_io_wait_);
        ctx_io_time[threadid].push_back(task.time_ssd);
        ctx_gpu_time[threadid].push_back(task.time_gpu);
        for (int b = 0; b < kIterBuckets; b++) {
          io_by_iter[b].fetch_add(task.io_wait_by_iter_[b], std::memory_order_relaxed);
          adv_by_iter[b].fetch_add(task.adv_by_iter_[b], std::memory_order_relaxed);
        }
        for (size_t bi = 0; bi < task.batch_done_.size(); bi++) {
          timelines[threadid].emplace_back(task.batch_done_[bi],
                                           task.batch_qcnt_[bi]);
        }
#endif
        tot_reads.fetch_add(task.num_reads);
        tot_cache_hits.fetch_add(task.cache_hits_);
        tot_cache_hits_gpu.fetch_add(task.cache_hits_gpu_);
        task.close_open_intervals();
        tot_gpu += task.time_gpu;
        tot_ssd += task.time_ssd;
        tot_res += task.time_res;
        tot_fin += task.time_fin;

        tot_init_issue += task.time_init_issue;
        tot_gpu_issue += task.time_gpu_issue;
        tot_ssd_issue += task.time_ssd_issue;
        tot_fin_issue += task.time_fin_issue;
        tot_cache_copy += task.time_cache_copy;
        tot_lat += task.latency;
        cnt_batch += task.cnt_query;
        thread_batch_times[threadid].insert(thread_batch_times[threadid].end(),
                                            task.batch_times_.begin(),
                                            task.batch_times_.end());
#ifdef LOAD_PROBE
        for (int i = 0; i < (int) task.ssd_overall.size(); i++) {
          if (i == (int) round_probe.size()) {
            round_probe.push_back(std::vector<double>(task.sample_ssd));
          }
          for (int j = 0; j < task.sample_ssd; j++) {
            round_probe[i][j] += task.ssd_overall[i][j];
          }
        }
        for (auto x: task.freq) {
          tot_freq[x.first] += x.second;
        }
#endif
      }
      thread_gpu_time[threadid] = tot_gpu;
      thread_ssd_time[threadid] = tot_ssd;
      thread_res_time[threadid] = tot_res;
      thread_fin_time[threadid] = tot_fin;
      thread_load_sum[threadid] = load_sum;
      thread_load_cnt[threadid] = load_cnt;
      thread_wide_cnt[threadid] = wide_cnt;
      thread_hold_cnt[threadid] = hold_cnt;
      double t1 = elapsed();
      thread_active[threadid] = t1 - t0;
      INFO("Thread {}: {} / {} s, {} queries in {} s, {} qps",
           threadid, tot_gpu, tot_ssd, tot_task, t1 - t0, tot_task / (t1 - t0));
      INFO("Thread {}: Init {}, GPU {}, SSD {}, FIN {}",
           threadid, tot_init_issue, tot_gpu_issue, tot_ssd_issue, tot_fin_issue);
      INFO("Thread {}: CacheCopy {} s ({:.1f}% of wall) -- CPU cost of serving "
           "hits from DRAM; compare across cache_percent",
           threadid, tot_cache_copy,
           (t1 - t0) > 0 ? 100.0 * tot_cache_copy / (t1 - t0) : 0.0);
      REPORT("CACHECOPY{} {:.6f}", threadid, tot_cache_copy);
      INFO("Thread {}: Latency {} ms",
           threadid, tot_lat / cnt_batch * 1000);
      REPORT("LAT{} {:.6f}", threadid, tot_lat / cnt_batch * 1000);
#ifdef LOAD_PROBE
      int tot_r = round_probe.size();
      for (int i = 0; i < tot_r; i++) {
        printf("%lf ", round_probe[i].front() / cnt_batch);
      }
      printf("\n");
      for (int i = 0; i < tot_r; i++) {
        printf("%lf ", round_probe[i].back() / cnt_batch);
      }
      printf("\n");
      std::map<int, std::vector<int>> g;
      for (auto x: tot_freq) {
        g[x.first.first].push_back(x.second);
      }
      int y = 0;
      for (auto &x: g) {
        auto &v = x.second;
        std::sort(v.begin(), v.end());
        std::reverse(v.begin(), v.end());
        printf("%d\t%d\t%lu\n", v[0], v[(v.size() - 1) / 2], v.size());
        if (y++ < 3) {
          const int G = 50;
          for (int i = 0; i < G; i++) {
            printf("%d ", v[i * v.size() / G]);
          }

          printf("%d \n", v.back());
          const int X = 500;
          const int Y = 50;
          for (int i = 0; i <= Y; i++) {
            printf("%d ", v[i * v.size() / X]);
          }
          printf("%d\n", v.back());
        }

      }
#endif
    };

    std::vector<std::thread> th;
    CHECK_CUDA(cudaDeviceSynchronize());
    double start = elapsed();
#ifdef PIPELINE_PROBE
    std::thread sampler([&]() {
      bind_core(loader_->worker_core(thread_cnt_));
      double prev = elapsed();
      while (!sampler_stop.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        const double now = elapsed();
        const double dt = now - prev;
        prev = now;
        if (dt <= 0) continue;
        int g = 0, io = 0;
        for (int k = 0; k < thread_cnt_; k++) {
          g += gpu_stage_cnt[k].v.load(std::memory_order_relaxed);
          io += io_stage_cnt[k].v.load(std::memory_order_relaxed);
        }
        t_sample_total += dt;
        t_w_gpu += dt * g;
        t_w_io += dt * io;
        if (g == 0) t_gpu_idle += dt;
      }
    });
#endif
    for (int i = 0; i < thread_cnt_; i++) {
      th.emplace_back(worker, i);
    }

    for (int i = 0; i < thread_cnt_; i++) {
      th[i].join();
    }
#ifdef PIPELINE_PROBE
    sampler_stop.store(true, std::memory_order_relaxed);
    sampler.join();
#endif
    CHECK_CUDA(cudaDeviceSynchronize());
    double end = elapsed();
    DEBUG("End Search");
    INFO("Use time: {}", end - start);
    {
      double total_qps = (end - start) > 0 ? num_queries / (end - start) : 0.0;
      INFO("Total QPS: {} ({} queries / {} s, all threads)",
           total_qps, num_queries, end - start);
      REPORT("QPS {:.6f}", total_qps);
    }
    {
      double gpu_ctx = 0.0, ssd_ctx = 0.0, res_ctx = 0.0, fin_ctx = 0.0;
      double sum_active = 0.0;
      for (int i = 0; i < thread_cnt_; i++) {
        const double w = thread_active[i];
        sum_active += w;
        if (w <= 0) continue;
        gpu_ctx += thread_gpu_time[i] / w;
        ssd_ctx += thread_ssd_time[i] / w;
        res_ctx += thread_res_time[i] / w;
        fin_ctx += thread_fin_time[i] / w;
      }
      const double wall = end - start;
      const double mean_active = thread_cnt_ ? sum_active / thread_cnt_ : 0.0;
      const int total_ctx = thread_cnt_ * ctx_per_thread_;
      const double pc = total_ctx ? 100.0 / total_ctx : 0.0;
      INFO("Mean contexts per stage, of {} total (search window {:.3f}s of {:.3f}s "
           "wall; the rest is context setup, joins and the final sync):",
           total_ctx, mean_active, wall);
      INFO("  GPU  (Q_INIT+Q_GPU) {:8.2f}  {:6.2f}%", gpu_ctx, gpu_ctx * pc);
      INFO("  SSD  (Q_SSD)        {:8.2f}  {:6.2f}%", ssd_ctx, ssd_ctx * pc);
      INFO("  RES  (Q_RES copy)   {:8.2f}  {:6.2f}%", res_ctx, res_ctx * pc);
      INFO("  IDLE (Q_FIN wait)   {:8.2f}  {:6.2f}%", fin_ctx, fin_ctx * pc);
      const double acc = gpu_ctx + ssd_ctx + res_ctx + fin_ctx;
      INFO("  accounted           {:8.2f}  {:6.2f}%  (must be ~100%)", acc, acc * pc);
      const int num_batches = mini_batch_ > 0
                                  ? (num_queries + mini_batch_ - 1) / mini_batch_
                                  : 0;
      if (num_batches < total_ctx) {
        INFO("  NOTE: {} queries / batch {} = {} batches, but {} contexts are "
             "provisioned, so at most {} can ever be busy. Raise the query count or "
             "lower -B to use them; the percentages above are fractions of {}.",
             num_queries, mini_batch_, num_batches, total_ctx, num_batches, total_ctx);
      }
      REPORT("NUM_BATCHES {:.6f}", (double) num_batches);
      REPORT("GPU_STAGE_CTX {:.6f}", gpu_ctx);
      REPORT("SSD_STAGE_CTX {:.6f}", ssd_ctx);
      REPORT("RES_STAGE_CTX {:.6f}", res_ctx);
      REPORT("FIN_STAGE_CTX {:.6f}", fin_ctx);
      REPORT("GPU_STAGE_PCT {:.6f}", gpu_ctx * pc);
      REPORT("SSD_STAGE_PCT {:.6f}", ssd_ctx * pc);
      REPORT("RES_STAGE_PCT {:.6f}", res_ctx * pc);
      REPORT("FIN_STAGE_PCT {:.6f}", fin_ctx * pc);
      REPORT("ACCOUNTED_PCT {:.6f}", acc * pc);
      REPORT("SEARCH_WINDOW_S {:.6f}", mean_active);
      REPORT("WALL_S {:.6f}", wall);
      double ls = 0.0, lc = 0.0, wc = 0.0, hc = 0.0;
      for (int i = 0; i < thread_cnt_; i++) {
        ls += thread_load_sum[i];
        lc += thread_load_cnt[i];
        wc += thread_wide_cnt[i];
        hc += thread_hold_cnt[i];
      }
      if (lc > 0) {
        INFO("Controller saw GPU load {:.2f}% mean over {:.0f} decisions",
             ls / lc, lc);
        if (busy_mode_ == BUSY_HYSTERESIS) {
          INFO("  band [{}, {}]%: widen {:.2f}%, hold {:.2f}%, narrow {:.2f}%",
               gpu_busy_lo_, gpu_busy_hi_, 100.0 * wc / lc, 100.0 * hc / lc,
               100.0 * (lc - wc - hc) / lc);
        } else {
          INFO("  threshold {}%: widen {:.2f}%, narrow {:.2f}%",
               gpu_busy_lo_, 100.0 * wc / lc, 100.0 * (lc - wc) / lc);
        }
        REPORT("CTRL_LOAD_MEAN {:.6f}", ls / lc);
        REPORT("CTRL_WIDE_PCT {:.6f}", 100.0 * wc / lc);
        REPORT("CTRL_HOLD_PCT {:.6f}", 100.0 * hc / lc);
        REPORT("CTRL_NARROW_PCT {:.6f}", 100.0 * (lc - wc - hc) / lc);
      }
    }
#ifdef PIPELINE_PROBE
    {
      const unsigned long long io_w = tot_poll_io_wait.load();
      const unsigned long long gpu_w = tot_poll_gpu_wait.load();
      const unsigned long long adv = tot_poll_advance.load();
      const unsigned long long starv = tot_poll_starved.load();
      const unsigned long long polls = io_w + gpu_w + adv;
      const double pc = polls ? 100.0 / (double)polls : 0.0;
      INFO("Poll census: {} polls -- {:.2f}% waiting on IO, {:.2f}% waiting on GPU, "
           "{:.2f}% advanced a state ({} starved polls: ready but no queries left)",
           polls, io_w * pc, gpu_w * pc, adv * pc, starv);
      REPORT("POLL_IO_WAIT_PCT {:.6f}", io_w * pc);
      REPORT("POLL_GPU_WAIT_PCT {:.6f}", gpu_w * pc);
      REPORT("POLL_STARVED {}", starv);

      unsigned long long samples = 0, weighted = 0;
      for (int i = 0; i < gpu_hist_bins; i++) {
        const unsigned long long c = gpu_stage_hist[i].load();
        samples += c;
        weighted += c * (unsigned long long)i;
      }
      const unsigned long long zero = gpu_stage_hist[0].load();
      const double zero_pct = samples ? 100.0 * (double)zero / (double)samples : 0.0;
      const double mean_gpu = samples ? (double)weighted / (double)samples : 0.0;
      INFO("GPU-stage contexts (sweep-weighted): mean {:.2f} of {} in flight, "
           "{:.2f}% of sweeps had ZERO", mean_gpu,
           thread_cnt_ * ctx_per_thread_, zero_pct);
      REPORT("GPU_STAGE_MEAN {:.6f}", mean_gpu);
      REPORT("GPU_STAGE_ZERO_PCT {:.6f}", zero_pct);

      if (t_sample_total > 0) {
        const double idle_pct = 100.0 * t_gpu_idle / t_sample_total;
        const double gpu_mean_t = t_w_gpu / t_sample_total;
        const double io_mean_t = t_w_io / t_sample_total;
        INFO("TIME-weighted stage occupancy over {:.3f}s sampled: GPU-stage contexts "
             "{:.2f}, IO-stage contexts {:.2f}, ratio GPU:IO {:.3f}; GPU idle "
             "{:.2f}% of the time",
             t_sample_total, gpu_mean_t, io_mean_t,
             io_mean_t > 0 ? gpu_mean_t / io_mean_t : 0.0, idle_pct);
        REPORT("T_GPU_CTX {:.6f}", gpu_mean_t);
        REPORT("T_IO_CTX {:.6f}", io_mean_t);
        REPORT("T_GPU_IDLE_PCT {:.6f}", idle_pct);

        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        const int deg_stride = ((int)layout_.max_m0 + 31) / 32 * 32;
        const int tpb = (page_expand_mode_ == TARGET_ONLY)
                            ? deg_stride
                            : (int)layout_.nodes_per_page * deg_stride;
        const double slots = (double)prop.multiProcessorCount *
                             prop.maxThreadsPerMultiProcessor;
        const double per_ctx = (double)mini_batch_ * tpb;
        const double sat = per_ctx > 0 ? slots / per_ctx : 0.0;
        INFO("Kernel geometry: {} blocks x {} threads = {:.0f} threads per context; "
             "GPU has {:.0f} thread slots ({} SMs) -> {:.2f} contexts saturate it. "
             "Time-weighted GPU load = {:.2f}x saturation",
             mini_batch_, tpb, per_ctx, slots, prop.multiProcessorCount, sat,
             sat > 0 ? gpu_mean_t / sat : 0.0);
        REPORT("SAT_CONTEXTS {:.6f}", sat);
        REPORT("GPU_LOAD_X {:.6f}", sat > 0 ? gpu_mean_t / sat : 0.0);
      }

      std::vector<std::pair<double, int>> tl;
      for (auto &v : timelines) tl.insert(tl.end(), v.begin(), v.end());
      std::sort(tl.begin(), tl.end());
      const int slots = thread_cnt_ * ctx_per_thread_;
      const double gens = slots ? (double)tl.size() / (double)slots : 0.0;
      INFO("Pipeline: {} batches over {} slots (B={}, T={}, C={}) = {:.2f} "
           "generations", tl.size(), slots, mini_batch_, thread_cnt_,
           ctx_per_thread_, gens);
      REPORT("BATCHES {}", tl.size());
      REPORT("GENERATIONS {:.6f}", gens);
      const size_t lo = slots, hi = tl.size() > (size_t)slots ? tl.size() - slots : 0;
      const bool enough_batches = (int)tl.size() > 4 * slots;
      const double span = hi > lo ? tl[hi - 1].first - tl[lo].first : 0.0;
      const bool enough_span = span >= 0.25 * (end - start);
      if (enough_batches && enough_span) {
        long long q = 0;
        for (size_t i = lo; i < hi; i++) q += tl[i].second;
        const double sq = (double)q / span;
        INFO("Steady-state QPS: {} ({} queries over {} s, first and last generation "
             "dropped)", sq, q, span);
        REPORT("QPS_STEADY {:.6f}", sq);
      } else {
        WARN("Cannot isolate a steady state: {:.2f} generations, surviving window "
             "{:.3f}s of {:.3f}s total. The run is mostly pipeline ramp-up and drain, "
             "so the headline QPS is a transient. Raise R or lower C.",
             gens, span, end - start);
        REPORT("QPS_STEADY {:.6f}", -1.0);
      }
    }
    {
      unsigned long long sp_n = 0, sp_w = 0, sp_le2 = 0;
      int sp_max = 0;
      for (int i = 0; i < kSpreadBins; i++) {
        const unsigned long long c = iter_spread[i].load();
        sp_n += c; sp_w += c * (unsigned long long)i;
        if (i <= 2) sp_le2 += c;
        if (c && i > sp_max) sp_max = i;
      }
      const double sp_mean = sp_n ? (double)sp_w / (double)sp_n : 0.0;
      INFO("Context iteration spread (max-min over active contexts): mean {:.2f}, "
           "max {}, {:.2f}% of sweeps within 2 iterations",
           sp_mean, sp_max, sp_n ? 100.0 * (double)sp_le2 / (double)sp_n : 0.0);
      REPORT("ITER_SPREAD_MEAN {:.6f}", sp_mean);
      REPORT("ITER_SPREAD_MAX {}", sp_max);
      REPORT("ITER_SPREAD_TIGHT_PCT {:.6f}",
             sp_n ? 100.0 * (double)sp_le2 / (double)sp_n : 0.0);

      std::vector<unsigned long long> w;
      for (auto &v : ctx_io_wait) w.insert(w.end(), v.begin(), v.end());
      std::sort(w.begin(), w.end());
      if (!w.empty()) {
        std::vector<double> frac;
        for (size_t t = 0; t < ctx_io_time.size(); t++) {
          for (size_t i = 0; i < ctx_io_time[t].size(); i++) {
            const double den = ctx_io_time[t][i] + ctx_gpu_time[t][i];
            frac.push_back(den > 0 ? ctx_io_time[t][i] / den : 0.0);
          }
        }
        std::sort(frac.begin(), frac.end());
        INFO("Per-context IO skips: min {}, median {}, max {} (max/median {:.2f}x)",
             w.front(), w[w.size() / 2], w.back(),
             w[w.size() / 2] ? (double)w.back() / (double)w[w.size() / 2] : 0.0);
        INFO("Per-context IO time share: min {:.3f}, median {:.3f}, max {:.3f} "
             "(poll-rate independent, unlike the skip counts above)",
             frac.front(), frac[frac.size() / 2], frac.back());
        REPORT("CTX_IO_SKIP_MED {}", w[w.size() / 2]);
        REPORT("CTX_IO_SKIP_MAX {}", w.back());
        REPORT("CTX_IO_FRAC_MED {:.6f}", frac[frac.size() / 2]);
        REPORT("CTX_IO_FRAC_SPREAD {:.6f}", frac.back() - frac.front());
      }

      std::string curve;
      char buf[64];
      const int bw = 16;
      for (int b = 0; b < kIterBuckets; b += bw) {
        unsigned long long io = 0, ad = 0;
        for (int k = b; k < b + bw && k < kIterBuckets; k++) {
          io += io_by_iter[k].load(); ad += adv_by_iter[k].load();
        }
        if (io + ad == 0) continue;
        snprintf(buf, sizeof(buf), "%d:%.0f%% ", b, 100.0 * (double)io / (double)(io + ad));
        curve += buf;
      }
      INFO("IO-stall share by iteration (bucket width {}): {}", bw, curve);
    }
#endif
    if (tot_exp_cnt.load() > 0) {
      const double mean_exp =
          (double)tot_exp_sum.load() / (double)tot_exp_cnt.load();
      INFO("Page expansion width: mean {:.3f} of {} nodes per page over {} fetches",
           mean_exp, layout_.nodes_per_page, tot_exp_cnt.load());
      REPORT("EXPAND_MEAN {:.6f}", mean_exp);
      std::string hist;
      for (int w = 1; w < TaskRunner::kExpHist; w++) {
        const unsigned long long c = tot_exp_hist[w].load();
        if (!c) continue;
        const double pct = 100.0 * (double) c / (double) tot_exp_cnt.load();
        char b[48];
        snprintf(b, sizeof(b), "%d:%.2f%% ", w, pct);
        hist += b;
        REPORT("EXPAND_W{}_PCT {:.6f}", w, pct);
      }
      INFO("Page expansion width distribution: {}", hist);
    }
    INFO("Total reads: {}", tot_reads.load());
    {
      long long dram = tot_cache_hits.load();
      long long gpu = tot_cache_hits_gpu.load();
      long long total = dram + gpu + tot_reads.load();
      INFO("Cache hits: {} / {} page accesses ({:.2f}% hit, SSD reads avoided)",
           dram + gpu, total, total ? 100.0 * (dram + gpu) / total : 0.0);
      INFO("  GPU tier : {} ({:.2f}%) -- no SSD read, no CPU copy, no PCIe",
           gpu, total ? 100.0 * gpu / total : 0.0);
      INFO("  DRAM tier: {} ({:.2f}%) -- no SSD read, but a 4KB CPU copy each",
           dram, total ? 100.0 * dram / total : 0.0);
    }
    REPORT("Time {:.6f}", end - start);
    REPORT("IO {}", tot_reads.load());
    {
      double sum = 0.0;
      size_t n = 0;
      for (const auto &v : thread_batch_times) {
        for (const auto &b : v) {
          sum += b.second - b.first;
          n++;
        }
      }
      const double mean_ms = n ? sum / n * 1000.0 : 0.0;
      INFO("Batch latency: {:.3f} ms mean over {} batches", mean_ms, n);
      REPORT("BATCH_LAT_MS {:.6f}", mean_ms);
      REPORT("BATCH_CNT {}", n);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

  }
}
