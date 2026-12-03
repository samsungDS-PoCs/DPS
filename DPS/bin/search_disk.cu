#include "ssd_search.hpp"
#include "spdlog/spdlog.h"
#include <set>
#include "fstream"
#include "utils.hpp"
#include <argparse/argparse.hpp>

int main(int argc, char **argv) {
  spdlog::set_pattern("[%^%-8l%$] %Y-%m-%d %H:%M:%S [%s:%#] %v");
  spdlog::set_level(spdlog::level::info);

  argparse::ArgumentParser program("search_disk");

  std::string query_file ;
  std::string gt_file;

  std::string data_type;

  int topk = 100;
  int ef_search = 300;

  int thread, batch, ctx_per_thread;
  std::string pq_data;
  int repeat = 20;
  std::string io_backend = "memory";
  std::string page_expand_mode = "target_only";
  std::string log_file;
  int gpu_busy_pct = 33;
  int gpu_busy_pct_high = 33;
  std::string busy_mode = "D";
  int expand_max = 0;
  std::string page_staging = "auto";

  std::string ssd_list_file;

  gustann::GustANNConfig search_config;

  program.add_argument("--query").required().store_into(query_file);
  program.add_argument("--index").required().store_into(search_config.index_file);
  program.add_argument("--ground_truth").store_into(gt_file);
  program.add_argument("--data_type").required().store_into(data_type);
  program.add_argument("--topk").store_into(topk);
  program.add_argument("--ef_search").store_into(ef_search);
  program.add_argument("--pq_data").required().store_into(search_config.pq_file_prefix);
  program.add_argument("--nav_graph").store_into(search_config.nav_graph_prefix);
  program.add_argument("--partition").store_into(search_config.partition_file);
  program.add_argument("--cache_percent").scan<'g', double>()
      .default_value(0.0).store_into(search_config.cache_percent);
  program.add_argument("--gpu_cache_percent").scan<'g', double>()
      .default_value(0.0).store_into(search_config.gpu_cache_percent);

  program.add_argument("--minibatch", "-B").required().store_into(batch);
  program.add_argument("--thread", "-T").required().store_into(thread);
  program.add_argument("--ctx_per_thread", "-C")
      .required()
      .store_into(ctx_per_thread);
  program.add_argument("--ssd_list_file").store_into(ssd_list_file);
  program.add_argument("--io_backend").store_into(io_backend);
  program.add_argument("--page_expand_mode").store_into(page_expand_mode);
  program.add_argument("--log_file").store_into(log_file);
  program.add_argument("--gpu_busy_pct").scan<'i', int>()
      .default_value(33).store_into(gpu_busy_pct);
  program.add_argument("--gpu_busy_pct_high").scan<'i', int>()
      .default_value(33).store_into(gpu_busy_pct_high);
  program.add_argument("--busy_mode").store_into(busy_mode);
  program.add_argument("--expand_max").scan<'i', int>()
      .default_value(0).store_into(expand_max);
  program.add_argument("--page_staging").store_into(page_staging);
  program.add_argument("--repeat", "-R").store_into(repeat);

  try {
    program.parse_args(argc, argv);
  }
  catch (const std::exception& err) {
    std::cerr << err.what() << std::endl;
    std::cerr << program;
    exit(1);
  }

  gustann::init_logging("[%^%-8l%$] %Y-%m-%d %H:%M:%S [%s:%#] %v", log_file);
  if (!log_file.empty()) {
    INFO("Logging to {}", log_file);
  }

  INFO("Query File: {}, Index File: {}, Ground Truth file: {}, Data Type: {}, topk: {}, ef_search: {}", query_file, search_config.index_file, gt_file, data_type, topk, ef_search);

  std::vector<std::string> ssd_lists;
  std::fstream stream(ssd_list_file);
  if (stream) {
    std::string s;
    while(stream >> s) {
      INFO("USE SSD: \"{}\"", s);
      ssd_lists.push_back(s);
    }
  }

  int deviceCount;
  cudaGetDeviceCount(&deviceCount);
  int device;
  for (device = 0; device < deviceCount; ++device) {
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);
    INFO("Device {}({}) has compute capability {}.{}.\n", device,
         deviceProp.name, deviceProp.major, deviceProp.minor);
  }

  gustann::DataType dtype = gustann::FLOAT;
  if (data_type == "float") {

  } else if (data_type == "uint8") {
    dtype = gustann::UINT8;
  } else if (data_type == "int8") {
    dtype = gustann::INT8;
  } else {
    ERROR("unrecognized data type {}", data_type);
    exit(-1);
  }

  gustann::GustANN a(dtype);

  gustann::HybridExecutorConfig hybrid_config;
  hybrid_config.mini_batch = batch;
  hybrid_config.thread_cnt = thread;
  hybrid_config.ctx_per_thread = ctx_per_thread;
  if (io_backend == "memory") {
    INFO("Use Memory Backend");
    hybrid_config.use_backend = gustann::HybridExecutorConfig::MEMORY;
  } else if (io_backend == "spdk") {
    INFO("Use SPDK Backend");
    hybrid_config.use_backend = gustann::HybridExecutorConfig::SPDK;
  } else {
    ERROR("unrecognized io_backend: {}, must be 'memory' or 'spdk'", io_backend);
    exit(-1);
  }
  if (page_expand_mode == "target_only") {
    hybrid_config.page_expand_mode = gustann::TARGET_ONLY;
  } else if (page_expand_mode == "all_nodes") {
    hybrid_config.page_expand_mode = gustann::ALL_NODES;
  } else if (page_expand_mode == "cond_all_nodes") {
    hybrid_config.page_expand_mode = gustann::COND_ALL_NODES;
  } else {
    ERROR("unrecognized page_expand_mode: {}, must be 'target_only', 'all_nodes' or 'cond_all_nodes'", page_expand_mode);
    exit(-1);
  }
  if (expand_max < 0) {
    ERROR("--expand_max must be >= 0 (0 = whole page), got {}", expand_max);
    exit(-1);
  }
  hybrid_config.expand_max = expand_max;
  if (page_staging == "auto") {
    hybrid_config.never_stage = false;
  } else if (page_staging == "never") {
    hybrid_config.never_stage = true;
  } else {
    ERROR("unrecognized page_staging: {}, must be 'auto' or 'never'", page_staging);
    exit(-1);
  }
  if (busy_mode == "D" || busy_mode == "d") {
    hybrid_config.busy_mode = gustann::BUSY_DIRECT;
  } else if (busy_mode == "H" || busy_mode == "h") {
    hybrid_config.busy_mode = gustann::BUSY_HYSTERESIS;
    if (gpu_busy_pct_high < gpu_busy_pct) {
      ERROR("--busy_mode H needs --gpu_busy_pct_high ({}) >= --gpu_busy_pct ({})",
            gpu_busy_pct_high, gpu_busy_pct);
      exit(-1);
    }
  } else {
    ERROR("unrecognized busy_mode: {}, must be 'D' (direct) or 'H' (hysteresis)",
          busy_mode);
    exit(-1);
  }
  hybrid_config.gpu_busy_pct = gpu_busy_pct;
  hybrid_config.gpu_busy_pct_high = gpu_busy_pct_high;
  hybrid_config.ssd_lists = ssd_lists;
  hybrid_config.partition_file = search_config.partition_file;
  hybrid_config.cache_percent = search_config.cache_percent;
  hybrid_config.gpu_cache_percent = search_config.gpu_cache_percent;
  a.init_hybrid(search_config, hybrid_config);

  size_t d, nq;
  float* data = nullptr;
  switch (dtype) {
  case gustann::FLOAT: {
    data = fvecs_read(query_file.c_str(), &d, &nq);
    break;
  }
  case gustann::UINT8: {
    uint8_t* tmp_data = bvecs_read<uint8_t>(query_file.c_str(), &d, &nq);
    data = new float [d * nq];
    std::copy(tmp_data, tmp_data + d * nq, data);
    delete [] tmp_data;
    break;
  }
  case gustann::INT8: {
    int8_t* tmp_data = bvecs_read<int8_t>(query_file.c_str(), &d, &nq);
    data = new float [d * nq];
    std::copy(tmp_data, tmp_data + d * nq, data);
    delete [] tmp_data;
    break;
  }
  }
  if (data == nullptr) {
    ERROR("could not load queries for data type {}", data_type);
    exit(-1);
  }

  INFO("Read {} queries", nq);

  if (true) {
    int rep = repeat;
    int new_nq = nq * rep;
    float* new_data = new float [d * new_nq];
    for (int i = 0; i < rep; i++) {
      std::copy(data, data + d * nq, new_data + i * d * nq);
    }
    delete [] data;
    data = new_data;
    nq = new_nq;
  }

  std::unique_ptr<int[]> nns(new int [nq * topk]);
  std::unique_ptr<float[]> dis(new float [nq * topk]);
  std::unique_ptr<int[]> found_cnt(new int[nq]);

  a.search(data, nq, topk, ef_search, nns.get(), dis.get(), found_cnt.get());

  for (int i = 0; i < 5; i++) {
    std::string row;
    for (int j = 0; j < 5; j++) {
      char cell[64];
      snprintf(cell, sizeof(cell), "%lf(%d)\t", dis[i * topk + j],
               nns[i * topk + j]);
      row += cell;
    }
    INFO("{}", row);
  }

  if (gt_file.length() > 0) {
    size_t gt_d, gt_nq;
    int* gt = ivecs_read(gt_file.c_str(), &gt_d, &gt_nq);
    double recall = calc_recall(nns.get(), gt, gt_nq, gt_d, topk);
    INFO("Recall @ {}: {:.6f}", topk, recall);
    REPORT("RECALL: {:.6f}", recall);

    double dup_per_q = 0, frac_dup_q = 0;
    double recall_d = calc_recall_distinct(nns.get(), gt, gt_nq, gt_d, topk,
                                           &dup_per_q, &frac_dup_q);
    INFO("Recall @ {} (distinct ids): {:.6f}   [inflation {:+.4f}]",
         topk, recall_d, recall - recall_d);
    INFO("Duplicate result slots: {:.3f} / {} per query, "
         "{:.2f}% of queries affected",
         dup_per_q, topk, 100.0 * frac_dup_q);
    REPORT("RECALL_DISTINCT: {:.6f}", recall_d);
    REPORT("DUP_SLOTS_PER_QUERY: {:.6f}", dup_per_q);
  }

}
