#pragma once
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <sys/time.h>

#define SPDLOG_EOL ""
#define SPDLOG_TRACE_ON
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_TRACE
#include "spdlog/spdlog.h"
#include "spdlog/sinks/basic_file_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"

#define INFO SPDLOG_INFO
#define DEBUG SPDLOG_DEBUG
#define WARN SPDLOG_WARN
#define ERROR SPDLOG_ERROR

#define ASSERT(x) do { if (!(x)) { ERROR("Assertion failed {}", #x); abort();}} while(0)

namespace gustann {
  inline void init_logging(const std::string &pattern, const std::string &path) {
    std::vector<spdlog::sink_ptr> sinks{
        std::make_shared<spdlog::sinks::stdout_color_sink_mt>()};
    if (!path.empty()) {
      sinks.push_back(
          std::make_shared<spdlog::sinks::basic_file_sink_mt>(path, true));
    }
    auto logger =
        std::make_shared<spdlog::logger>("gustann", sinks.begin(), sinks.end());
    logger->set_pattern(pattern);
    logger->set_level(spdlog::level::info);
    logger->flush_on(spdlog::level::info);
    spdlog::set_default_logger(logger);
  }
}

#define REPORT(...) INFO("[REPORT] " __VA_ARGS__)

namespace gustann {

  enum DataType {
    UINT8 = 0,
    FLOAT = 1,
    INT8 = 2,
  };

  enum DistFunc {
    L2,
  };

  enum PageExpandMode {
    TARGET_ONLY = 0,
    ALL_NODES = 1,
    COND_ALL_NODES = 2,
  };

  enum BusyMode {
    BUSY_DIRECT = 0,
    BUSY_HYSTERESIS = 1,
  };

  static double elapsed() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec + tv.tv_usec * 1e-6;
  }

  static void bind_core(int core_num) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_num, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set) != 0) {
      perror("pthread_setaffinity_np");
      exit(-1);
    }
  }
}
