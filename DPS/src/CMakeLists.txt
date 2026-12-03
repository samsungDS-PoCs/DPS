add_subdirectory(io)

add_library(gustann ssd_search.cu pq_search.cu hybrid.cu nav_graph.cu hyd_task_runner.cu)
target_link_libraries(gustann
  PUBLIC spdlog argparse
  PRIVATE index_loader)

target_compile_options(gustann
  PRIVATE "-lineinfo"
  PUBLIC "-O2" "-g"
)
