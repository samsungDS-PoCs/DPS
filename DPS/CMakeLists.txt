cmake_minimum_required(VERSION 3.18)

project(
  Test
  LANGUAGES CXX)

enable_language(CUDA)
enable_language(C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_BUILD_TYPE DEBUG)

set(CMAKE_VERBOSE_MAKEFILE ON)
set(CMAKE_CUDA_ARCHITECTURES "70;80;90")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(GUSTANN_USE_SPDK "Enable SPDK (Storage Performance Development Kit) support" ON)

if (GUSTANN_USE_SPDK)
  add_compile_definitions(USE_SPDK)
endif()

find_package(OpenMP)

add_subdirectory(deps/spdlog)
add_subdirectory(deps/argparse)

add_subdirectory(src)
add_subdirectory(bin/)
