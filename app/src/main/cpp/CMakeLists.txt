cmake_minimum_required(VERSION 3.22)
project(fishon C CXX)

# Build llama.cpp as static libraries that end up inside libfishon.so
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Only the library itself: no tools, tests or server
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_TESTS OFF)
set(LLAMA_BUILD_TOOLS OFF)
set(LLAMA_BUILD_EXAMPLES OFF)
set(LLAMA_BUILD_SERVER OFF)
set(LLAMA_BUILD_APP OFF)
set(LLAMA_OPENSSL OFF)
set(GGML_OPENMP OFF)

if(ANDROID_ABI STREQUAL "arm64-v8a")
  # Use the faster instructions the Pixel 8 has. Older phones would crash on these.
  set(GGML_NATIVE OFF)
  set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+i8mm")
endif()

add_subdirectory(llama.cpp)

add_library(fishon SHARED fishon.cpp)
target_link_libraries(fishon PRIVATE llama)
if(ANDROID)
  target_link_libraries(fishon PRIVATE log)
endif()
