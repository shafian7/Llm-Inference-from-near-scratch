cmake_minimum_required(VERSION 3.20)
project(llm_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# An unoptimised build is many times slower, so make the fast one the default.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LLM_SANITIZE "" CACHE STRING "Sanitizers to build with, e.g. address,undefined")

add_library(engine STATIC
  src/json.cpp
  src/safetensors.cpp
  src/config.cpp
  src/unicode.cpp
  src/unicode_tables.cpp
  src/tokenizer.cpp
  src/kernels.cpp
  src/model.cpp
  src/thread_pool.cpp
  src/sampling.cpp
)
target_include_directories(engine PUBLIC src)
target_compile_options(engine PUBLIC -Wall -Wextra -Wpedantic -Wshadow)
if(LLM_SANITIZE STREQUAL "thread")
  target_compile_definitions(engine PRIVATE LLM_TSAN)
endif()
if(LLM_SANITIZE)
  target_compile_options(engine PUBLIC -fsanitize=${LLM_SANITIZE} -fno-sanitize-recover=all -g)
  target_link_options(engine PUBLIC -fsanitize=${LLM_SANITIZE})
endif()

foreach(tool inspect tokenize predict bench generate)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE engine)
endforeach()

# Driven by the Python tests in ../tests.
foreach(harness tokenizer_harness kernel_harness model_harness sampling_harness pool_test)
  add_executable(${harness} tests/${harness}.cpp)
  target_link_libraries(${harness} PRIVATE engine)
endforeach()
