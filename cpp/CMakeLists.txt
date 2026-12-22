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
)
target_include_directories(engine PUBLIC src)
target_compile_options(engine PUBLIC -Wall -Wextra -Wpedantic -Wshadow)
if(LLM_SANITIZE)
  target_compile_options(engine PUBLIC -fsanitize=${LLM_SANITIZE} -fno-sanitize-recover=all -g)
  target_link_options(engine PUBLIC -fsanitize=${LLM_SANITIZE})
endif()

add_executable(inspect tools/inspect.cpp)
target_link_libraries(inspect PRIVATE engine)

add_executable(tokenize tools/tokenize.cpp)
target_link_libraries(tokenize PRIVATE engine)

add_executable(tokenizer_harness tests/tokenizer_harness.cpp)
target_link_libraries(tokenizer_harness PRIVATE engine)
