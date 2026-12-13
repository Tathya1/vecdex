cmake_minimum_required(VERSION 3.20)
project(vecdex VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VECDEX_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(VECDEX_TSAN "Build with ThreadSanitizer" OFF)
option(VECDEX_WERROR "Treat warnings as errors" OFF)
option(VECDEX_PYTHON "Build the Python module (pybind11)" OFF)
option(VECDEX_NATIVE "Tune for the build machine (-march=native); off by default so binaries stay portable" OFF)

set(VECDEX_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)
if(VECDEX_WERROR)
  list(APPEND VECDEX_WARNINGS -Werror)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  set(VECDEX_X86 1)
else()
  set(VECDEX_X86 0)
endif()

add_library(vecdex
  src/distance.cpp
  src/matrix.cpp
  src/io.cpp
  src/brute_force.cpp
  src/synthetic.cpp
  src/hnsw.cpp
  src/quantizer.cpp
  src/crc32c.cpp
  src/persist.cpp
  src/durable.cpp)
if(VECDEX_X86)
  # Each wide kernel lives in its own file compiled for that ISA; distance.cpp picks one at run time
  # from CPUID, so the library still runs on CPUs without it.
  target_sources(vecdex PRIVATE src/distance_avx2.cpp src/distance_avx512.cpp src/crc32c_sse42.cpp)
  set_source_files_properties(src/crc32c_sse42.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2")
  set_source_files_properties(src/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  set_source_files_properties(src/distance_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f")
endif()
target_compile_definitions(vecdex PUBLIC VECDEX_X86=${VECDEX_X86})
# Position-independent so the same static library links into the Python extension module.
set_target_properties(vecdex PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vecdex PUBLIC include)
target_compile_options(vecdex PRIVATE ${VECDEX_WARNINGS})
find_package(Threads REQUIRED)
target_link_libraries(vecdex PUBLIC Threads::Threads)

if(VECDEX_NATIVE)
  target_compile_options(vecdex PRIVATE -march=native)
endif()
if(VECDEX_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
  target_compile_options(vecdex PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(vecdex PUBLIC -fsanitize=address,undefined)
endif()
if(VECDEX_TSAN)
  target_compile_options(vecdex PUBLIC -fsanitize=thread)
  target_link_options(vecdex PUBLIC -fsanitize=thread)
endif()

add_executable(vecdex_cli tools/vecdex_cli.cpp)
target_link_libraries(vecdex_cli PRIVATE vecdex)
target_compile_options(vecdex_cli PRIVATE ${VECDEX_WARNINGS})
set_target_properties(vecdex_cli PROPERTIES OUTPUT_NAME vecdex)

add_executable(bench_distance bench/bench_distance.cpp)
target_link_libraries(bench_distance PRIVATE vecdex)
target_compile_options(bench_distance PRIVATE ${VECDEX_WARNINGS})

enable_testing()
add_executable(unit_tests
  tests/test_main.cpp
  tests/test_distance.cpp
  tests/test_io.cpp
  tests/test_brute_force.cpp
  tests/test_hnsw.cpp
  tests/test_quantizer.cpp
  tests/test_persist.cpp
  tests/test_durable.cpp)
target_link_libraries(unit_tests PRIVATE vecdex)
target_compile_options(unit_tests PRIVATE ${VECDEX_WARNINGS})
add_test(NAME unit COMMAND unit_tests)

if(VECDEX_PYTHON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_vecdex python/bindings.cpp)
  target_link_libraries(_vecdex PRIVATE vecdex)
  install(TARGETS _vecdex LIBRARY DESTINATION vecdex)
endif()
