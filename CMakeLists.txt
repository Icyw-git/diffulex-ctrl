cmake_minimum_required(VERSION 3.18)
project(diffulex_ctrl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(diffulex_ctrl
  src/xxhash64.cpp
  src/block_allocator.cpp
  src/block_buffer.cpp
  src/kv_prefetch.cpp
  src/l2_prefix_store.cpp
  src/page_table.cpp
  src/request_state.cpp
  src/scheduler.cpp
  src/simulation.cpp
  src/step_batch_plan.cpp
  src/step_metadata.cpp
)
target_include_directories(diffulex_ctrl PUBLIC include)
set_target_properties(diffulex_ctrl PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
  target_compile_options(diffulex_ctrl PRIVATE /W4 /WX)
else()
  target_compile_options(diffulex_ctrl PRIVATE -Wall -Wextra -Werror -Wpedantic)
endif()

enable_testing()

add_executable(diffulex_ctrl_tests tests/unit_tests.cpp)
target_link_libraries(diffulex_ctrl_tests PRIVATE diffulex_ctrl)
add_test(NAME diffulex_ctrl_tests COMMAND diffulex_ctrl_tests)

add_executable(diffulex_ctrl_parity_dump tests/parity_dump.cpp)
target_link_libraries(diffulex_ctrl_parity_dump PRIVATE diffulex_ctrl)

add_executable(diffulex_ctrl_bench bench/scheduler_bench.cpp)
target_link_libraries(diffulex_ctrl_bench PRIVATE diffulex_ctrl)

add_executable(diffulex_ctrl_kv_plan_bench bench/kv_plan_bench.cpp)
target_link_libraries(diffulex_ctrl_kv_plan_bench PRIVATE diffulex_ctrl)

add_executable(diffulex_ctrl_sim_report bench/simulation_report.cpp)
target_link_libraries(diffulex_ctrl_sim_report PRIVATE diffulex_ctrl)

option(DIFFULEX_CTRL_STATIC_RUNTIME "Statically link the C++ runtime (MinGW)" OFF)
if(DIFFULEX_CTRL_STATIC_RUNTIME AND NOT MSVC)
  target_link_options(diffulex_ctrl_tests PRIVATE -static)
  target_link_options(diffulex_ctrl_parity_dump PRIVATE -static)
  target_link_options(diffulex_ctrl_bench PRIVATE -static)
  target_link_options(diffulex_ctrl_kv_plan_bench PRIVATE -static)
  target_link_options(diffulex_ctrl_sim_report PRIVATE -static)
endif()

option(DIFFULEX_CTRL_PYTHON "Build the pybind11 adapter" OFF)
if(DIFFULEX_CTRL_PYTHON)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

  set(DIFFULEX_CTRL_PYBIND11_INCLUDE "" CACHE PATH
      "Directory containing pybind11/pybind11.h")
  if(NOT DIFFULEX_CTRL_PYBIND11_INCLUDE)
    execute_process(
      COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_include())"
      OUTPUT_VARIABLE _pybind11_include
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE _pybind11_result)
    if(NOT _pybind11_result EQUAL 0)
      execute_process(
        COMMAND ${Python3_EXECUTABLE} -c
                "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'include')"
        OUTPUT_VARIABLE _pybind11_include
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE _pybind11_result)
    endif()
    if(NOT _pybind11_result EQUAL 0)
      message(FATAL_ERROR
              "pybind11 headers not found; install pybind11 or set "
              "DIFFULEX_CTRL_PYBIND11_INCLUDE")
    endif()
    set(DIFFULEX_CTRL_PYBIND11_INCLUDE "${_pybind11_include}" CACHE PATH
        "Directory containing pybind11/pybind11.h" FORCE)
  endif()

  add_library(diffulex_ctrl_core MODULE bindings/python_bindings.cpp)
  target_link_libraries(diffulex_ctrl_core PRIVATE diffulex_ctrl Python3::Module)
  target_include_directories(diffulex_ctrl_core PRIVATE
                             ${DIFFULEX_CTRL_PYBIND11_INCLUDE})
  set_target_properties(diffulex_ctrl_core PROPERTIES
                        PREFIX ""
                        OUTPUT_NAME "diffulex_ctrl_core"
                        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
  if(WIN32)
    set_target_properties(diffulex_ctrl_core PROPERTIES SUFFIX ".pyd")
  endif()

  if(MSVC)
    target_compile_options(diffulex_ctrl_core PRIVATE /W4 /WX)
  else()
    target_compile_options(diffulex_ctrl_core PRIVATE
                           -Wall -Wextra -Werror)
  endif()
  if(MINGW)
    target_link_options(diffulex_ctrl_core PRIVATE
                        -static -static-libgcc -static-libstdc++)
  endif()

  add_test(NAME diffulex_ctrl_python
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/python/test_bindings.py)
  set_tests_properties(diffulex_ctrl_python PROPERTIES
                       ENVIRONMENT "DIFFULEX_CTRL_BUILD_DIR=${CMAKE_BINARY_DIR}")
endif()
