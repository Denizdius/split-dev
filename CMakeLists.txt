cmake_minimum_required(VERSION 3.17)

project(SPLiT VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

option(WITH_XPU "Build with Intel XPU support" OFF)
if(WITH_XPU)
    set(_WITH_CUDA_DEFAULT OFF)
else()
    set(_WITH_CUDA_DEFAULT ON)
endif()
option(WITH_CUDA "Build with NVIDIA CUDA GPU support" ${_WITH_CUDA_DEFAULT})

if(WITH_CUDA AND WITH_XPU)
    message(FATAL_ERROR "WITH_CUDA and WITH_XPU cannot both be enabled")
endif()

include(CMakeLists.txt.in)
find_package(yaml-cpp REQUIRED)

if(NOT TARGET spdlog)
    find_package(spdlog REQUIRED)
endif()

if(WITH_XPU)
    find_library(LIBZE_LOADER_LIBRARY NAMES ze_loader PATHS ${LIBZE_LOADER_PATH})
    if(NOT LIBZE_LOADER_LIBRARY)
        message(FATAL_ERROR "Level Zero loader (ze_loader) was not found. Set LIBZE_LOADER_PATH if it is installed in a custom location.")
    endif()
elseif(WITH_CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(NOT TARGET CUDA::cuda_driver OR NOT TARGET CUDA::nvml)
        message(FATAL_ERROR "CUDA driver and NVML development files were not found. Install the NVIDIA driver development package or disable WITH_CUDA.")
    endif()
endif()

add_subdirectory(lib/eco)

if(WITH_XPU)
    target_compile_definitions(eco PUBLIC WITH_XPU)
elseif(WITH_CUDA)
    target_compile_definitions(eco PUBLIC WITH_CUDA)
endif()

add_dependencies(
    eco
    pcm
    gnuplot-iostream
    )

set(COMMON_LIBS
    ${CMAKE_CURRENT_BINARY_DIR}/pcm-src/libPCM.a
    m
    rt
    dl
    pthread
    boost_iostreams
    boost_filesystem
    boost_program_options
    yaml-cpp
    spdlog::spdlog
    )
if(WITH_XPU)
    list(APPEND COMMON_LIBS ${LIBZE_LOADER_LIBRARY})
endif()

#TODO: Add suport in DEPO for XPU
if(NOT WITH_XPU)
    add_subdirectory(apps/DEPO)
endif()
add_subdirectory(apps/StEP)
add_subdirectory(apps/simple)
add_subdirectory(apps/experimental)

# workloads
add_custom_target(
    minibenchmarks
    ALL COMMAND make
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/minibenchmarks/openmp/
    )

if(WITH_XPU)
# unit tests
enable_testing()

add_executable(
test_xpu
tests/test_xpu.cpp
)
target_include_directories(test_xpu PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
target_link_libraries(test_xpu eco ${COMMON_LIBS})
if(UNIX)
    target_link_libraries(test_xpu dl)
endif()

add_dependencies(
    test_xpu
    eco
    pcm
    )
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/config.yaml
        DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/)
add_custom_command(TARGET test_xpu PRE_BUILD
                   COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        ${CMAKE_SOURCE_DIR}/tests/gemm.spv
                        ${CMAKE_BINARY_DIR}/gemm.spv)
add_test(
    NAME test_xpu
    COMMAND test_xpu
    )
endif()

# CPU-only unit tests: no GPU/RAPL hardware needed.
enable_testing()

add_executable(test_optimization_criterion tests/test_optimization_criterion.cpp)
target_include_directories(test_optimization_criterion PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
target_link_libraries(test_optimization_criterion eco ${COMMON_LIBS})
add_dependencies(test_optimization_criterion eco pcm)
add_test(NAME test_optimization_criterion COMMAND test_optimization_criterion)

add_executable(test_search_algorithms tests/test_search_algorithms.cpp)
target_include_directories(test_search_algorithms PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
target_compile_definitions(test_search_algorithms PRIVATE SPLIT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(test_search_algorithms eco ${COMMON_LIBS})
add_dependencies(test_search_algorithms eco pcm)
add_test(NAME test_search_algorithms COMMAND test_search_algorithms)

add_executable(test_decode_window tests/test_decode_window.cpp)
target_include_directories(test_decode_window PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
target_compile_definitions(test_decode_window PRIVATE SPLIT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(test_decode_window eco ${COMMON_LIBS})
add_dependencies(test_decode_window eco pcm)
add_test(NAME test_decode_window COMMAND test_decode_window)

add_executable(test_eco_search tests/test_eco_search.cpp)
target_include_directories(test_eco_search PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
target_link_libraries(test_eco_search eco ${COMMON_LIBS})
add_dependencies(test_eco_search eco pcm)
add_test(NAME test_eco_search COMMAND test_eco_search)

add_executable(test_phase_aware tests/test_phase_aware.cpp)
target_include_directories(test_phase_aware PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
target_link_libraries(test_phase_aware eco ${COMMON_LIBS})
add_dependencies(test_phase_aware eco pcm)
add_test(NAME test_phase_aware COMMAND test_phase_aware)

add_executable(test_load_correction tests/test_load_correction.cpp)
target_include_directories(test_load_correction PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
target_link_libraries(test_load_correction eco ${COMMON_LIBS})
add_dependencies(test_load_correction eco pcm)
add_test(NAME test_load_correction COMMAND test_load_correction)

add_executable(test_counter_drop tests/test_counter_drop.cpp)
target_include_directories(test_counter_drop PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
target_link_libraries(test_counter_drop eco ${COMMON_LIBS})
add_dependencies(test_counter_drop eco pcm)
add_test(NAME test_counter_drop COMMAND test_counter_drop)

add_executable(test_kernel_counter_files tests/test_kernel_counter_files.cpp)
target_include_directories(test_kernel_counter_files PRIVATE ${CMAKE_SOURCE_DIR}/lib/eco/include)
add_test(NAME test_kernel_counter_files COMMAND test_kernel_counter_files)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME test_token_counter COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_token_counter.py)
endif()
