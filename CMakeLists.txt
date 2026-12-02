cmake_minimum_required(VERSION 3.15)
project(fsrcnn C)

option(FSRCNN_NATIVE "Optimise for this machine's CPU (-march=native); turn off for portable binaries" ON)
option(FSRCNN_OPENMP "Use OpenMP multithreading" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(FSRCNN_SOURCES src/model.c src/ops.c src/video.c src/fsrcnn_weights.c src/utils.c)

function(fsrcnn_configure target)
  target_include_directories(${target} PUBLIC includes)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -O3 -Wall -Wextra)
    if(FSRCNN_NATIVE)
      target_compile_options(${target} PRIVATE -march=native)
    endif()
  elseif(MSVC)
    target_compile_options(${target} PRIVATE /O2 /W3 /fp:fast)
    if(FSRCNN_NATIVE)
      target_compile_options(${target} PRIVATE /arch:AVX2)
    endif()
  endif()
  if(FSRCNN_OPENMP AND OpenMP_C_FOUND)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_C)
  endif()
  if(NOT WIN32)
    target_link_libraries(${target} PRIVATE m)
  endif()
endfunction()

if(FSRCNN_OPENMP)
  find_package(OpenMP COMPONENTS C)
endif()

# Command line tool
add_executable(fsrcnn src/main.c ${FSRCNN_SOURCES})
fsrcnn_configure(fsrcnn)

# Shared library (fsrcnn.dll / fsrcnn.so / fsrcnn.dylib) for Python ctypes etc.
add_library(fsrcnn_shared SHARED ${FSRCNN_SOURCES})
set_target_properties(fsrcnn_shared PROPERTIES OUTPUT_NAME fsrcnn C_VISIBILITY_PRESET hidden PREFIX "")
target_compile_definitions(fsrcnn_shared PRIVATE FSRCNN_BUILD_DLL)
fsrcnn_configure(fsrcnn_shared)
