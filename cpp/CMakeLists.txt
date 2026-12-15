cmake_minimum_required(VERSION 3.13 FATAL_ERROR)
project(paradee_zh_ax CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=cortex-a55 -mtune=cortex-a55 -ffast-math -fvisibility=hidden -fdata-sections -ffunction-sections")

set(BSP_DIR "" CACHE PATH "AX650 BSP msp/out (include + lib)")
set(ORT_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime aarch64")
set(TOOLCHAIN_LIB "" CACHE PATH "toolchain lib64 (libstdc++)")

if(NOT EXISTS "${BSP_DIR}/include/ax_engine_api.h")
  message(FATAL_ERROR "BSP_DIR invalid: ${BSP_DIR}")
endif()
if(NOT EXISTS "${ORT_DIR}/include/onnxruntime_c_api.h")
  message(FATAL_ERROR "ORT_DIR invalid: ${ORT_DIR}")
endif()

include_directories(${BSP_DIR}/include ${ORT_DIR}/include ${CMAKE_SOURCE_DIR}/src)
link_directories(${BSP_DIR}/lib ${ORT_DIR}/lib ${TOOLCHAIN_LIB})

add_executable(paradee_ax650 src/main.cpp)
target_link_libraries(paradee_ax650 ax_engine ax_sys onnxruntime stdc++ pthread m dl)
target_link_options(paradee_ax650 PRIVATE "-Wl,--gc-sections" "-Wl,--allow-shlib-undefined")
set_target_properties(paradee_ax650 PROPERTIES INSTALL_RPATH "$ORIGIN/../lib;/soc/lib")
