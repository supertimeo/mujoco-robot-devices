cmake_minimum_required(VERSION 3.24)
project(mujoco_robot_devices LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# SDK officiel de MuJoCo : en-têtes et bibliothèque d'import, absents du paquet pip
set(MUJOCO_VERSION 4.0.1)
if(NOT WIN32)
  message(FATAL_ERROR "Only Windows x64 is supported for now.")
endif()
include(FetchContent)
FetchContent_Declare(
  mujoco_sdk
  URL https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/mujoco-${MUJOCO_VERSION}-windows-x86_64.zip
  URL_HASH SHA256=abe3104a2ae0ca18a4b50fa1e79aaf57699496c7ee78ec7214104a0d1593fc75
)
FetchContent_MakeAvailable(mujoco_sdk)
file(GLOB_RECURSE MUJOCO_IMPORT_LIB "${mujoco_sdk_SOURCE_DIR}/*mujoco.lib")
file(GLOB_RECURSE MUJOCO_HEADER "${mujoco_sdk_SOURCE_DIR}/*mujoco.h")
if(NOT MUJOCO_IMPORT_LIB OR NOT MUJOCO_HEADER)
  message(FATAL_ERROR "mujoco.lib or mujoco.h not found in ${mujoco_sdk_SOURCE_DIR}")
endif()
list(GET MUJOCO_HEADER 0 MUJOCO_HEADER)
cmake_path(GET MUJOCO_HEADER PARENT_PATH MUJOCO_INCLUDE_DIR)
cmake_path(GET MUJOCO_INCLUDE_DIR PARENT_PATH MUJOCO_INCLUDE_DIR)

file(GLOB_RECURSE DEVICE_SOURCES CONFIGURE_DEPENDS src/*.cc src/*.h)
add_library(robot_devices SHARED ${DEVICE_SOURCES})
target_include_directories(robot_devices PRIVATE src)
target_include_directories(robot_devices SYSTEM PRIVATE ${MUJOCO_INCLUDE_DIR})
target_link_libraries(robot_devices PRIVATE ${MUJOCO_IMPORT_LIB})
target_compile_options(robot_devices PRIVATE /MP /W4 /utf-8 /arch:AVX2 /fp:fast /permissive- /wd4324)
# Runtime C++ statique : aucun redistribuable à installer
set_property(TARGET robot_devices PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")

install(TARGETS robot_devices RUNTIME DESTINATION mujoco_robot_devices)
