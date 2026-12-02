cmake_minimum_required(VERSION 3.18.0)
if(POLICY CMP0116)
# Introduced in cmake 3.20
# https://cmake.org/cmake/help/latest/policy/CMP0116.html
  cmake_policy(SET CMP0116 OLD)
endif()

set(CMAKE_CXX_STANDARD 17)

project(Frisk LANGUAGES CXX C)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
message(STATUS "MLIR_DIR=${MLIR_DIR}")
message(STATUS "LLVM_DIR=${LLVM_DIR}")
find_package(MLIR REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)

set(LLVM_MAIN_SRC_DIR "${LLVM_BUILD_MAIN_SRC_DIR}")

add_definitions("-fPIC")
add_compile_options(-w)

# 是否启用 lauoutinfer
add_compile_definitions(ENABLE_LAYOUT_INFER=0)


include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})


# Utilities
function(add_frisk_object name)
  cmake_parse_arguments(ARG "" "" "DEPENDS;LINK_LIBS" ${ARGN})
  add_library(${name} OBJECT)
  target_sources(${name}
    PRIVATE ${ARG_UNPARSED_ARGUMENTS}
    INTERFACE $<TARGET_OBJECTS:${name}>
  )
  if(ARG_DEPENDS)
    add_dependencies(${name} ${ARG_DEPENDS})
  endif()
  if(ARG_LINK_LIBS)
    target_link_libraries(${name} PUBLIC ${ARG_LINK_LIBS})
  endif()
endfunction(add_frisk_object)

set_property(GLOBAL PROPERTY FRISK_LIBS "")
function(add_frisk_library name)
  set_property(GLOBAL APPEND PROPERTY FRISK_LIBS ${name})
  add_frisk_object(${name} ${ARGN})
  llvm_update_compile_flags(${name})
endfunction(add_frisk_library)

# tablegen
include_directories(${PROJECT_BINARY_DIR}/include)
include_directories(include)

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)


add_subdirectory(include)
add_subdirectory(src)
