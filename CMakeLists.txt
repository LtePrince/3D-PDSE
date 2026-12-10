cmake_minimum_required(VERSION 3.16)
project(pdse_native LANGUAGES CXX)

find_package(k4a 1.4 REQUIRED)
find_package(k4arecord 1.4 REQUIRED)
find_package(k4abt 1.1 REQUIRED)
find_package(nlohmann_json REQUIRED)

add_library(pdse_k4a SHARED src/pdse/utils/adapters/k4a/native/bridge.cpp)
target_compile_features(pdse_k4a PRIVATE cxx_std_17)
target_link_libraries(pdse_k4a PRIVATE k4a k4arecord k4abt nlohmann_json::nlohmann_json)
target_link_libraries(pdse_k4a PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(pdse_k4a PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(pdse_k4a PRIVATE -Wall -Wextra -Wpedantic)
endif()
install(TARGETS pdse_k4a LIBRARY DESTINATION lib)

add_library(pdse_geometry SHARED src/pdse/utils/geometry/native/solve.cpp)
target_compile_features(pdse_geometry PRIVATE cxx_std_17)
target_link_libraries(pdse_geometry PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(pdse_geometry PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(pdse_geometry PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
install(TARGETS pdse_geometry LIBRARY DESTINATION lib)
