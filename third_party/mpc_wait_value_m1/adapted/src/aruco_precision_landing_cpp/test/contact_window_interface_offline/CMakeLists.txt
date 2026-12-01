cmake_minimum_required(VERSION 3.16)
project(contact_window_interface_offline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(GTest REQUIRED)
find_package(nlohmann_json 3.10 REQUIRED)
add_subdirectory(../contact_window_offline window EXCLUDE_FROM_ALL)
add_executable(contact_window_cli window_cli.cpp
  ../terminal_nmpc_offline/terminal_nmpc_snapshot.cpp
  ../terminal_nmpc_offline/terminal_continuous_plant.cpp
  ../contact_postcapture_offline/contact_postcapture_evaluator.cpp)
target_include_directories(contact_window_cli PRIVATE .. ../terminal_nmpc_offline
  ../contact_postcapture_offline "${TERMINAL_LANDING_DIR}" "${ACADOS_PREFIX}/include"
  "${ACADOS_PREFIX}/include/blasfeo/include" "${ACADOS_PREFIX}/include/hpipm/include")
target_link_libraries(contact_window_cli PRIVATE contact_window_math GTest::gtest
  OpenSSL::Crypto nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
set_target_properties(contact_window_cli PROPERTIES
  BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib"
  LINK_FLAGS "-Wl,--disable-new-dtags")

add_executable(window_safety_test window_safety_test.cpp)
target_link_libraries(window_safety_test PRIVATE contact_terminal_math GTest::gtest_main)
