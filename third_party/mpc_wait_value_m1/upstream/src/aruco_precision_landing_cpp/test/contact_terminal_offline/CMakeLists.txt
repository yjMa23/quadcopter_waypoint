cmake_minimum_required(VERSION 3.16)
project(contact_terminal_offline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Eigen3 REQUIRED)
find_package(GTest REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(PACKAGE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
if(NOT EXISTS "${TERMINAL_LANDING_DIR}/libacados_ocp_solver_terminal_landing.so" OR NOT EXISTS "${ACADOS_PREFIX}/include/acados_c/ocp_nlp_interface.h")
  message(FATAL_ERROR "Requires read-only qualified landing backend and pinned ACADOS_PREFIX")
endif()
add_library(contact_terminal_math STATIC
  "${PACKAGE_ROOT}/src/deck_plane_geometry.cpp" "${PACKAGE_ROOT}/src/contact_relative_state.cpp"
  "${PACKAGE_ROOT}/src/terminal_nominal_model.cpp" "${PACKAGE_ROOT}/src/terminal_synthetic_deck_trajectory.cpp"
  "${PACKAGE_ROOT}/src/contact_uncertainty_tightening.cpp" "${PACKAGE_ROOT}/src/contact_prediction_guard.cpp"
  "${PACKAGE_ROOT}/src/contact_approach_coverage.cpp" "${PACKAGE_ROOT}/src/contact_candidate_rollout.cpp"
  "${PACKAGE_ROOT}/src/contact_terminal_candidate.cpp" "${PACKAGE_ROOT}/src/terminal_nmpc_solver.cpp"
  "${PACKAGE_ROOT}/src/terminal_nmpc_closed_loop.cpp")
target_include_directories(contact_terminal_math PUBLIC "${PACKAGE_ROOT}/include" PRIVATE
  "${TERMINAL_LANDING_DIR}" "${ACADOS_PREFIX}/include" "${ACADOS_PREFIX}/include/blasfeo/include" "${ACADOS_PREFIX}/include/hpipm/include")
target_compile_definitions(contact_terminal_math PRIVATE TERMINAL_CURVATURE_GUARD=1)
option(CONTACT_CANDIDATE_RESERVATION "Known-synthetic sequential constraint reservation" OFF)
if(CONTACT_CANDIDATE_RESERVATION)
  target_sources(contact_terminal_math PRIVATE "${PACKAGE_ROOT}/src/contact_candidate_reservation.cpp")
  target_compile_definitions(contact_terminal_math PUBLIC CONTACT_CANDIDATE_RESERVATION=1)
endif()
target_link_directories(contact_terminal_math PUBLIC "${ACADOS_PREFIX}/lib")
target_link_libraries(contact_terminal_math PUBLIC Eigen3::Eigen
  "${TERMINAL_LANDING_DIR}/libacados_ocp_solver_terminal_landing.so" acados hpipm blasfeo m)
enable_testing()
foreach(TEST_NAME contact_uncertainty_tightening_test contact_prediction_guard_test contact_approach_coverage_test contact_candidate_rollout_test)
  add_executable(${TEST_NAME} "${PACKAGE_ROOT}/test/${TEST_NAME}.cpp")
  target_link_libraries(${TEST_NAME} PRIVATE contact_terminal_math GTest::gtest_main)
  add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME} --gtest_output=xml:${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME}.gtest.xml)
endforeach()
add_executable(contact_terminal_candidate_test contact_terminal_candidate_test.cpp
  "${PACKAGE_ROOT}/test/terminal_nmpc_offline/terminal_nmpc_snapshot.cpp")
target_include_directories(contact_terminal_candidate_test PRIVATE "${PACKAGE_ROOT}/test/terminal_nmpc_offline")
target_link_libraries(contact_terminal_candidate_test PRIVATE contact_terminal_math GTest::gtest_main)
set_target_properties(contact_terminal_candidate_test PROPERTIES BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cases")
add_test(NAME contact_terminal_candidate_test COMMAND contact_terminal_candidate_test
  --gtest_output=xml:${CMAKE_CURRENT_BINARY_DIR}/contact_terminal_candidate_test.gtest.xml)
set_tests_properties(contact_terminal_candidate_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cases" FIXTURES_SETUP terminal_bound_cases)
add_test(NAME contact_reachability_reference_py COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/test_contact_reachability_reference.py"
  --cases "${CMAKE_CURRENT_BINARY_DIR}/cases" --output "${CMAKE_CURRENT_BINARY_DIR}/independent_reference.json")
set_tests_properties(contact_reachability_reference_py PROPERTIES FIXTURES_REQUIRED terminal_bound_cases)
