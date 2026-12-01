cmake_minimum_required(VERSION 3.16)
project(contact_window_offline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(PACKAGE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
find_package(Eigen3 REQUIRED)
find_package(GTest REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
enable_testing()
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../contact_terminal_offline" contact_terminal)
add_library(contact_window_math STATIC "${PACKAGE_ROOT}/src/contact_window_task.cpp"
  "${PACKAGE_ROOT}/src/runtime_control_ownership_state_machine.cpp"
  "${PACKAGE_ROOT}/src/contact_delay_prefix.cpp")
target_link_libraries(contact_window_math PUBLIC contact_terminal_math)
foreach(TEST_NAME runtime_control_ownership_state_machine_test runtime_control_ownership_regression_test)
  add_executable(${TEST_NAME} "${PACKAGE_ROOT}/test/${TEST_NAME}.cpp")
  target_link_libraries(${TEST_NAME} PRIVATE contact_window_math GTest::gtest_main)
  add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME} --gtest_output=xml:${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME}.gtest.xml)
endforeach()
add_executable(contact_window_task_test contact_window_task_test.cpp
  "${PACKAGE_ROOT}/test/terminal_nmpc_offline/terminal_nmpc_snapshot.cpp"
  "${PACKAGE_ROOT}/test/terminal_nmpc_offline/terminal_continuous_plant.cpp")
target_include_directories(contact_window_task_test PRIVATE "${PACKAGE_ROOT}/test" "${PACKAGE_ROOT}/test/terminal_nmpc_offline")
target_link_libraries(contact_window_task_test PRIVATE contact_window_math GTest::gtest_main ${CMAKE_DL_LIBS})
set_target_properties(contact_window_task_test PROPERTIES BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cases")
add_test(NAME contact_window_task_test COMMAND contact_window_task_test --gtest_output=xml:${CMAKE_CURRENT_BINARY_DIR}/contact_window_task_test.gtest.xml)
set_tests_properties(contact_window_task_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cases" FIXTURES_SETUP window_task_cases)
add_test(NAME contact_window_trace_reference_py COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/test_window_trace_reference.py" --cases "${CMAKE_CURRENT_BINARY_DIR}/cases"
  --output "${CMAKE_CURRENT_BINARY_DIR}/window_reference.json")
set_tests_properties(contact_window_trace_reference_py PROPERTIES FIXTURES_REQUIRED window_task_cases)

add_executable(contact_window_protocol_test contact_window_protocol_test.cpp
  "${PACKAGE_ROOT}/test/terminal_nmpc_offline/terminal_nmpc_snapshot.cpp"
  "${PACKAGE_ROOT}/test/terminal_nmpc_offline/terminal_continuous_plant.cpp")
target_include_directories(contact_window_protocol_test PRIVATE "${PACKAGE_ROOT}/test" "${PACKAGE_ROOT}/test/terminal_nmpc_offline")
target_link_libraries(contact_window_protocol_test PRIVATE contact_window_math GTest::gtest_main)
set_target_properties(contact_window_protocol_test PROPERTIES BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/protocol_cases")
add_test(NAME contact_window_protocol_test COMMAND contact_window_protocol_test --gtest_output=xml:${CMAKE_CURRENT_BINARY_DIR}/contact_window_protocol_test.gtest.xml)
set_tests_properties(contact_window_protocol_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/protocol_cases" FIXTURES_SETUP window_protocol_cases)
add_test(NAME contact_window_protocol_reference_py COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/test_window_protocol_reference.py" --cases "${CMAKE_CURRENT_BINARY_DIR}/protocol_cases"
  --output "${CMAKE_CURRENT_BINARY_DIR}/protocol_reference.json")
set_tests_properties(contact_window_protocol_reference_py PROPERTIES FIXTURES_REQUIRED window_protocol_cases)
