cmake_minimum_required(VERSION 3.16)
project(terminal_mpc_089 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Eigen3 REQUIRED)
find_package(nlohmann_json 3.10 REQUIRED)
set(pkg "${CMAKE_CURRENT_SOURCE_DIR}/src/aruco_precision_landing_cpp")
set(backend "${TERMINAL_LANDING_DIR}/libacados_ocp_solver_terminal_landing.so")
if(NOT EXISTS "${backend}" OR NOT EXISTS "${ACADOS_PREFIX}/include/acados_c/ocp_nlp_interface.h")
  message(FATAL_ERROR "Supply the 089 generated OCP and pinned acados prefix")
endif()
add_library(mpc_089 STATIC
  ${pkg}/src/contact_approach_coverage.cpp ${pkg}/src/contact_candidate_rollout.cpp
  ${pkg}/src/contact_delay_prefix.cpp ${pkg}/src/contact_prediction_guard.cpp
  ${pkg}/src/contact_relative_state.cpp ${pkg}/src/contact_terminal_candidate.cpp
  ${pkg}/src/contact_uncertainty_tightening.cpp ${pkg}/src/contact_window_task.cpp
  ${pkg}/src/wait_qualification_adapter.cpp
  ${pkg}/src/deck_plane_geometry.cpp ${pkg}/src/runtime_control_ownership_state_machine.cpp
  ${pkg}/src/terminal_nmpc_closed_loop.cpp ${pkg}/src/terminal_nmpc_solver.cpp
  ${pkg}/src/terminal_nominal_model.cpp ${pkg}/src/terminal_synthetic_deck_trajectory.cpp)
target_compile_definitions(mpc_089 PRIVATE TERMINAL_CURVATURE_GUARD=1)
target_include_directories(mpc_089 PUBLIC "${pkg}/include" PRIVATE "${TERMINAL_LANDING_DIR}"
  "${ACADOS_PREFIX}/include" "${ACADOS_PREFIX}/include/blasfeo/include" "${ACADOS_PREFIX}/include/hpipm/include")
target_link_directories(mpc_089 PUBLIC "${TERMINAL_LANDING_DIR}" "${ACADOS_PREFIX}/lib")
target_link_libraries(mpc_089 PUBLIC Eigen3::Eigen acados_ocp_solver_terminal_landing acados hpipm blasfeo m)
add_executable(solver_probe solver_probe.cpp)
target_compile_definitions(solver_probe PRIVATE MPC_089_PROFILE=1)
target_link_libraries(solver_probe PRIVATE mpc_089 nlohmann_json::nlohmann_json)
set_target_properties(solver_probe PROPERTIES BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
target_link_options(solver_probe PRIVATE "-Wl,--disable-new-dtags")
add_executable(isaac_observed_nmpc
  ${pkg}/test/contact_window_interface_offline/isaac_observed_nmpc.cpp)
target_link_libraries(isaac_observed_nmpc PRIVATE mpc_089 nlohmann_json::nlohmann_json)
set_target_properties(isaac_observed_nmpc PROPERTIES BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
target_link_options(isaac_observed_nmpc PRIVATE "-Wl,--disable-new-dtags")
add_executable(isaac_science_admission
  ${pkg}/test/contact_window_interface_offline/isaac_science_admission.cpp)
target_link_libraries(isaac_science_admission PRIVATE mpc_089 nlohmann_json::nlohmann_json)
set_target_properties(isaac_science_admission PROPERTIES BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
target_link_options(isaac_science_admission PRIVATE "-Wl,--disable-new-dtags")
add_executable(external_choice_regression
  ${pkg}/test/contact_window_interface_offline/external_choice_regression.cpp)
target_link_libraries(external_choice_regression PRIVATE mpc_089)
set_target_properties(external_choice_regression PROPERTIES
  BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
target_link_options(external_choice_regression PRIVATE "-Wl,--disable-new-dtags")
add_executable(native_wait_qualification_regression
  ${pkg}/test/contact_window_interface_offline/native_wait_qualification_regression.cpp)
target_link_libraries(native_wait_qualification_regression PRIVATE mpc_089)
set_target_properties(native_wait_qualification_regression PROPERTIES
  BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
target_link_options(native_wait_qualification_regression PRIVATE "-Wl,--disable-new-dtags")
add_executable(synthetic_post_action_transition_regression
  ${pkg}/test/contact_window_interface_offline/native_wait_qualification_regression.cpp)
target_link_libraries(synthetic_post_action_transition_regression PRIVATE mpc_089)
set_target_properties(synthetic_post_action_transition_regression PROPERTIES
  BUILD_RPATH "${TERMINAL_LANDING_DIR};${ACADOS_PREFIX}/lib")
target_link_options(synthetic_post_action_transition_regression PRIVATE "-Wl,--disable-new-dtags")
