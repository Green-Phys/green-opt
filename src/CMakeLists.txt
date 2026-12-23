project(opt-lib CXX)

# Require version 3.4 or later to ensure compatibility with CUDA.
# Prefer Eigen's native config package (Eigen3Config.cmake, shipped since
# 3.3.1), which reliably sets Eigen3_VERSION. Fall back to legacy module
# mode, whose FindEigen3.cmake reports the version in EIGEN3_VERSION_STRING
# (leaving Eigen3_VERSION empty), so normalise it into Eigen3_VERSION.
# Don't pass the version to find_package: Eigen's version file treats a
# "3.4" request as "3.4.x only" and would reject Eigen 5.
find_package(Eigen3 CONFIG QUIET)
if (NOT Eigen3_FOUND)
    find_package(Eigen3 MODULE REQUIRED)
    set(Eigen3_VERSION "${EIGEN3_VERSION_STRING}")
endif ()
if (Eigen3_VERSION VERSION_LESS 3.4)
    message(FATAL_ERROR "green-opt requires Eigen >= 3.4 (found ${Eigen3_VERSION})")
endif ()

add_library(opt INTERFACE)
target_include_directories(opt INTERFACE .)
target_link_libraries(opt INTERFACE Eigen3::Eigen GREEN::UTILS)
