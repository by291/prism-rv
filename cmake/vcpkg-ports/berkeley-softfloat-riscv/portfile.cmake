vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO ucb-bar/berkeley-softfloat-3
    REF b64af41c3276f97f0e181920400ee056b9c88037
    SHA512 8420c29faa7ff57e06d6758b03e81ca0630c59946bc031e8611f1449e23634cf901b502161f2c1423c0cff949b5481445e36a3aa53dc885b61ca2c673b3ba567
    HEAD_REF master
)

file(COPY
    "${CMAKE_CURRENT_LIST_DIR}/CMakeLists.txt"
    "${CMAKE_CURRENT_LIST_DIR}/platform.h"
    "${CMAKE_CURRENT_LIST_DIR}/berkeley-softfloat-riscv-config.cmake.in"
    DESTINATION "${SOURCE_PATH}"
)

vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
)

vcpkg_cmake_install()

vcpkg_cmake_config_fixup(
    PACKAGE_NAME berkeley-softfloat-riscv
    CONFIG_PATH lib/cmake/berkeley-softfloat-riscv
)

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include")
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/share")

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/COPYING.txt")
