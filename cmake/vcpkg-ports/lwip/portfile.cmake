vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO lwip-tcpip/lwip
    REF STABLE-2_2_1_RELEASE
    SHA512 50da620efa071b8ed0180941d0873e4cc6784d03b028ed08a717a0d3dc7212fc843686a2fe5b19275f95d770927913b401a52ef40c94eec545f78906216123df
    HEAD_REF master
    PATCHES
        transparent-proxy.patch
)

file(MAKE_DIRECTORY "${SOURCE_PATH}/prism_port/arch")
file(COPY
    "${CMAKE_CURRENT_LIST_DIR}/CMakeLists.txt"
    "${CMAKE_CURRENT_LIST_DIR}/lwip-config.cmake.in"
    "${CMAKE_CURRENT_LIST_DIR}/sys_arch.c"
    DESTINATION "${SOURCE_PATH}"
)
file(COPY
    "${CMAKE_CURRENT_LIST_DIR}/lwipopts.h"
    DESTINATION "${SOURCE_PATH}/prism_port"
)
file(COPY
    "${CMAKE_CURRENT_LIST_DIR}/arch/cc.h"
    DESTINATION "${SOURCE_PATH}/prism_port/arch"
)

vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
)

vcpkg_cmake_install()

vcpkg_cmake_config_fixup(
    PACKAGE_NAME lwip
    CONFIG_PATH lib/cmake/lwip
)

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include")
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/share")

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/COPYING")
