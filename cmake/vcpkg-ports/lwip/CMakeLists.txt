cmake_minimum_required(VERSION 3.24)
project(lwip VERSION 2.2.1 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Minimal `NO_SYS=1` IPv4 + TCP source set for `prism-rv` user-mode NAT.
set(LWIP_PORT_SOURCES
    src/core/init.c
    src/core/def.c
    src/core/inet_chksum.c
    src/core/ip.c
    src/core/mem.c
    src/core/memp.c
    src/core/netif.c
    src/core/pbuf.c
    src/core/raw.c
    src/core/stats.c
    src/core/sys.c
    src/core/tcp.c
    src/core/tcp_in.c
    src/core/tcp_out.c
    src/core/timeouts.c
    src/core/ipv4/ip4.c
    src/core/ipv4/ip4_addr.c
    src/core/ipv4/ip4_frag.c
    src/api/err.c
    sys_arch.c
)

add_library(lwip STATIC ${LWIP_PORT_SOURCES})

target_include_directories(lwip
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/prism_port>
        $<INSTALL_INTERFACE:include/lwip_port>
)

if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(lwip PRIVATE -O2 -Wno-unused-parameter)
endif()

include(CMakePackageConfigHelpers)

install(TARGETS lwip
    EXPORT lwip-targets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY src/include/lwip
    DESTINATION include/lwip_port
)
install(DIRECTORY prism_port/
    DESTINATION include/lwip_port
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/lwip-config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/lwip-config.cmake"
    INSTALL_DESTINATION lib/cmake/lwip
)

install(EXPORT lwip-targets
    FILE lwip-targets.cmake
    NAMESPACE lwip::
    DESTINATION lib/cmake/lwip
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/lwip-config.cmake"
    DESTINATION lib/cmake/lwip
)
