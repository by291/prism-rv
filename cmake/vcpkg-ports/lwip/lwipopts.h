#ifndef PRISM_LWIPOPTS_H
#define PRISM_LWIPOPTS_H

/* Bare single-threaded `NO_SYS=1` mode driven exclusively by `IoEventLoop`. */
#define NO_SYS 1
#define LWIP_TIMERS 1
#define SYS_LIGHTWEIGHT_PROT 0
#define LWIP_NETCONN 0
#define LWIP_SOCKET 0

/* IPv4 + TCP core only; L2/ARP, DHCP, ICMP, and UDP NAT live in C++20 `prism_net`. */
#define LWIP_IPV4 1
#define LWIP_IPV6 0
#define LWIP_TCP 1
#define LWIP_UDP 0
#define LWIP_ICMP 0
#define LWIP_RAW 0
#define LWIP_ARP 0
#define LWIP_ETHERNET 0
#define LWIP_DHCP 0
#define LWIP_DNS 0
#define LWIP_IGMP 0
#define LWIP_AUTOIP 0
#define LWIP_NETIF_LOOPBACK 0
#define LWIP_HAVE_LOOPIF 0
#define LWIP_SINGLE_NETIF 0

/* Enable the transparent TCP proxy patch (foreign dest IP + wildcard port 0). */
#define LWIP_TCP_TRANSPARENT_PROXY 1

/* Delegate allocations to libc malloc so ASan/UBSan tracks every pbuf/PCB cleanly. */
#define MEM_LIBC_MALLOC 1
#define MEMP_MEM_MALLOC 1
#define MEM_ALIGNMENT 8

/* Raw L3 netif (14-byte Ethernet framing is added/stripped by `UserNetBackend`). */
#define PBUF_LINK_HLEN 0

/* Tuned TCP windows for smooth guest `wget` / HTTPS / `apk add` throughput. */
#define TCP_MSS 1460
#define LWIP_WND_SCALE 1
#define TCP_RCV_SCALE 2
#define TCP_WND (64 * TCP_MSS)
#define TCP_SND_BUF (64 * TCP_MSS)
#define TCP_SND_QUEUELEN 256
#define TCP_LISTEN_BACKLOG 1
#define TCP_DEFAULT_LISTEN_BACKLOG 64
#define LWIP_TCP_KEEPALIVE 1
#define LWIP_TCP_SACK_OUT 1
#define LWIP_CALLBACK_API 1

/* Software IPv4 & TCP checksum verification and generation. */
#define CHECKSUM_GEN_IP 1
#define CHECKSUM_GEN_TCP 1
#define CHECKSUM_CHECK_IP 1
#define CHECKSUM_CHECK_TCP 1
#define LWIP_CHKSUM_ALGORITHM 3

/* Silence statistics and verbose debug output. */
#define LWIP_STATS 0
#define LWIP_STATS_DISPLAY 0
#define LWIP_DEBUG 0

#endif /* PRISM_LWIPOPTS_H */
