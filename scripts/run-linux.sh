#!/usr/bin/env bash
# =============================================================================
# scripts/run-linux.sh — Interactive Linux + BusyBox Launcher for prism-rv
# =============================================================================
#
# Boots upstream OpenSBI + Linux + BusyBox + ext4 VirtIO-blk directly in the
# current terminal with one command:
#
#   ./scripts/run-linux.sh                # 1-hart interactive Linux (default)
#   ./scripts/run-linux.sh --smp 3        # 3-hart SMP Linux
#   ./scripts/run-linux.sh --stats        # Print JIT execution stats on exit
#   ./scripts/run-linux.sh --qemu         # Boot the same image in QEMU to compare
#   ./scripts/run-linux.sh --gdb 1234     # Pause at entry for riscv64-elf-gdb
#
# By default, an ephemeral copy of `disk.ext4` is attached and removed on exit
# so interactive experiments never mutate the clean template image. Pass
# `--persist` (or `--disk <path> --persist`) to keep disk modifications.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

PRISM_BIN="${PRISM_RV_BIN:-${REPO_ROOT}/build/prism-rv}"
LINUX_DIR="${LINUX_WORKLOAD_DIR:-}"
BIOS_PATH="${OPENSBI_BIOS:-}"
KERNEL_PATH=""
INITRD_PATH=""
DISK_PATH=""
CMDLINE="console=ttyS0 earlycon=sbi"
SMP=1
RAM_MB=256
SHOW_STATS=0
USE_QEMU=0
PERSIST_DISK=0
NO_DISK=0
NO_NET=0
NO_REBOOT=0
CONSOLE_MODE=""
AUTO_FETCH=0
USE_ROOTFS=0
ROOTFS_PATH=""
GDB_ADDR=""
HOSTFWD_RULES=()
SHARE_SPECS=()
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [options] [-- <extra prism-rv args>]

Options:
  --smp <N>          Number of RISC-V harts (1..8, default: ${SMP})
  --ram-mb <MB>      Guest RAM size in MiB (default: ${RAM_MB})
  --stats            Print JIT statistics on exit (prism-rv only)
  --qemu             Launch the same artifacts in qemu-system-riscv64 instead
  --gdb [ADDR]       Start GDB stub on ADDR (default: 1234; prism-rv only)
  --console <MODE>   Console routing: auto, uart, or virtio (prism-rv only)
  --hostfwd <SPEC>   Host-to-guest TCP forward (repeatable): tcp:[bind]:hport-[gip]:gport
  --share <SPEC>     Share host dir via VirtIO-fs (repeatable, max 4): <dir>[:<tag>][:ro|:rw]
  --rootfs [FILE]    Boot persistent Alpine ext4 rootfs (default: <linux-dir>/rootfs.ext4)
  --no-net           Disable user-mode VirtIO-net networking (enabled by default)
  --no-reboot        Exit cleanly on guest reboot instead of warm rebooting
  --fetch            Auto-run scripts/fetch-linux.sh if Linux artifacts are missing
  --persist          Attach disk image directly (persist writes instead of temp copy)
  --no-disk          Boot without attaching a VirtIO-blk disk image
  --linux-dir <DIR>  Directory containing Image, initramfs.cpio.gz, disk.ext4
                     (default: tmp/linux, falling back to /tmp/prism-rv-workloads/linux)
  --bios <FILE>      Override OpenSBI fw_dynamic/fw_jump binary path
  --kernel <FILE>    Override Linux Image path
  --initrd <FILE>    Override initramfs.cpio.gz path
  --disk <FILE>      Override ext4 disk image path
  --cmdline <STR>    Override kernel command line (default: "${CMDLINE}")
  -h, --help         Show this help message

Examples:
  ./scripts/run-linux.sh
  ./scripts/run-linux.sh --share ./src:src
  ./scripts/run-linux.sh --rootfs --fetch
  ./scripts/run-linux.sh --hostfwd tcp::8080-:80
  ./scripts/run-linux.sh --fetch --smp 3 --stats
  ./scripts/run-linux.sh --qemu --smp 1
  ./scripts/run-linux.sh -- --exec ir-interp

Inside Linux:
  mount -t ext4 /dev/vda /mnt         # Mount the VirtIO-blk ext4 disk (ephemeral mode)
  mount -t virtiofs host /mnt/host    # Mount a --share host directory
  ip addr show eth0                   # Inspect DHCP IPv4 (10.0.2.15/24)
  reboot -f                           # Warm reboot via OpenSBI SRST
  poweroff -f                         # Clean shutdown via OpenSBI SRST
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smp)
      SMP="$2"
      shift 2
      ;;
    --ram-mb)
      RAM_MB="$2"
      shift 2
      ;;
    --stats)
      SHOW_STATS=1
      shift
      ;;
    --qemu)
      USE_QEMU=1
      shift
      ;;
    --gdb)
      if [[ $# -ge 2 && "$2" != -* ]]; then
        GDB_ADDR="$2"
        shift 2
      else
        GDB_ADDR="1234"
        shift
      fi
      ;;
    --persist)
      PERSIST_DISK=1
      shift
      ;;
    --fetch)
      AUTO_FETCH=1
      shift
      ;;
    --no-disk)
      NO_DISK=1
      shift
      ;;
    --no-net)
      NO_NET=1
      shift
      ;;
    --hostfwd)
      HOSTFWD_RULES+=("$2")
      shift 2
      ;;
    --share)
      SHARE_SPECS+=("$2")
      shift 2
      ;;
    --rootfs)
      USE_ROOTFS=1
      if [[ $# -ge 2 && "$2" != -* ]]; then
        ROOTFS_PATH="$2"
        shift 2
      else
        shift
      fi
      ;;
    --no-reboot)
      NO_REBOOT=1
      shift
      ;;
    --console)
      CONSOLE_MODE="$2"
      shift 2
      ;;
    --linux-dir)
      LINUX_DIR="$2"
      shift 2
      ;;
    --bios)
      BIOS_PATH="$2"
      shift 2
      ;;
    --kernel)
      KERNEL_PATH="$2"
      shift 2
      ;;
    --initrd)
      INITRD_PATH="$2"
      shift 2
      ;;
    --disk)
      DISK_PATH="$2"
      shift 2
      ;;
    --cmdline)
      CMDLINE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "error: unknown option '$1' (use --help for usage)" >&2
      exit 2
      ;;
  esac
done

# Auto-discover Linux workload directory if not explicitly specified:
# prefer persistent `tmp/linux`, then legacy `/tmp/prism-rv-workloads/linux`.
if [[ -z "${LINUX_DIR}" ]]; then
  if [[ -f "${REPO_ROOT}/tmp/linux/Image" ]]; then
    LINUX_DIR="${REPO_ROOT}/tmp/linux"
  elif [[ -f "/tmp/prism-rv-workloads/linux/Image" ]]; then
    LINUX_DIR="/tmp/prism-rv-workloads/linux"
  else
    LINUX_DIR="${REPO_ROOT}/tmp/linux"
  fi
fi

# Auto-fetch artifacts into `${LINUX_DIR}` when requested and missing.
if [[ ${AUTO_FETCH} -eq 1 ]]; then
  if [[ ${USE_ROOTFS} -eq 1 && ! -f "${ROOTFS_PATH:-${LINUX_DIR}/rootfs.ext4}" ]]; then
    "${SCRIPT_DIR}/fetch-linux.sh" --out-dir "${LINUX_DIR}" --rootfs
  elif [[ ! -f "${KERNEL_PATH:-${LINUX_DIR}/Image}" || ! -f "${INITRD_PATH:-${LINUX_DIR}/initramfs.cpio.gz}" ]]; then
    "${SCRIPT_DIR}/fetch-linux.sh" --out-dir "${LINUX_DIR}"
  fi
fi

# Resolve OpenSBI firmware if not explicitly provided.
if [[ -z "${BIOS_PATH}" ]]; then
  for candidate in \
    "${LINUX_DIR}/opensbi-riscv64-generic-fw_dynamic.bin" \
    "${LINUX_DIR}/fw_dynamic.bin" \
    "${LINUX_DIR}/fw_jump.bin" \
    "/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin" \
    "/usr/local/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin" \
    "/usr/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"; do
    if [[ -f "${candidate}" ]]; then
      BIOS_PATH="${candidate}"
      break
    fi
  done
fi

KERNEL_PATH="${KERNEL_PATH:-${LINUX_DIR}/Image}"
INITRD_PATH="${INITRD_PATH:-${LINUX_DIR}/initramfs.cpio.gz}"
if [[ ${USE_ROOTFS} -eq 1 ]]; then
  DISK_PATH="${ROOTFS_PATH:-${LINUX_DIR}/rootfs.ext4}"
  PERSIST_DISK=1
  if [[ "${CMDLINE}" != *"root="* ]]; then
    CMDLINE="${CMDLINE} root=/dev/vda"
  fi
  if [[ ! -f "${DISK_PATH}" ]]; then
    echo "error: persistent rootfs image not found at '${DISK_PATH}'." >&2
    echo "Run './scripts/fetch-linux.sh --rootfs' first (or pass --rootfs --fetch)." >&2
    exit 1
  fi
else
  DISK_PATH="${DISK_PATH:-${LINUX_DIR}/disk.ext4}"
fi

if [[ ${USE_QEMU} -eq 0 && ! -x "${PRISM_BIN}" ]]; then
  echo "error: prism-rv binary not found at '${PRISM_BIN}'." >&2
  echo "Build it first with: cmake --build --preset default" >&2
  exit 1
fi

if [[ ${USE_QEMU} -eq 1 ]] && ! command -v qemu-system-riscv64 >/dev/null 2>&1; then
  echo "error: qemu-system-riscv64 not found in PATH." >&2
  exit 1
fi

if [[ -z "${BIOS_PATH}" || ! -f "${BIOS_PATH}" ]]; then
  echo "error: OpenSBI firmware not found (set OPENSBI_BIOS or pass --bios)." >&2
  exit 1
fi

if [[ ! -f "${KERNEL_PATH}" ]]; then
  echo "error: Linux kernel Image not found at '${KERNEL_PATH}'." >&2
  echo "Run './scripts/fetch-linux.sh' first (or pass --fetch / --linux-dir <dir>)." >&2
  exit 1
fi

if [[ ! -f "${INITRD_PATH}" ]]; then
  echo "error: initramfs not found at '${INITRD_PATH}'." >&2
  echo "Run './scripts/fetch-linux.sh' first (or pass --fetch / --linux-dir <dir>)." >&2
  exit 1
fi

TMP_DISK=""
cleanup() {
  if [[ -n "${TMP_DISK}" && -f "${TMP_DISK}" ]]; then
    rm -f "${TMP_DISK}"
  fi
}
trap cleanup EXIT

ACTIVE_DISK=""
DISK_MODE="none"
if [[ ${NO_DISK} -eq 0 && -f "${DISK_PATH}" ]]; then
  if [[ ${PERSIST_DISK} -eq 1 ]]; then
    ACTIVE_DISK="${DISK_PATH}"
    DISK_MODE="persistent (${ACTIVE_DISK})"
  else
    TMP_DISK="$(mktemp "${TMPDIR:-/tmp}/prism-rv-disk.ext4.XXXXXX")"
    cp "${DISK_PATH}" "${TMP_DISK}"
    ACTIVE_DISK="${TMP_DISK}"
    DISK_MODE="ephemeral copy of ${DISK_PATH}"
  fi
fi

if [[ ${USE_QEMU} -eq 1 ]]; then
  CMD=(
    qemu-system-riscv64
    -machine virt
    -cpu rv64
    -m "${RAM_MB}M"
    -smp "${SMP}"
    -bios "${BIOS_PATH}"
    -kernel "${KERNEL_PATH}"
    -initrd "${INITRD_PATH}"
    -append "${CMDLINE}"
    -nographic
    -no-reboot
  )
  if [[ -n "${ACTIVE_DISK}" ]]; then
    CMD+=(
      -drive "file=${ACTIVE_DISK},format=raw,id=hd0,if=none"
      -device virtio-blk-device,drive=hd0
    )
  fi
  if [[ ${NO_NET} -eq 0 ]]; then
    QEMU_NETDEV="user,id=net0"
    for rule in "${HOSTFWD_RULES[@]}"; do
      QEMU_NETDEV+=",hostfwd=${rule}"
    done
    CMD+=(
      -netdev "${QEMU_NETDEV}"
      -device virtio-net-device,netdev=net0
    )
  fi
  if [[ ${#SHARE_SPECS[@]} -gt 0 ]]; then
    echo "warning: --share requires an external virtiofsd daemon under --qemu and is ignored here." >&2
  fi
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
  fi
  ENGINE="qemu-system-riscv64"
else
  CMD=(
    "${PRISM_BIN}"
    --bios "${BIOS_PATH}"
    --kernel "${KERNEL_PATH}"
    --initrd "${INITRD_PATH}"
    --cmdline "${CMDLINE}"
    --ram-mb "${RAM_MB}"
    --smp "${SMP}"
  )
  if [[ -n "${ACTIVE_DISK}" ]]; then
    CMD+=(--drive "${ACTIVE_DISK}")
  fi
  if [[ ${NO_NET} -eq 0 ]]; then
    CMD+=(--net user)
    for rule in "${HOSTFWD_RULES[@]}"; do
      CMD+=(--hostfwd "${rule}")
    done
  fi
  for share in "${SHARE_SPECS[@]}"; do
    CMD+=(--share "${share}")
  done
  if [[ ${SHOW_STATS} -eq 1 ]]; then
    CMD+=(--stats)
  fi
  if [[ -n "${CONSOLE_MODE}" ]]; then
    CMD+=(--console "${CONSOLE_MODE}")
  fi
  if [[ ${NO_REBOOT} -eq 1 ]]; then
    CMD+=(--no-reboot)
  fi
  if [[ -n "${GDB_ADDR}" ]]; then
    CMD+=(--gdb "${GDB_ADDR}")
  fi
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
  fi
  ENGINE="prism-rv"
fi

echo "==> Booting Linux with ${ENGINE} (smp=${SMP}, ram=${RAM_MB} MiB, disk=${DISK_MODE})" >&2
if [[ ${USE_ROOTFS} -eq 1 ]]; then
  echo "==> Persistent Alpine rootfs mounted at / (/dev/vda); 'poweroff -f' to exit cleanly." >&2
else
  echo "==> Tip: run 'mount -t ext4 /dev/vda /mnt' inside Linux; 'poweroff -f' to exit cleanly." >&2
fi
if [[ ${#SHARE_SPECS[@]} -gt 0 ]]; then
  echo "==> Tip: mount shared dir inside Linux with 'mount -t virtiofs <tag> /mnt/host'." >&2
fi

"${CMD[@]}"
