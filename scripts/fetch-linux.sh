#!/usr/bin/env bash
# =============================================================================
# scripts/fetch-linux.sh — Download & Assemble Upstream Alpine RISC-V Linux
# =============================================================================
#
# Fetches official upstream Alpine Linux `riscv64` packages and assembles a
# self-contained Linux + BusyBox + ext4 workload under `tmp/linux/` (which
# is gitignored and persists across reboots):
#   - `Image`             : Upstream Linux LTS RISC-V kernel (`linux-lts`)
#   - `initramfs.cpio.gz` : BusyBox static + e2fsprogs + musl + VirtIO modules
#   - `disk.ext4`         : 8 MiB ext4 VirtIO-blk image seeded with `/seed.txt`
#   - `rootfs.ext4`       : Optional persistent Alpine minirootfs ext4 image (`--rootfs`)
#
# Usage:
#   ./scripts/fetch-linux.sh                    # Build into tmp/linux
#   ./scripts/fetch-linux.sh --rootfs           # Also build persistent Alpine rootfs.ext4
#   ./scripts/fetch-linux.sh --rebuild-initramfs # Rebuild initramfs offline from cached APKs
#   ./scripts/fetch-linux.sh --force            # Re-download and rebuild all
#   ./scripts/fetch-linux.sh --out-dir <DIR>    # Custom output directory
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR="${LINUX_WORKLOAD_DIR:-${REPO_ROOT}/tmp/linux}"
ALPINE_MIRROR="${ALPINE_MIRROR:-https://dl-cdn.alpinelinux.org/alpine}"
ALPINE_BRANCH="${ALPINE_BRANCH:-v3.21}"
DISK_MB=8
ROOTFS_MB=256
BUILD_ROOTFS=0
FORCE=0
REBUILD_INITRAMFS=0
PRISM_BIN="${PRISM_RV_BIN:-${REPO_ROOT}/build/prism-rv}"
BIOS_PATH="${OPENSBI_BIOS:-}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --out-dir <DIR>       Output directory (default: ${OUT_DIR})
  --mirror <URL>        Alpine mirror base URL (default: ${ALPINE_MIRROR})
  --branch <VER>        Alpine branch (default: ${ALPINE_BRANCH})
  --disk-mb <MB>        Size of disk.ext4 in MiB (default: ${DISK_MB})
  --rootfs              Also build persistent Alpine minirootfs image (rootfs.ext4)
  --rootfs-mb <MB>      Size of rootfs.ext4 in MiB (default: ${ROOTFS_MB})
  --bios <FILE>         OpenSBI firmware (used if self-bootstrapping ext4 images)
  --rebuild-initramfs   Rebuild initramfs.cpio.gz offline using cached APKs
  --force               Re-download APKs and rebuild all artifacts
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --mirror)
      ALPINE_MIRROR="$2"
      shift 2
      ;;
    --branch)
      ALPINE_BRANCH="$2"
      shift 2
      ;;
    --disk-mb)
      DISK_MB="$2"
      shift 2
      ;;
    --rootfs)
      BUILD_ROOTFS=1
      shift
      ;;
    --rootfs-mb)
      ROOTFS_MB="$2"
      shift 2
      ;;
    --bios)
      BIOS_PATH="$2"
      shift 2
      ;;
    --rebuild-initramfs)
      REBUILD_INITRAMFS=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1' (use --help for usage)" >&2
      exit 2
      ;;
  esac
done

REQUIRED_TOOLS=(tar gzip cpio python3)
if [[ ${REBUILD_INITRAMFS} -eq 0 ]]; then
  REQUIRED_TOOLS=(curl "${REQUIRED_TOOLS[@]}")
fi
for tool in "${REQUIRED_TOOLS[@]}"; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "error: required tool '${tool}' not found in PATH." >&2
    exit 1
  fi
done

if [[ ${FORCE} -eq 0 && ${REBUILD_INITRAMFS} -eq 0 && -f "${OUT_DIR}/Image" && -f "${OUT_DIR}/initramfs.cpio.gz" && -f "${OUT_DIR}/disk.ext4" ]]; then
  if [[ ${BUILD_ROOTFS} -eq 0 || -f "${OUT_DIR}/rootfs.ext4" ]]; then
    echo "==> Linux artifacts already present in ${OUT_DIR} (pass --rebuild-initramfs or --force to rebuild)."
    exit 0
  fi
fi

REPO_URL="${ALPINE_MIRROR%/}/${ALPINE_BRANCH}/main/riscv64"
APKS_DIR="${OUT_DIR}/apks"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/prism-rv-fetch-linux.XXXXXX")"
trap 'rm -rf "${WORK_DIR}"' EXIT

mkdir -p "${OUT_DIR}" "${APKS_DIR}"

PACKAGES=(
  linux-lts
  busybox-static
  musl
  e2fsprogs
  e2fsprogs-libs
  libblkid
  libuuid
  libcom_err
  libeconf
)

declare -a APK_FILES=()
LINUX_APK=""
BUSYBOX_APK=""

if [[ ${REBUILD_INITRAMFS} -eq 1 && ${FORCE} -eq 0 ]]; then
  echo "==> Rebuilding initramfs offline from cached APKs in ${APKS_DIR}"
  for pkg in "${PACKAGES[@]}"; do
    cached="$(ls -t "${APKS_DIR}/${pkg}"-[0-9]*.apk 2>/dev/null | head -n 1 || true)"
    if [[ -z "${cached}" || ! -f "${cached}" ]]; then
      echo "error: cached APK for '${pkg}' not found in ${APKS_DIR} (run without --rebuild-initramfs to download)" >&2
      exit 1
    fi
    echo "  -> Using cached $(basename "${cached}")"
    if [[ "${pkg}" == "linux-lts" ]]; then
      LINUX_APK="${cached}"
    elif [[ "${pkg}" == "busybox-static" ]]; then
      BUSYBOX_APK="${cached}"
    else
      APK_FILES+=("${cached}")
    fi
  done
else
  echo "==> Fetching Alpine ${ALPINE_BRANCH} (riscv64) APKINDEX from ${REPO_URL}"
  INDEX_TAR="${WORK_DIR}/APKINDEX.tar.gz"
  curl -fSL --retry 3 -o "${INDEX_TAR}" "${REPO_URL}/APKINDEX.tar.gz"
  tar -xzf "${INDEX_TAR}" -C "${WORK_DIR}" APKINDEX

  # Resolve exact `<pkg>-<ver>.apk` filenames from APKINDEX.
  RESOLVED_LIST="$(python3 - "${WORK_DIR}/APKINDEX" "${PACKAGES[@]}" <<'PY'
import sys

index_path = sys.argv[1]
wanted = sys.argv[2:]
versions = {}

cur_pkg = None
cur_ver = None
with open(index_path, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.rstrip("\n")
        if not line:
            if cur_pkg and cur_ver:
                versions[cur_pkg] = cur_ver
            cur_pkg = None
            cur_ver = None
        elif line.startswith("P:"):
            cur_pkg = line[2:]
        elif line.startswith("V:"):
            cur_ver = line[2:]
if cur_pkg and cur_ver:
    versions[cur_pkg] = cur_ver

missing = [p for p in wanted if p not in versions]
if missing:
    sys.stderr.write(f"error: packages missing from APKINDEX: {missing}\n")
    sys.exit(1)

for p in wanted:
    print(f"{p} {p}-{versions[p]}.apk")
PY
)"

  while read -r pkg filename; do
    dest="${APKS_DIR}/${filename}"
    if [[ ${FORCE} -eq 1 || ! -f "${dest}" ]]; then
      echo "  -> Downloading ${filename}"
      curl -fSL --retry 3 -o "${dest}.part" "${REPO_URL}/${filename}"
      mv "${dest}.part" "${dest}"
    else
      echo "  -> Using cached ${filename}"
    fi
    if [[ "${pkg}" == "linux-lts" ]]; then
      LINUX_APK="${dest}"
    elif [[ "${pkg}" == "busybox-static" ]]; then
      BUSYBOX_APK="${dest}"
    else
      APK_FILES+=("${dest}")
    fi
  done <<< "${RESOLVED_LIST}"
fi

echo "==> Extracting Linux kernel Image and VirtIO modules"
KERNEL_STAGE="${WORK_DIR}/kernel"
INITRAMFS_ROOT="${WORK_DIR}/initramfs_root"
mkdir -p "${KERNEL_STAGE}" "${INITRAMFS_ROOT}/bin" "${INITRAMFS_ROOT}/dev" \
  "${INITRAMFS_ROOT}/etc" "${INITRAMFS_ROOT}/lib/modules" "${INITRAMFS_ROOT}/mnt" \
  "${INITRAMFS_ROOT}/mnt/host" "${INITRAMFS_ROOT}/newroot" "${INITRAMFS_ROOT}/proc" \
  "${INITRAMFS_ROOT}/sbin" "${INITRAMFS_ROOT}/sys" "${INITRAMFS_ROOT}/tmp"
chmod 1777 "${INITRAMFS_ROOT}/tmp"

# Alpine APKs contain concatenated gzip streams; bsdtar/GNU tar may warn on trailing
# signatures while extracting the data stream cleanly.
tar -xzf "${LINUX_APK}" -C "${KERNEL_STAGE}" 2>/dev/null || true

if [[ ! -f "${KERNEL_STAGE}/boot/vmlinuz-lts" ]]; then
  echo "error: failed to extract boot/vmlinuz-lts from ${LINUX_APK}" >&2
  exit 1
fi
# Alpine packages RISC-V `vmlinuz-lts` as a gzip-compressed `Image.gz`;
# decompress to raw uncompressed RISC-V `Image` for OpenSBI `fw_dynamic`.
if gzip -t "${KERNEL_STAGE}/boot/vmlinuz-lts" 2>/dev/null; then
  gzip -dc "${KERNEL_STAGE}/boot/vmlinuz-lts" > "${OUT_DIR}/Image"
else
  cp "${KERNEL_STAGE}/boot/vmlinuz-lts" "${OUT_DIR}/Image"
fi

for mod in virtio_ring virtio virtio_mmio virtio_blk virtio-rng virtio_console af_packet failover net_failover virtio_net fuse virtiofs; do
  mod_src="$(find "${KERNEL_STAGE}/lib/modules" -type f \( -name "${mod}.ko.gz" -o -name "${mod}.ko" \) | head -n 1)"
  if [[ -z "${mod_src}" ]]; then
    echo "error: kernel module '${mod}' not found in ${LINUX_APK}" >&2
    exit 1
  fi
  if [[ "${mod_src}" == *.gz ]]; then
    gzip -dc "${mod_src}" > "${INITRAMFS_ROOT}/lib/modules/${mod}.ko"
  else
    cp "${mod_src}" "${INITRAMFS_ROOT}/lib/modules/${mod}.ko"
  fi
done

echo "==> Assembling initramfs.cpio.gz"
BUSYBOX_STAGE="${WORK_DIR}/busybox"
mkdir -p "${BUSYBOX_STAGE}"
tar -xzf "${BUSYBOX_APK}" -C "${BUSYBOX_STAGE}" 2>/dev/null || true
if [[ -f "${BUSYBOX_STAGE}/bin/busybox.static" ]]; then
  cp "${BUSYBOX_STAGE}/bin/busybox.static" "${INITRAMFS_ROOT}/bin/busybox"
elif [[ -f "${BUSYBOX_STAGE}/bin/busybox" ]]; then
  cp "${BUSYBOX_STAGE}/bin/busybox" "${INITRAMFS_ROOT}/bin/busybox"
else
  echo "error: busybox binary not found in ${BUSYBOX_APK}" >&2
  exit 1
fi
chmod 0755 "${INITRAMFS_ROOT}/bin/busybox"

for apk in "${APK_FILES[@]}"; do
  tar -xzf "${apk}" -C "${INITRAMFS_ROOT}" 2>/dev/null || true
done

# Strip Alpine package metadata files from rootfs.
rm -f "${INITRAMFS_ROOT}"/.SIGN.* "${INITRAMFS_ROOT}/.PKGINFO" \
  "${INITRAMFS_ROOT}/.pre-install" "${INITRAMFS_ROOT}/.post-install" \
  "${INITRAMFS_ROOT}/.pre-upgrade" "${INITRAMFS_ROOT}/.post-upgrade" \
  "${INITRAMFS_ROOT}/.trigger"

cat > "${INITRAMFS_ROOT}/etc/udhcpc.script" <<'EOF'
#!/bin/sh
case "$1" in
  deconfig)
    ip addr flush dev "$interface" 2>/dev/null || true
    ip link set "$interface" up
    ;;
  bound|renew)
    ip addr flush dev "$interface" 2>/dev/null || true
    ip addr add "$ip/${mask:-24}" dev "$interface"
    if [ -n "$router" ]; then
      ip route del default 2>/dev/null || true
      for r in $router; do
        ip route add default via "$r" dev "$interface"
        break
      done
    fi
    if [ -n "$dns" ]; then
      : > /etc/resolv.conf
      for d in $dns; do
        echo "nameserver $d" >> /etc/resolv.conf
      done
    fi
    ;;
esac
EOF
chmod 0755 "${INITRAMFS_ROOT}/etc/udhcpc.script"

cat > "${INITRAMFS_ROOT}/init" <<'EOF'
#!/bin/busybox sh
/bin/busybox --install -s /bin
ln -sf /bin/busybox /sbin/init
ln -sf /bin/busybox /sbin/poweroff
ln -sf /bin/busybox /sbin/reboot
ln -sf /bin/busybox /sbin/halt

mount -t proc none /proc
mount -t sysfs none /sys
mount -t devtmpfs none /dev 2>/dev/null || mdev -s

insmod /lib/modules/virtio_ring.ko
insmod /lib/modules/virtio.ko
insmod /lib/modules/virtio_mmio.ko
insmod /lib/modules/virtio_blk.ko
insmod /lib/modules/virtio-rng.ko 2>/dev/null || true
insmod /lib/modules/virtio_console.ko 2>/dev/null || true
insmod /lib/modules/af_packet.ko 2>/dev/null || true
insmod /lib/modules/failover.ko 2>/dev/null || true
insmod /lib/modules/net_failover.ko 2>/dev/null || true
insmod /lib/modules/virtio_net.ko 2>/dev/null || true
insmod /lib/modules/fuse.ko 2>/dev/null || true
insmod /lib/modules/virtiofs.ko 2>/dev/null || true
mdev -s

CONSOLE_DEV="ttyS0"
if [ -c /dev/hvc0 ]; then
  CONSOLE_DEV="hvc0"
fi

# Optional persistent rootfs boot (`root=/dev/vda` on kernel cmdline):
# mount the ext4 root filesystem and pivot into `/sbin/init` via `switch_root`.
ROOT_DEV=""
for arg in $(cat /proc/cmdline); do
  case "$arg" in
    root=*) ROOT_DEV="${arg#root=}" ;;
  esac
done

if [ -n "$ROOT_DEV" ]; then
  tries=0
  while [ ! -b "$ROOT_DEV" ] && [ "$tries" -lt 40 ]; do
    mdev -s
    sleep 0.05 2>/dev/null || true
    tries=$((tries + 1))
  done
  if [ -b "$ROOT_DEV" ] && mount -t ext4 -o rw "$ROOT_DEV" /newroot; then
    if [ -f /newroot/etc/inittab ] && grep -q '# prism-rv-console' /newroot/etc/inittab; then
      sed -i "s|^[^:]*::respawn:-/bin/sh # prism-rv-console|${CONSOLE_DEV}::respawn:-/bin/sh # prism-rv-console|" /newroot/etc/inittab
    fi
    umount /proc 2>/dev/null || true
    umount /sys 2>/dev/null || true
    umount /dev 2>/dev/null || true
    exec switch_root /newroot /sbin/init
  else
    echo "prism-rv init: failed to mount persistent root '$ROOT_DEV', falling back to initramfs" >&2
  fi
fi

ip link set lo up 2>/dev/null || true
ip addr add 127.0.0.1/8 dev lo 2>/dev/null || true
if [ -d /sys/class/net/eth0 ]; then
  ip link set eth0 up
  udhcpc -i eth0 -n -q -t 3 -T 1 -s /etc/udhcpc.script >/dev/null 2>&1 || true
fi

cat > /etc/profile <<'PROFILE'
export PATH=/bin:/sbin:/usr/bin:/usr/sbin
export PS1='# '
export TERM=xterm-256color
PROFILE

cat > /etc/inittab <<INITTAB
::sysinit:/bin/true
${CONSOLE_DEV}::respawn:-/bin/sh
::ctrlaltdel:/sbin/reboot
::shutdown:/bin/umount -a -r
INITTAB

exec /sbin/init
EOF
chmod 0755 "${INITRAMFS_ROOT}/init"

(
  cd "${INITRAMFS_ROOT}"
  find . | LC_ALL=C sort | cpio -o -H newc --quiet | gzip -9 > "${OUT_DIR}/initramfs.cpio.gz"
)

if [[ ${REBUILD_INITRAMFS} -eq 1 && ${FORCE} -eq 0 && ${BUILD_ROOTFS} -eq 0 && -f "${OUT_DIR}/disk.ext4" ]]; then
  echo "==> Preserving existing ${OUT_DIR}/disk.ext4"
  echo "==> Ready:"
  ls -lh "${OUT_DIR}/Image" "${OUT_DIR}/initramfs.cpio.gz" "${OUT_DIR}/disk.ext4"
  echo "==> Launch interactive Linux with: ./scripts/run-linux.sh"
  exit 0
fi

# Resolve host `mke2fs` (if installed) or OpenSBI BIOS for guest self-bootstrapping.
HOST_MKE2FS=""
for candidate in mke2fs /opt/homebrew/opt/e2fsprogs/sbin/mke2fs /usr/local/opt/e2fsprogs/sbin/mke2fs /sbin/mke2fs; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    HOST_MKE2FS="$(command -v "${candidate}")"
    break
  fi
done

resolve_bios() {
  if [[ -z "${BIOS_PATH}" ]]; then
    for candidate in \
      "${OUT_DIR}/opensbi-riscv64-generic-fw_dynamic.bin" \
      "/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin" \
      "/usr/local/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin" \
      "/usr/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"; do
      if [[ -f "${candidate}" ]]; then
        BIOS_PATH="${candidate}"
        break
      fi
    done
  fi
}

if [[ ${FORCE} -eq 1 || ! -f "${OUT_DIR}/disk.ext4" ]]; then
echo "==> Creating ${DISK_MB} MiB ext4 disk image (${OUT_DIR}/disk.ext4)"
DISK_TMP="${WORK_DIR}/disk.ext4"
dd if=/dev/zero of="${DISK_TMP}" bs=1048576 count="${DISK_MB}" 2>/dev/null

if [[ -n "${HOST_MKE2FS}" ]]; then
  SEED_DIR="${WORK_DIR}/ext4_seed"
  mkdir -p "${SEED_DIR}"
  echo "prism-ext4-seed" > "${SEED_DIR}/seed.txt"
  "${HOST_MKE2FS}" -q -t ext4 -d "${SEED_DIR}" -F "${DISK_TMP}"
else
  # Self-bootstrap `disk.ext4` using the freshly built Linux + guest `mke2fs`
  # inside `prism-rv` (or `qemu-system-riscv64` fallback) — zero extra host deps.
  resolve_bios

  if [[ -z "${BIOS_PATH}" || ! -f "${BIOS_PATH}" ]]; then
    echo "error: neither host mke2fs nor OpenSBI BIOS was found to format disk.ext4." >&2
    echo "Install e2fsprogs (brew install e2fsprogs) or pass --bios <fw_dynamic.bin>." >&2
    exit 1
  fi

  if [[ -x "${PRISM_BIN}" ]]; then
    BOOT_CMD=(
      "${PRISM_BIN}"
      --bios "${BIOS_PATH}"
      --kernel "${OUT_DIR}/Image"
      --initrd "${OUT_DIR}/initramfs.cpio.gz"
      --cmdline "console=ttyS0 earlycon=sbi"
      --drive "${DISK_TMP}"
      --ram-mb 256
      --smp 1
    )
    echo "  -> Formatting disk.ext4 via guest Linux in prism-rv"
  elif command -v qemu-system-riscv64 >/dev/null 2>&1; then
    BOOT_CMD=(
      qemu-system-riscv64
      -machine virt -cpu rv64 -m 256M -smp 1
      -bios "${BIOS_PATH}"
      -kernel "${OUT_DIR}/Image"
      -initrd "${OUT_DIR}/initramfs.cpio.gz"
      -append "console=ttyS0 earlycon=sbi"
      -drive "file=${DISK_TMP},format=raw,id=hd0,if=none"
      -device virtio-blk-device,drive=hd0
      -nographic -no-reboot
    )
    echo "  -> Formatting disk.ext4 via guest Linux in qemu-system-riscv64"
  else
    echo "error: build prism-rv (cmake --build --preset default) or install e2fsprogs to format disk.ext4." >&2
    exit 1
  fi

  python3 - "${BOOT_CMD[@]}" <<'PY'
import os
import pty
import select
import subprocess
import sys
import time

cmd = sys.argv[1:]
mfd, sfd = pty.openpty()
proc = subprocess.Popen(cmd, stdin=sfd, stdout=sfd, stderr=sfd, close_fds=True)
os.close(sfd)

buf = bytearray()
deadline = time.monotonic() + 30.0

def wait_for(marker: bytes | None) -> bool:
    while time.monotonic() < deadline:
        r, _, _ = select.select([mfd], [], [], 0.05)
        if r:
            try:
                chunk = os.read(mfd, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            if marker is not None and marker in buf:
                return True
        if proc.poll() is not None:
            break
    return marker is None or marker in buf

if not wait_for(b"\n# "):
    proc.kill()
    os.close(mfd)
    sys.stderr.write(buf.decode("utf-8", "replace")[-2000:] + "\n")
    sys.exit("error: guest Linux failed to reach shell prompt while formatting disk.ext4")

mkfs_cmd = (
    "mke2fs -q -t ext4 -F /dev/vda && "
    "mount -t ext4 /dev/vda /mnt && "
    "echo prism-ext4-seed > /mnt/seed.txt && "
    "sync && umount /mnt && "
    "echo __MKFS''_OK__ || echo __MKFS''_FAIL__\n"
)
os.write(mfd, mkfs_cmd.encode())
if not wait_for(b"\n__MKFS_OK__"):
    proc.kill()
    os.close(mfd)
    sys.stderr.write(buf.decode("utf-8", "replace")[-2000:] + "\n")
    sys.exit("error: guest mke2fs failed while creating disk.ext4")

os.write(mfd, b"poweroff -f\n")
wait_for(None)
rc = proc.wait(timeout=10)
os.close(mfd)
if rc != 0:
    sys.exit(f"error: guest exited with status {rc}")
PY
fi

mv "${DISK_TMP}" "${OUT_DIR}/disk.ext4"
fi

if [[ ${BUILD_ROOTFS} -eq 1 && ( ${FORCE} -eq 1 || ! -f "${OUT_DIR}/rootfs.ext4" ) ]]; then
  RELEASES_URL="${ALPINE_MIRROR%/}/${ALPINE_BRANCH}/releases/riscv64"
  echo "==> Resolving official Alpine ${ALPINE_BRANCH} (riscv64) minirootfs from ${RELEASES_URL}"
  LATEST_YAML="${WORK_DIR}/latest-releases.yaml"
  curl -fSL --retry 3 -o "${LATEST_YAML}" "${RELEASES_URL}/latest-releases.yaml"

  MINIROOTFS_FILE="$(python3 - "${LATEST_YAML}" <<'PY'
import sys

with open(sys.argv[1], "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        s = line.strip()
        if s.startswith("file:") and "alpine-minirootfs-" in s and s.endswith(".tar.gz"):
            print(s.split(":", 1)[1].strip())
            sys.exit(0)
sys.exit("error: alpine-minirootfs tarball not found in latest-releases.yaml")
PY
)"
  MINIROOTFS_TAR="${APKS_DIR}/${MINIROOTFS_FILE}"
  if [[ ${FORCE} -eq 1 || ! -f "${MINIROOTFS_TAR}" ]]; then
    echo "  -> Downloading ${MINIROOTFS_FILE}"
    curl -fSL --retry 3 -o "${MINIROOTFS_TAR}.part" "${RELEASES_URL}/${MINIROOTFS_FILE}"
    mv "${MINIROOTFS_TAR}.part" "${MINIROOTFS_TAR}"
  else
    echo "  -> Using cached ${MINIROOTFS_FILE}"
  fi

  echo "==> Staging persistent Alpine rootfs (${ROOTFS_MB} MiB -> ${OUT_DIR}/rootfs.ext4)"
  ROOTFS_STAGE="${WORK_DIR}/rootfs_stage"
  mkdir -p "${ROOTFS_STAGE}"
  tar -xzf "${MINIROOTFS_TAR}" -C "${ROOTFS_STAGE}"
  mkdir -p "${ROOTFS_STAGE}/lib/modules" "${ROOTFS_STAGE}/etc/init.d" \
    "${ROOTFS_STAGE}/mnt/host" "${ROOTFS_STAGE}/run" "${ROOTFS_STAGE}/dev/pts"
  chmod 1777 "${ROOTFS_STAGE}/tmp"

  cp "${INITRAMFS_ROOT}"/lib/modules/*.ko "${ROOTFS_STAGE}/lib/modules/"
  cp "${INITRAMFS_ROOT}/etc/udhcpc.script" "${ROOTFS_STAGE}/etc/udhcpc.script"
  chmod 0755 "${ROOTFS_STAGE}/etc/udhcpc.script"

  cat > "${ROOTFS_STAGE}/etc/hostname" <<'EOF'
prism-rv
EOF

  cat > "${ROOTFS_STAGE}/etc/hosts" <<'EOF'
127.0.0.1 localhost prism-rv
EOF

  cat > "${ROOTFS_STAGE}/etc/fstab" <<'EOF'
/dev/vda / ext4 rw,relatime 0 1
proc /proc proc defaults 0 0
sysfs /sys sysfs defaults 0 0
EOF

  cat > "${ROOTFS_STAGE}/etc/init.d/rcS" <<'EOF'
#!/bin/sh
mount -t proc none /proc 2>/dev/null || true
mount -t sysfs none /sys 2>/dev/null || true
mount -t devtmpfs none /dev 2>/dev/null || true
mkdir -p /dev/pts /run /tmp /mnt/host
mount -t devpts devpts /dev/pts 2>/dev/null || true
chmod 1777 /tmp 2>/dev/null || true

hostname -F /etc/hostname 2>/dev/null || true

ip link set lo up 2>/dev/null || true
ip addr add 127.0.0.1/8 dev lo 2>/dev/null || true
if [ -d /sys/class/net/eth0 ]; then
  ip link set eth0 up
  udhcpc -i eth0 -n -q -t 3 -T 1 -s /etc/udhcpc.script >/dev/null 2>&1 || true
fi
EOF
  chmod 0755 "${ROOTFS_STAGE}/etc/init.d/rcS"

  cat > "${ROOTFS_STAGE}/etc/inittab" <<'EOF'
::sysinit:/etc/init.d/rcS
hvc0::respawn:-/bin/sh # prism-rv-console
::ctrlaltdel:/sbin/reboot
::shutdown:/bin/umount -a -r
EOF

  cat > "${ROOTFS_STAGE}/etc/profile" <<'EOF'
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PS1='prism-rv:\w# '
export TERM=xterm-256color
EOF

  ROOTFS_TMP="${WORK_DIR}/rootfs.ext4"
  dd if=/dev/zero of="${ROOTFS_TMP}" bs=1048576 count="${ROOTFS_MB}" 2>/dev/null

  if [[ -n "${HOST_MKE2FS}" ]]; then
    "${HOST_MKE2FS}" -q -t ext4 -d "${ROOTFS_STAGE}" -F "${ROOTFS_TMP}"
  else
    resolve_bios
    if [[ -z "${BIOS_PATH}" || ! -f "${BIOS_PATH}" || ! -x "${PRISM_BIN}" ]]; then
      echo "error: host mke2fs not found, and prism-rv/OpenSBI unavailable for VirtIO-fs rootfs bootstrap." >&2
      echo "Install e2fsprogs (brew install e2fsprogs) or build prism-rv first." >&2
      exit 1
    fi

    echo "  -> Formatting and populating rootfs.ext4 via prism-rv + VirtIO-fs"
    python3 - "${PRISM_BIN}" "${BIOS_PATH}" "${OUT_DIR}/Image" "${OUT_DIR}/initramfs.cpio.gz" \
      "${ROOTFS_TMP}" "${ROOTFS_STAGE}" <<'PY'
import os
import pty
import select
import subprocess
import sys
import time

prism_bin, bios, kernel, initrd, rootfs_img, stage_dir = sys.argv[1:7]
cmd = [
    prism_bin,
    "--bios", bios,
    "--kernel", kernel,
    "--initrd", initrd,
    "--cmdline", "console=ttyS0 earlycon=sbi",
    "--drive", rootfs_img,
    "--share", f"{stage_dir}:stage:ro",
    "--ram-mb", "256",
    "--smp", "1",
]
mfd, sfd = pty.openpty()
proc = subprocess.Popen(cmd, stdin=sfd, stdout=sfd, stderr=sfd, close_fds=True)
os.close(sfd)

buf = bytearray()
deadline = time.monotonic() + 90.0

def wait_for(marker: bytes | None) -> bool:
    while time.monotonic() < deadline:
        r, _, _ = select.select([mfd], [], [], 0.05)
        if r:
            try:
                chunk = os.read(mfd, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            if marker is not None and marker in buf:
                return True
        if proc.poll() is not None:
            break
    return marker is None or marker in buf

if not wait_for(b"\n# "):
    proc.kill()
    os.close(mfd)
    sys.stderr.write(buf.decode("utf-8", "replace")[-2000:] + "\n")
    sys.exit("error: guest Linux failed to reach shell prompt while building rootfs.ext4")

populate_cmd = (
    "mke2fs -q -t ext4 -F /dev/vda && "
    "mount -t ext4 /dev/vda /mnt && "
    "mkdir -p /stage && mount -t virtiofs stage /stage && "
    "cp -a /stage/. /mnt/ && "
    "sync && umount /stage && umount /mnt && "
    "echo __ROOTFS''_OK__ || echo __ROOTFS''_FAIL__\n"
)
os.write(mfd, populate_cmd.encode())
if not wait_for(b"\n__ROOTFS_OK__"):
    proc.kill()
    os.close(mfd)
    sys.stderr.write(buf.decode("utf-8", "replace")[-2000:] + "\n")
    sys.exit("error: guest VirtIO-fs rootfs population failed")

os.write(mfd, b"poweroff -f\n")
wait_for(None)
rc = proc.wait(timeout=15)
os.close(mfd)
if rc != 0:
    sys.exit(f"error: guest exited with status {rc}")
PY
  fi

  mv "${ROOTFS_TMP}" "${OUT_DIR}/rootfs.ext4"
fi

echo "==> Ready:"
ls -lh "${OUT_DIR}/Image" "${OUT_DIR}/initramfs.cpio.gz" "${OUT_DIR}/disk.ext4"
if [[ -f "${OUT_DIR}/rootfs.ext4" ]]; then
  ls -lh "${OUT_DIR}/rootfs.ext4"
  echo "==> Launch persistent Alpine rootfs with: ./scripts/run-linux.sh --rootfs"
fi
echo "==> Launch interactive Linux with: ./scripts/run-linux.sh"
