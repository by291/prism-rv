#!/usr/bin/env bash
# =============================================================================
# scripts/bench-qemu.sh — Head-to-Head Linux Benchmark: prism-rv vs. QEMU
# =============================================================================
#
# Runs reproducible wall-clock benchmarks comparing `prism-rv` against
# `qemu-system-riscv64` on identical OpenSBI + Linux 6.12 LTS + BusyBox + ext4
# artifacts (`--console uart --net none` so both engines drive the exact same
# UART + VirtIO-blk hardware set):
#   - `boot1`    : Linux cold boot to `# ` (`--smp 1`)
#   - `boot3`    : Linux cold boot to `# ` (`--smp 3`)
#   - `e2fsck`   : `10x (e2fsck -fp /dev/vda && mount && umount)` (`--smp 1`)
#   - `sha256`   : `sha256sum` over a 64 MiB RAM file (`--smp 1`)
#   - `forkexec` : `200x /bin/true` loop (`--smp 1`)
#
# Usage:
#   ./scripts/bench-qemu.sh                         # 3-run median, all cases
#   ./scripts/bench-qemu.sh --runs 5 --only sha256  # 5 runs of sha256 only
#   ./scripts/bench-qemu.sh --prism-only            # Skip QEMU baseline
#   ./scripts/bench-qemu.sh --stats sha256          # Run one case with --stats
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

PRISM_BIN="${PRISM_RV_BIN:-${REPO_ROOT}/build/prism-rv}"
LINUX_DIR="${LINUX_WORKLOAD_DIR:-${REPO_ROOT}/tmp/linux}"
BIOS_PATH="${OPENSBI_BIOS:-}"
RUNS=3
ONLY_CASES=""
PRISM_ONLY=0
STATS_CASE=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --runs <N>         Number of timed runs per case (default: ${RUNS})
  --only <LIST>      Comma-separated subset: boot1,boot3,e2fsck,sha256,forkexec
  --prism-only       Measure prism-rv only (skip qemu-system-riscv64)
  --stats <CASE>     Run one prism-rv case with --stats and print JIT counters
  --prism-bin <BIN>  Override prism-rv binary (default: ${PRISM_BIN})
  --linux-dir <DIR>  Override Linux artifact dir (default: ${LINUX_DIR})
  --bios <FILE>      Override OpenSBI fw_dynamic binary
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runs)
      RUNS="$2"
      shift 2
      ;;
    --only)
      ONLY_CASES="$2"
      shift 2
      ;;
    --prism-only)
      PRISM_ONLY=1
      shift
      ;;
    --stats)
      STATS_CASE="$2"
      shift 2
      ;;
    --prism-bin)
      PRISM_BIN="$2"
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

if [[ -z "${BIOS_PATH}" ]]; then
  for candidate in \
    "${LINUX_DIR}/opensbi-riscv64-generic-fw_dynamic.bin" \
    "/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin" \
    "/usr/local/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin" \
    "/usr/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"; do
    if [[ -f "${candidate}" ]]; then
      BIOS_PATH="${candidate}"
      break
    fi
  done
fi

if [[ ! -x "${PRISM_BIN}" ]]; then
  echo "error: prism-rv binary not found at '${PRISM_BIN}'" >&2
  exit 1
fi
if [[ -z "${BIOS_PATH}" || ! -f "${BIOS_PATH}" ]]; then
  echo "error: OpenSBI BIOS not found (pass --bios)" >&2
  exit 1
fi
for f in Image initramfs.cpio.gz disk.ext4; do
  if [[ ! -f "${LINUX_DIR}/${f}" ]]; then
    echo "error: missing '${LINUX_DIR}/${f}' (run ./scripts/fetch-linux.sh first)" >&2
    exit 1
  fi
done
if [[ ${PRISM_ONLY} -eq 0 && -z "${STATS_CASE}" ]] && ! command -v qemu-system-riscv64 >/dev/null 2>&1; then
  echo "error: qemu-system-riscv64 not found in PATH (or pass --prism-only)" >&2
  exit 1
fi

python3 - "${PRISM_BIN}" "${BIOS_PATH}" "${LINUX_DIR}" "${RUNS}" "${ONLY_CASES}" "${PRISM_ONLY}" "${STATS_CASE}" <<'PY'
import os
import pty
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

prism_bin, bios, linux_dir, runs_str, only_str, prism_only_str, stats_case = sys.argv[1:8]
runs = int(runs_str)
prism_only = (prism_only_str == "1")

kernel = os.path.join(linux_dir, "Image")
initrd = os.path.join(linux_dir, "initramfs.cpio.gz")
disk_template = os.path.join(linux_dir, "disk.ext4")

ALL_CASES = ["boot1", "boot3", "e2fsck", "sha256", "forkexec"]
if only_str:
    cases = [c.strip() for c in only_str.split(",") if c.strip()]
    unknown = [c for c in cases if c not in ALL_CASES]
    if unknown:
        sys.exit(f"error: unknown benchmark case(s): {unknown}")
else:
    cases = ALL_CASES


def build_cmd(engine: str, smp: int, disk_path: str, extra_prism_args: list[str] | None = None) -> list[str]:
    if engine == "prism":
        cmd = [
            prism_bin,
            "--bios", bios,
            "--kernel", kernel,
            "--initrd", initrd,
            "--cmdline", "console=ttyS0 earlycon=sbi",
            "--drive", disk_path,
            "--ram-mb", "256",
            "--smp", str(smp),
            "--console", "uart",
            "--net", "none",
            "--no-reboot",
        ]
        if extra_prism_args:
            cmd.extend(extra_prism_args)
        return cmd

    return [
        "qemu-system-riscv64",
        "-machine", "virt",
        "-cpu", "rv64",
        "-m", "256M",
        "-smp", str(smp),
        "-bios", bios,
        "-kernel", kernel,
        "-initrd", initrd,
        "-append", "console=ttyS0 earlycon=sbi",
        "-drive", f"file={disk_path},format=raw,id=hd0,if=none",
        "-device", "virtio-blk-device,drive=hd0",
        "-nographic",
        "-no-reboot",
    ]


class PtyRunner:
    def __init__(self, cmd: list[str], capture_stderr: bool = False):
        self.cmd = cmd
        self.capture_stderr = capture_stderr
        self.buf = bytearray()
        self.stderr_text = ""

    def __enter__(self):
        self.mfd, sfd = pty.openpty()
        stderr_target = subprocess.PIPE if self.capture_stderr else sfd
        self.proc = subprocess.Popen(
            self.cmd, stdin=sfd, stdout=sfd, stderr=stderr_target, close_fds=True
        )
        os.close(sfd)
        return self

    def wait_for(self, marker: bytes, timeout: float = 45.0, start_pos: int = 0) -> int:
        deadline = time.monotonic() + timeout
        while True:
            idx = self.buf.find(marker, start_pos)
            if idx != -1:
                return idx + len(marker)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = self.buf[-1500:].decode("utf-8", "replace")
                raise TimeoutError(f"Timed out waiting for {marker!r}\n--- tail ---\n{tail}")
            r, _, _ = select.select([self.mfd], [], [], min(0.02, remaining))
            if r:
                try:
                    chunk = os.read(self.mfd, 65536)
                except OSError:
                    chunk = b""
                if chunk:
                    self.buf.extend(chunk.replace(b"\r", b""))
                    continue
            if self.proc.poll() is not None:
                # Drain any remaining bytes.
                try:
                    while True:
                        r2, _, _ = select.select([self.mfd], [], [], 0.0)
                        if not r2:
                            break
                        chunk = os.read(self.mfd, 65536)
                        if not chunk:
                            break
                        self.buf.extend(chunk.replace(b"\r", b""))
                except OSError:
                    pass
                idx = self.buf.find(marker, start_pos)
                if idx != -1:
                    return idx + len(marker)
                tail = self.buf[-1500:].decode("utf-8", "replace")
                raise RuntimeError(f"Process exited ({self.proc.returncode}) before {marker!r}\n{tail}")

    def send(self, line: str) -> None:
        os.write(self.mfd, (line + "\n").encode("utf-8"))

    def shutdown(self) -> None:
        try:
            self.send("poweroff -f")
        except OSError:
            pass
        deadline = time.monotonic() + 10.0
        while self.proc.poll() is None and time.monotonic() < deadline:
            r, _, _ = select.select([self.mfd], [], [], 0.05)
            if r:
                try:
                    if not os.read(self.mfd, 65536):
                        break
                except OSError:
                    break
        if self.proc.poll() is None:
            self.proc.kill()
        if self.capture_stderr and self.proc.stderr is not None:
            self.stderr_text = self.proc.stderr.read().decode("utf-8", "replace")
        self.proc.wait(timeout=5)
        os.close(self.mfd)

    def __exit__(self, exc_type, exc, tb):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        try:
            os.close(self.mfd)
        except OSError:
            pass


def run_once(engine: str, case: str, extra_prism_args: list[str] | None = None,
             capture_stderr: bool = False) -> tuple[float, str]:
    with tempfile.TemporaryDirectory(prefix="prism_bench_") as td:
        disk_copy = os.path.join(td, "disk.ext4")
        shutil.copyfile(disk_template, disk_copy)
        smp = 3 if case == "boot3" else 1
        cmd = build_cmd(engine, smp, disk_copy, extra_prism_args)

        t_boot0 = time.monotonic()
        with PtyRunner(cmd, capture_stderr=capture_stderr) as r:
            pos = r.wait_for(b"\n# ")
            t_boot1 = time.monotonic()

            if case in ("boot1", "boot3"):
                elapsed = t_boot1 - t_boot0
                r.shutdown()
                return elapsed, r.stderr_text

            if case == "e2fsck":
                t0 = time.monotonic()
                r.send(
                    "i=0; while [ $i -lt 10 ]; do "
                    "e2fsck -fp /dev/vda >/dev/null && mount -t ext4 /dev/vda /mnt && umount /mnt; "
                    "i=$((i+1)); done; echo __BENCH''_DONE__"
                )
                r.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
                elapsed = time.monotonic() - t0
                r.shutdown()
                return elapsed, r.stderr_text

            if case == "sha256":
                r.send("dd if=/dev/zero of=/tmp/bench64.bin bs=1048576 count=64 2>/dev/null && echo __PREP''_OK__")
                pos = r.wait_for(b"\n__PREP_OK__\n", start_pos=pos)
                pos = r.wait_for(b"# ", start_pos=pos)
                t0 = time.monotonic()
                r.send("sha256sum /tmp/bench64.bin && echo __BENCH''_DONE__")
                r.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
                elapsed = time.monotonic() - t0
                r.shutdown()
                return elapsed, r.stderr_text

            if case == "forkexec":
                t0 = time.monotonic()
                r.send("i=0; while [ $i -lt 200 ]; do /bin/true; i=$((i+1)); done; echo __BENCH''_DONE__")
                r.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
                elapsed = time.monotonic() - t0
                r.shutdown()
                return elapsed, r.stderr_text

            raise ValueError(f"Unknown case: {case}")


if stats_case:
    elapsed, stats_out = run_once("prism", stats_case, extra_prism_args=["--stats"], capture_stderr=True)
    print(f"=== prism-rv --stats ({stats_case}): {elapsed:.3f} s ===")
    print(stats_out.strip())
    sys.exit(0)

CASE_LABELS = {
    "boot1": "Linux cold boot (--smp 1)",
    "boot3": "Linux cold boot (--smp 3)",
    "e2fsck": "10x e2fsck + mount + umount",
    "sha256": "sha256sum 64 MiB",
    "forkexec": "200x /bin/true",
}

print(f"Benchmarking ({runs}-run median): prism-rv vs. {'(skipped)' if prism_only else 'qemu-system-riscv64'}")
print("-" * 86)
print(f"{'Workload':<30} | {'prism-rv':>18} | {'QEMU':>18} | {'Ratio':>8}")
print("-" * 86)

for case in cases:
    p_times = [run_once("prism", case)[0] for _ in range(runs)]
    p_med = statistics.median(p_times)
    p_str = f"{p_med:.3f}s ({min(p_times):.3f}-{max(p_times):.3f})"

    if prism_only:
        print(f"{CASE_LABELS[case]:<30} | {p_str:>18} | {'-':>18} | {'-':>8}", flush=True)
        continue

    q_times = [run_once("qemu", case)[0] for _ in range(runs)]
    q_med = statistics.median(q_times)
    q_str = f"{q_med:.3f}s ({min(q_times):.3f}-{max(q_times):.3f})"
    ratio = p_med / q_med if q_med > 0 else 0.0
    print(f"{CASE_LABELS[case]:<30} | {p_str:>18} | {q_str:>18} | {ratio:>7.2f}x", flush=True)

print("-" * 86)
PY
