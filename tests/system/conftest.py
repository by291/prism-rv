"""Shared fixtures, PTY console driver, and stats parser for prism-rv system tests."""

from __future__ import annotations

import os
from pathlib import Path
import pty
import re
import selectors
import shutil
import subprocess
import termios
import time
from typing import Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRISM_RV = REPO_ROOT / "build" / "prism-rv"

RISCV_TESTS_SUITES = (
    "rv64ui-p-",
    "rv64ui-v-",
    "rv64um-p-",
    "rv64ua-p-",
    "rv64uc-p-",
    "rv64uf-p-",
    "rv64uf-v-",
    "rv64ud-p-",
    "rv64ud-v-",
    "rv64mi-p-",
    "rv64si-p-",
)

_STATS_INT_FIELDS = {
    "guest_insns",
    "tbs_compiled",
    "tlb_hits",
    "tlb_misses",
    "direct_chain_hits",
    "indirect_cache_hits",
    "code_cache_flushes",
    "page_invalidations",
}
_STATS_FLOAT_FIELDS = {"wall_sec", "mips"}
_STATS_LINE_RE = re.compile(r"^([a-z_]+)=([0-9]+(?:\.[0-9]+)?)$")


def resolve_prism_rv_path() -> Path:
    """Resolve the prism-rv binary path from PRISM_RV_BIN or ./build/prism-rv."""
    override = os.environ.get("PRISM_RV_BIN", "").strip()
    return Path(override).expanduser() if override else DEFAULT_PRISM_RV


def resolve_riscv_tests_dir() -> Optional[Path]:
    """Return configured RISCV_TESTS_DIR path, or None if unset."""
    raw = os.environ.get("RISCV_TESTS_DIR", "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    # Allow pointing at either riscv-tests/ or riscv-tests/isa/.
    if path.is_dir() and (path / "isa").is_dir():
        has_direct = any(
            p.name.startswith(RISCV_TESTS_SUITES) and not p.suffix for p in path.iterdir()
        )
        if not has_direct:
            return path / "isa"
    return path


def resolve_xv6_dir() -> Optional[Path]:
    """Return configured XV6_DIR path, or None if unset."""
    raw = os.environ.get("XV6_DIR", "").strip()
    return Path(raw).expanduser() if raw else None


def resolve_linux_workload_dir() -> Optional[Path]:
    """Return configured LINUX_WORKLOAD_DIR (or tmp/linux, then /tmp/prism-rv-workloads/linux)."""
    raw = os.environ.get("LINUX_WORKLOAD_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    for candidate in (REPO_ROOT / "tmp" / "linux", Path("/tmp/prism-rv-workloads/linux")):
        if (candidate / "Image").is_file():
            return candidate
    return None


def resolve_opensbi_bios(linux_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate an OpenSBI fw_dynamic/fw_jump binary from OPENSBI_BIOS or standard paths."""
    raw = os.environ.get("OPENSBI_BIOS", "").strip()
    if raw:
        return Path(raw).expanduser()

    candidates = []
    if linux_dir is not None:
        candidates.append(linux_dir / "opensbi-riscv64-generic-fw_dynamic.bin")
        candidates.append(linux_dir / "fw_dynamic.bin")
        candidates.append(linux_dir / "fw_jump.bin")
    candidates.extend(
        [
            Path("/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
            Path("/usr/local/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
            Path("/usr/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
            Path("/usr/lib/riscv64-linux-gnu/opensbi/generic/fw_dynamic.bin"),
            Path("/usr/share/opensbi/lp64/generic/firmware/fw_dynamic.bin"),
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def parse_prism_stats(stderr_text: str) -> dict[str, float | int]:
    """Parse `prism-rv --stats` output from stderr into a typed dictionary."""
    stats: dict[str, float | int] = {}
    in_block = False
    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if line == "--- prism-rv stats ---":
            in_block = True
            stats.clear()
            continue
        if not in_block:
            continue
        match = _STATS_LINE_RE.match(line)
        if not match:
            continue
        key, val = match.group(1), match.group(2)
        if key in _STATS_INT_FIELDS:
            stats[key] = int(val)
        elif key in _STATS_FLOAT_FIELDS:
            stats[key] = float(val)

    tlb_hits = int(stats.get("tlb_hits", 0))
    tlb_misses = int(stats.get("tlb_misses", 0))
    total_tlb = tlb_hits + tlb_misses
    stats["tlb_hit_rate"] = (tlb_hits / total_tlb) if total_tlb > 0 else 0.0
    return stats


class PtyConsole:
    """Headless PTY subprocess driver for interactive serial console sessions."""

    def __init__(self, cmd: list[str], cwd: Optional[Path] = None) -> None:
        self.cmd = cmd
        self.cwd = cwd
        self.master_fd: Optional[int] = None
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self._selector: Optional[selectors.BaseSelector] = None
        self._buffer = ""
        self._stderr_bytes = b""

    def __enter__(self) -> "PtyConsole":
        master_fd, slave_fd = pty.openpty()
        try:
            attrs = termios.tcgetattr(slave_fd)
            # Disable host-side echo and canonical buffering before child starts.
            attrs[3] &= ~(termios.ECHO | termios.ICANON)
            attrs[1] &= ~termios.OPOST
            termios.tcsetattr(slave_fd, termios.TCSANOW, attrs)
        except termios.error:
            pass

        try:
            self.proc = subprocess.Popen(
                self.cmd,
                cwd=str(self.cwd) if self.cwd else None,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=subprocess.PIPE,
                close_fds=True,
                start_new_session=True,
            )
        except BaseException:
            os.close(master_fd)
            raise
        finally:
            os.close(slave_fd)

        os.set_blocking(master_fd, False)
        self.master_fd = master_fd
        self._selector = selectors.DefaultSelector()
        self._selector.register(master_fd, selectors.EVENT_READ)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def output(self) -> str:
        return self._buffer

    @property
    def stderr_text(self) -> str:
        return self._stderr_bytes.decode("utf-8", errors="replace")

    def _drain_available(self, wait_timeout: float) -> bool:
        if self._selector is None or self.master_fd is None:
            return False
        events = self._selector.select(timeout=wait_timeout)
        if not events:
            return False
        got_data = False
        for key, _ in events:
            try:
                chunk = os.read(key.fd, 4096)
            except BlockingIOError:
                continue
            except OSError:
                return False
            if not chunk:
                return False
            got_data = True
            text = chunk.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "")
            self._buffer += text
        return got_data

    def wait_for(self, marker: str, timeout: float, start_pos: int = 0) -> int:
        """Read PTY output until `marker` appears at/after `start_pos`. Returns index after marker."""
        deadline = time.monotonic() + timeout
        while True:
            idx = self._buffer.find(marker, start_pos)
            if idx != -1:
                return idx + len(marker)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = self._buffer[-2000:]
                raise TimeoutError(
                    f"Timed out after {timeout:.1f}s waiting for {marker!r}.\n"
                    f"--- Console tail ---\n{tail}"
                )

            if self.proc is not None and self.proc.poll() is not None:
                # Drain any buffered bytes before declaring early exit.
                while self._drain_available(0.01):
                    pass
                idx = self._buffer.find(marker, start_pos)
                if idx != -1:
                    return idx + len(marker)
                self._collect_stderr()
                raise RuntimeError(
                    f"Process exited early with code {self.proc.returncode} while waiting for "
                    f"{marker!r}.\n--- Console tail ---\n{self._buffer[-2000:]}\n"
                    f"--- stderr ---\n{self.stderr_text[-1000:]}"
                )

            self._drain_available(min(0.1, remaining))

    def send_bytes(self, data: bytes) -> None:
        if self.master_fd is None:
            raise RuntimeError("PTY console is not open")
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            try:
                n = os.write(self.master_fd, view[sent:])
                sent += n
            except BlockingIOError:
                time.sleep(0.005)

    def send_line(self, line: str) -> None:
        self.send_bytes((line + "\n").encode("utf-8"))

    def wait_exit(self, timeout: float = 15.0) -> int:
        """Drain PTY output until the guest process exits cleanly on its own (e.g. poweroff)."""
        if self.proc is None:
            return 0
        deadline = time.monotonic() + timeout
        while self.proc.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3.0)
                self._collect_stderr()
                raise TimeoutError(
                    f"Process did not exit within {timeout:.1f}s.\n"
                    f"--- Console tail ---\n{self._buffer[-2000:]}"
                )
            self._drain_available(min(0.05, remaining))
        while self._drain_available(0.01):
            pass
        self._collect_stderr()
        return self.proc.returncode if self.proc.returncode is not None else -1

    def shutdown_ctrl_a_x(self, timeout: float = 10.0) -> int:
        """Send QEMU-compatible Ctrl-A x exit sequence and wait for clean process exit."""
        if self.proc is None:
            return 0
        if self.proc.poll() is None:
            try:
                self.send_bytes(b"\x01x")
            except OSError:
                pass
            deadline = time.monotonic() + timeout
            while self.proc.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3.0)
                    break
                # Drain master_fd so process does not block writing to PTY.
                self._drain_available(min(0.05, remaining))
        self._collect_stderr()
        return self.proc.returncode if self.proc.returncode is not None else -1

    def _collect_stderr(self) -> None:
        if self.proc is not None and self.proc.stderr is not None:
            try:
                self._stderr_bytes += self.proc.stderr.read()
            except ValueError:
                pass

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
        self._collect_stderr()
        if self._selector is not None:
            self._selector.close()
            self._selector = None
        if self.master_fd is not None:
            try:
                os.close(self.master_fd)
            except OSError:
                pass
            self.master_fd = None
        if self.proc is not None and self.proc.stderr is not None:
            try:
                self.proc.stderr.close()
            except OSError:
                pass


@pytest.fixture(scope="session")
def prism_rv_bin() -> Path:
    path = resolve_prism_rv_path()
    if not path.is_file() or not os.access(path, os.X_OK):
        pytest.fail(
            f"prism-rv binary not found or not executable at {path}. "
            "Build it first with: cmake --build build"
        )
    return path


@pytest.fixture(scope="session")
def riscv_tests_dir() -> Path:
    path = resolve_riscv_tests_dir()
    if path is None:
        pytest.skip(
            "RISCV_TESTS_DIR is not set. See tests/system/README.md for build instructions."
        )
    if not path.is_dir():
        pytest.fail(f"RISCV_TESTS_DIR points to a non-existent directory: {path}")
    return path


@pytest.fixture(scope="session")
def xv6_dir() -> Path:
    path = resolve_xv6_dir()
    if path is None:
        pytest.skip("XV6_DIR is not set. See tests/system/README.md for build instructions.")
    if not path.is_dir():
        pytest.fail(f"XV6_DIR points to a non-existent directory: {path}")
    kernel = path / "kernel" / "kernel"
    fs_img = path / "fs.img"
    if not kernel.is_file():
        pytest.fail(f"xv6 kernel ELF missing at {kernel} (build with: make TOOLPREFIX=riscv64-elf- CPUS=1)")
    if not fs_img.is_file():
        pytest.fail(f"xv6 filesystem image missing at {fs_img} (build with: make fs.img TOOLPREFIX=riscv64-elf- CPUS=1)")
    return path


@pytest.fixture()
def xv6_disk_copy(xv6_dir: Path, tmp_path: Path) -> Path:
    """Copy fs.img to an isolated temporary file so each test starts from a clean disk."""
    dst = tmp_path / "fs.img"
    shutil.copyfile(xv6_dir / "fs.img", dst)
    return dst


@pytest.fixture(scope="session")
def linux_artifacts() -> dict[str, Path]:
    """Resolve OpenSBI, Linux Image, BusyBox initramfs, and ext4 disk image, or skip cleanly."""
    linux_dir = resolve_linux_workload_dir()
    if linux_dir is None:
        pytest.skip(
            "LINUX_WORKLOAD_DIR is not set and /tmp/prism-rv-workloads/linux does not exist."
        )
    if not linux_dir.is_dir():
        pytest.fail(f"LINUX_WORKLOAD_DIR points to a non-existent directory: {linux_dir}")

    bios = resolve_opensbi_bios(linux_dir)
    if bios is None or not bios.is_file():
        pytest.skip(
            "OpenSBI firmware binary not found (set OPENSBI_BIOS or install QEMU OpenSBI)."
        )

    kernel = linux_dir / "Image"
    initrd = linux_dir / "initramfs.cpio.gz"
    disk = linux_dir / "disk.ext4"
    for label, path in (("Linux Image", kernel), ("initramfs", initrd), ("ext4 disk", disk)):
        if not path.is_file():
            pytest.skip(f"Missing {label} artifact at {path}")

    return {
        "bios": bios,
        "kernel": kernel,
        "initrd": initrd,
        "disk": disk,
    }
