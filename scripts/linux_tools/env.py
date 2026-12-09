"""Shared path resolution, emulator command builders, and PTY automation."""

from __future__ import annotations

import os
import pty
import select
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Self

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ASSETS_DIR = Path(__file__).resolve().parent.parent / "linux_assets"
DEFAULT_CMDLINE = "console=ttyS0 earlycon=sbi"

_SYSTEM_BIOS_CANDIDATES = (
    Path("/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
    Path("/usr/local/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
    Path("/usr/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
)


def default_prism_bin() -> Path:
    """Resolve `prism-rv` executable path (honoring `PRISM_RV_BIN`)."""
    env_bin = os.environ.get("PRISM_RV_BIN")
    return Path(env_bin) if env_bin else REPO_ROOT / "build" / "prism-rv"


def default_linux_dir(prefer_existing: bool = True) -> Path:
    """Resolve Linux workload directory (`tmp/linux`, with legacy `/tmp` fallback)."""
    env_dir = os.environ.get("LINUX_WORKLOAD_DIR")
    if env_dir:
        return Path(env_dir)

    primary = REPO_ROOT / "tmp" / "linux"
    if not prefer_existing or (primary / "Image").is_file():
        return primary

    legacy = Path("/tmp/prism-rv-workloads/linux")
    return legacy if (legacy / "Image").is_file() else primary


def resolve_bios(explicit: Path | None, linux_dir: Path) -> Path | None:
    """Find an OpenSBI firmware binary from explicit flag, env, workload dir, or QEMU."""
    if explicit is not None:
        return explicit

    env_bios = os.environ.get("OPENSBI_BIOS")
    if env_bios:
        return Path(env_bios)

    candidates = (
        linux_dir / "opensbi-riscv64-generic-fw_dynamic.bin",
        linux_dir / "fw_dynamic.bin",
        linux_dir / "fw_jump.bin",
        *_SYSTEM_BIOS_CANDIDATES,
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def build_prism_cmd(
    *,
    prism_bin: Path,
    bios: Path,
    kernel: Path,
    initrd: Path,
    cmdline: str = DEFAULT_CMDLINE,
    ram_mb: int = 256,
    smp: int = 1,
    disk: Path | None = None,
    net_mode: str | None = "user",
    hostfwd: list[str] | None = None,
    shares: list[str] | None = None,
    console: str | None = None,
    stats: bool = False,
    no_reboot: bool = False,
    gdb: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Assemble a `prism-rv` CLI invocation from structured launch options."""
    cmd = [
        str(prism_bin),
        "--bios",
        str(bios),
        "--kernel",
        str(kernel),
        "--initrd",
        str(initrd),
        "--cmdline",
        cmdline,
        "--ram-mb",
        str(ram_mb),
        "--smp",
        str(smp),
    ]

    if disk is not None:
        cmd.extend(["--drive", str(disk)])
    if net_mode is not None:
        cmd.extend(["--net", net_mode])
        if net_mode == "user" and hostfwd:
            for rule in hostfwd:
                cmd.extend(["--hostfwd", rule])
    if shares:
        for spec in shares:
            cmd.extend(["--share", spec])
    if stats:
        cmd.append("--stats")
    if console:
        cmd.extend(["--console", console])
    if no_reboot:
        cmd.append("--no-reboot")
    if gdb:
        cmd.extend(["--gdb", gdb])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_qemu_cmd(
    *,
    bios: Path,
    kernel: Path,
    initrd: Path,
    cmdline: str = DEFAULT_CMDLINE,
    ram_mb: int = 256,
    smp: int = 1,
    disk: Path | None = None,
    enable_net: bool = True,
    hostfwd: list[str] | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Assemble an equivalent `qemu-system-riscv64` virt-machine invocation."""
    cmd = [
        "qemu-system-riscv64",
        "-machine",
        "virt",
        "-cpu",
        "rv64",
        "-m",
        f"{ram_mb}M",
        "-smp",
        str(smp),
        "-bios",
        str(bios),
        "-kernel",
        str(kernel),
        "-initrd",
        str(initrd),
        "-append",
        cmdline,
        "-nographic",
        "-no-reboot",
    ]

    if disk is not None:
        cmd.extend(
            [
                "-drive",
                f"file={disk},format=raw,id=hd0,if=none",
                "-device",
                "virtio-blk-device,drive=hd0",
            ]
        )
    if enable_net:
        netdev = "user,id=net0"
        if hostfwd:
            netdev += "".join(f",hostfwd={rule}" for rule in hostfwd)
        cmd.extend(["-netdev", netdev, "-device", "virtio-net-device,netdev=net0"])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


class PtyRunner:
    """Drive an interactive Linux guest over a pseudo-terminal.

    Normalizes `\\r\\n` -> `\\n` in the read buffer so shell prompt and sentinel
    markers match consistently across UART and VirtIO console drivers.
    """

    def __init__(self, cmd: list[str], *, capture_stderr: bool = False) -> None:
        self.cmd = cmd
        self.capture_stderr = capture_stderr
        self.buf = bytearray()
        self.stderr_text = ""
        self._mfd: int = -1
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        self._mfd, sfd = pty.openpty()
        stderr_target = subprocess.PIPE if self.capture_stderr else sfd
        self._proc = subprocess.Popen(
            self.cmd, stdin=sfd, stdout=sfd, stderr=stderr_target, close_fds=True
        )
        os.close(sfd)
        return self

    def _drain_nonblocking(self) -> None:
        try:
            while True:
                ready, _, _ = select.select([self._mfd], [], [], 0.0)
                if not ready:
                    break
                chunk = os.read(self._mfd, 65536)
                if not chunk:
                    break
                self.buf.extend(chunk.replace(b"\r", b""))
        except OSError:
            pass

    def wait_for(
        self, marker: bytes, *, timeout: float = 45.0, start_pos: int = 0
    ) -> int:
        """Block until `marker` appears at or after `start_pos`; return end offset."""
        assert self._proc is not None
        deadline = time.monotonic() + timeout

        while True:
            idx = self.buf.find(marker, start_pos)
            if idx != -1:
                return idx + len(marker)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = self.buf[-1500:].decode("utf-8", "replace")
                raise TimeoutError(
                    f"Timed out waiting for {marker!r}\n--- tail ---\n{tail}"
                )

            ready, _, _ = select.select([self._mfd], [], [], min(0.02, remaining))
            if ready:
                try:
                    chunk = os.read(self._mfd, 65536)
                except OSError:
                    chunk = b""
                if chunk:
                    self.buf.extend(chunk.replace(b"\r", b""))
                    continue

            if self._proc.poll() is not None:
                self._drain_nonblocking()
                idx = self.buf.find(marker, start_pos)
                if idx != -1:
                    return idx + len(marker)
                tail = self.buf[-1500:].decode("utf-8", "replace")
                raise RuntimeError(
                    f"Process exited ({self._proc.returncode}) before {marker!r}\n{tail}"
                )

    def send(self, line: str) -> None:
        os.write(self._mfd, (line + "\n").encode("utf-8"))

    def shutdown(self, *, timeout: float = 10.0) -> int:
        """Issue `poweroff -f`, drain output until exit, and return exit code."""
        assert self._proc is not None
        try:
            self.send("poweroff -f")
        except OSError:
            pass

        deadline = time.monotonic() + timeout
        while self._proc.poll() is None and time.monotonic() < deadline:
            ready, _, _ = select.select([self._mfd], [], [], 0.05)
            if ready:
                try:
                    if not os.read(self._mfd, 65536):
                        break
                except OSError:
                    break

        if self._proc.poll() is None:
            self._proc.kill()
        if self.capture_stderr and self._proc.stderr is not None:
            self.stderr_text = self._proc.stderr.read().decode("utf-8", "replace")
        rc = self._proc.wait(timeout=5)
        self._close_mfd()
        return rc

    def _close_mfd(self) -> None:
        if self._mfd >= 0:
            try:
                os.close(self._mfd)
            except OSError:
                pass
            self._mfd = -1

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=5)
        self._close_mfd()
