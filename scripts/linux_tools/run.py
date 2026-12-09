"""Interactive Linux + BusyBox / Alpine rootfs launcher for prism-rv and QEMU."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .env import (
    DEFAULT_CMDLINE,
    build_prism_cmd,
    build_qemu_cmd,
    default_linux_dir,
    default_prism_bin,
    resolve_bios,
)
from .fetch import run_fetch


def add_run_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "run",
        help="Boot interactive Linux in prism-rv (or QEMU with --qemu).",
        description=(
            "Boot OpenSBI + Linux + BusyBox + ext4 directly in the current terminal. "
            "Pass extra emulator flags after `--`."
        ),
    )
    p.add_argument(
        "--smp", type=int, default=1, help="Number of RISC-V harts (1..8, default: 1)."
    )
    p.add_argument(
        "--ram-mb", type=int, default=256, help="Guest RAM in MiB (default: 256)."
    )
    p.add_argument(
        "--stats", action="store_true", help="Print JIT stats on exit (prism-rv only)."
    )
    p.add_argument(
        "--qemu", action="store_true", help="Launch in qemu-system-riscv64 instead."
    )
    p.add_argument(
        "--gdb",
        nargs="?",
        const="1234",
        default=None,
        metavar="ADDR",
        help="Start GDB stub on ADDR (default: 1234; prism-rv only).",
    )
    p.add_argument(
        "--console",
        choices=("auto", "uart", "virtio"),
        default=None,
        help="Console routing (prism-rv only).",
    )
    p.add_argument(
        "--hostfwd",
        action="append",
        default=[],
        metavar="SPEC",
        help="Host-to-guest TCP forward (repeatable): tcp:[bind]:hport-[gip]:gport.",
    )
    p.add_argument(
        "--share",
        action="append",
        default=[],
        metavar="SPEC",
        help="Share host dir via VirtIO-fs (repeatable, max 4): <dir>[:<tag>][:ro|:rw].",
    )
    p.add_argument(
        "--rootfs",
        nargs="?",
        const="",
        default=None,
        metavar="FILE",
        help="Boot persistent Alpine ext4 rootfs (default: <linux-dir>/rootfs.ext4).",
    )
    p.add_argument(
        "--no-net", action="store_true", help="Disable user-mode VirtIO-net networking."
    )
    p.add_argument(
        "--no-reboot", action="store_true", help="Exit cleanly on guest reboot."
    )
    p.add_argument(
        "--fetch", action="store_true", help="Auto-fetch missing Linux artifacts first."
    )
    p.add_argument(
        "--persist",
        action="store_true",
        help="Attach disk directly instead of ephemeral copy.",
    )
    p.add_argument(
        "--no-disk",
        action="store_true",
        help="Boot without attaching a VirtIO-blk disk.",
    )
    p.add_argument(
        "--linux-dir",
        type=Path,
        default=None,
        help="Directory with Image, initramfs.cpio.gz, disk.ext4.",
    )
    p.add_argument(
        "--bios", type=Path, default=None, help="Override OpenSBI firmware path."
    )
    p.add_argument(
        "--kernel", type=Path, default=None, help="Override Linux Image path."
    )
    p.add_argument(
        "--initrd", type=Path, default=None, help="Override initramfs.cpio.gz path."
    )
    p.add_argument(
        "--disk", type=Path, default=None, help="Override ext4 disk image path."
    )
    p.add_argument(
        "--cmdline",
        default=DEFAULT_CMDLINE,
        help=f'Kernel command line (default: "{DEFAULT_CMDLINE}").',
    )
    p.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed through after `--`.",
    )
    p.set_defaults(handler=cmd_run)


def cmd_run(args: argparse.Namespace) -> int:
    linux_dir = (
        args.linux_dir
        if args.linux_dir is not None
        else default_linux_dir(prefer_existing=True)
    )
    use_rootfs = args.rootfs is not None
    kernel = args.kernel or (linux_dir / "Image")
    initrd = args.initrd or (linux_dir / "initramfs.cpio.gz")
    rootfs_path = Path(args.rootfs) if args.rootfs else (linux_dir / "rootfs.ext4")

    if args.fetch:
        need_rootfs = use_rootfs and not rootfs_path.is_file()
        need_base = not kernel.is_file() or not initrd.is_file()
        if need_rootfs or need_base:
            rc = run_fetch(out_dir=linux_dir, rootfs=need_rootfs)
            if rc != 0:
                return rc

    bios = resolve_bios(args.bios, linux_dir)
    cmdline = args.cmdline
    persist = args.persist

    if use_rootfs:
        disk_path = rootfs_path
        persist = True
        if "root=" not in cmdline:
            cmdline = f"{cmdline} root=/dev/vda"
        if not disk_path.is_file():
            print(
                f"error: persistent rootfs image not found at '{disk_path}'.",
                file=sys.stderr,
            )
            print(
                "Run './scripts/linux.py fetch --rootfs' first (or pass --rootfs --fetch).",
                file=sys.stderr,
            )
            return 1
    else:
        disk_path = args.disk or (linux_dir / "disk.ext4")

    prism_bin = default_prism_bin()
    if not args.qemu and not (prism_bin.is_file() and os.access(prism_bin, os.X_OK)):
        print(f"error: prism-rv binary not found at '{prism_bin}'.", file=sys.stderr)
        print("Build it first with: cmake --build --preset default", file=sys.stderr)
        return 1
    if args.qemu and not shutil.which("qemu-system-riscv64"):
        print("error: qemu-system-riscv64 not found in PATH.", file=sys.stderr)
        return 1
    if bios is None or not bios.is_file():
        print(
            "error: OpenSBI firmware not found (set OPENSBI_BIOS or pass --bios).",
            file=sys.stderr,
        )
        return 1
    for label, path in (("Linux kernel Image", kernel), ("initramfs", initrd)):
        if not path.is_file():
            print(f"error: {label} not found at '{path}'.", file=sys.stderr)
            print(
                "Run './scripts/linux.py fetch' first (or pass --fetch / --linux-dir <dir>).",
                file=sys.stderr,
            )
            return 1

    extra = list(args.extra_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    tmp_disk: Path | None = None
    try:
        active_disk: Path | None = None
        disk_mode = "none"
        if not args.no_disk and disk_path.is_file():
            if persist:
                active_disk = disk_path
                disk_mode = f"persistent ({active_disk})"
            else:
                fd, tmp_name = tempfile.mkstemp(prefix="prism-rv-disk.ext4.")
                os.close(fd)
                tmp_disk = Path(tmp_name)
                shutil.copyfile(disk_path, tmp_disk)
                active_disk = tmp_disk
                disk_mode = f"ephemeral copy of {disk_path}"

        if args.qemu:
            if args.share:
                print(
                    "warning: --share requires an external virtiofsd daemon under --qemu and is ignored here.",
                    file=sys.stderr,
                )
            cmd = build_qemu_cmd(
                bios=bios,
                kernel=kernel,
                initrd=initrd,
                cmdline=cmdline,
                ram_mb=args.ram_mb,
                smp=args.smp,
                disk=active_disk,
                enable_net=not args.no_net,
                hostfwd=args.hostfwd,
                extra_args=extra,
            )
            engine = "qemu-system-riscv64"
        else:
            cmd = build_prism_cmd(
                prism_bin=prism_bin,
                bios=bios,
                kernel=kernel,
                initrd=initrd,
                cmdline=cmdline,
                ram_mb=args.ram_mb,
                smp=args.smp,
                disk=active_disk,
                net_mode=None if args.no_net else "user",
                hostfwd=args.hostfwd,
                shares=args.share,
                console=args.console,
                stats=args.stats,
                no_reboot=args.no_reboot,
                gdb=args.gdb,
                extra_args=extra,
            )
            engine = "prism-rv"

        print(
            f"==> Booting Linux with {engine} (smp={args.smp}, ram={args.ram_mb} MiB, disk={disk_mode})",
            file=sys.stderr,
        )
        if use_rootfs:
            print(
                "==> Persistent Alpine rootfs mounted at / (/dev/vda); 'poweroff -f' to exit cleanly.",
                file=sys.stderr,
            )
        else:
            print(
                "==> Tip: run 'mount -t ext4 /dev/vda /mnt' inside Linux; 'poweroff -f' to exit cleanly.",
                file=sys.stderr,
            )
        if args.share:
            print(
                "==> Tip: mount shared dir inside Linux with 'mount -t virtiofs <tag> /mnt/host'.",
                file=sys.stderr,
            )

        return subprocess.run(cmd, check=False).returncode
    finally:
        if tmp_disk is not None:
            tmp_disk.unlink(missing_ok=True)
