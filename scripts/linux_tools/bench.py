"""Head-to-head Linux wall-clock benchmark suite: prism-rv vs. QEMU."""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

from .env import (
    PtyRunner,
    build_prism_cmd,
    build_qemu_cmd,
    default_linux_dir,
    default_prism_bin,
    resolve_bios,
)

ALL_CASES = ("boot1", "boot3", "e2fsck", "sha256", "forkexec")

CASE_LABELS = {
    "boot1": "Linux cold boot (--smp 1)",
    "boot3": "Linux cold boot (--smp 3)",
    "e2fsck": "10x e2fsck + mount + umount",
    "sha256": "sha256sum 64 MiB",
    "forkexec": "200x /bin/true",
}


def _run_once(
    engine: str,
    case: str,
    *,
    prism_bin: Path,
    bios: Path,
    linux_dir: Path,
    stats: bool = False,
) -> tuple[float, str]:
    """Run one benchmark case on a fresh ephemeral ext4 disk copy."""
    with tempfile.TemporaryDirectory(prefix="prism_bench_") as td:
        disk_copy = Path(td) / "disk.ext4"
        shutil.copyfile(linux_dir / "disk.ext4", disk_copy)
        smp = 3 if case == "boot3" else 1

        # Match hardware surface across both engines: UART console, no VirtIO-net.
        if engine == "prism":
            cmd = build_prism_cmd(
                prism_bin=prism_bin,
                bios=bios,
                kernel=linux_dir / "Image",
                initrd=linux_dir / "initramfs.cpio.gz",
                disk=disk_copy,
                smp=smp,
                console="uart",
                net_mode="none",
                no_reboot=True,
                stats=stats,
            )
        else:
            cmd = build_qemu_cmd(
                bios=bios,
                kernel=linux_dir / "Image",
                initrd=linux_dir / "initramfs.cpio.gz",
                disk=disk_copy,
                smp=smp,
                enable_net=False,
            )

        t_boot0 = time.monotonic()
        with PtyRunner(cmd, capture_stderr=stats) as runner:
            pos = runner.wait_for(b"\n# ")
            t_boot1 = time.monotonic()

            if case in ("boot1", "boot3"):
                elapsed = t_boot1 - t_boot0
                runner.shutdown()
                return elapsed, runner.stderr_text

            if case == "e2fsck":
                t0 = time.monotonic()
                runner.send(
                    "i=0; while [ $i -lt 10 ]; do "
                    "e2fsck -fp /dev/vda >/dev/null && mount -t ext4 /dev/vda /mnt && umount /mnt; "
                    "i=$((i+1)); done; echo __BENCH''_DONE__"
                )
                runner.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
            elif case == "sha256":
                runner.send(
                    "dd if=/dev/zero of=/tmp/bench64.bin bs=1048576 count=64 2>/dev/null "
                    "&& echo __PREP''_OK__"
                )
                pos = runner.wait_for(b"\n__PREP_OK__\n", start_pos=pos)
                pos = runner.wait_for(b"# ", start_pos=pos)
                t0 = time.monotonic()
                runner.send("sha256sum /tmp/bench64.bin && echo __BENCH''_DONE__")
                runner.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
            elif case == "forkexec":
                t0 = time.monotonic()
                runner.send(
                    "i=0; while [ $i -lt 200 ]; do /bin/true; i=$((i+1)); done; "
                    "echo __BENCH''_DONE__"
                )
                runner.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
            else:
                raise ValueError(f"unknown benchmark case: {case}")

            elapsed = time.monotonic() - t0
            runner.shutdown()
            return elapsed, runner.stderr_text


def add_bench_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "bench",
        help="Run head-to-head Linux benchmarks (prism-rv vs. qemu-system-riscv64).",
    )
    p.add_argument(
        "--runs", type=int, default=3, help="Timed runs per case (default: 3)."
    )
    p.add_argument(
        "--only", default="", help=f"Comma-separated subset of: {','.join(ALL_CASES)}."
    )
    p.add_argument(
        "--prism-only", action="store_true", help="Skip qemu-system-riscv64 baseline."
    )
    p.add_argument(
        "--stats",
        default="",
        metavar="CASE",
        help="Run one prism-rv case with --stats and print JIT counters.",
    )
    p.add_argument(
        "--prism-bin",
        type=Path,
        default=default_prism_bin(),
        help="Override prism-rv binary path.",
    )
    p.add_argument(
        "--linux-dir",
        type=Path,
        default=default_linux_dir(prefer_existing=True),
        help="Override Linux artifact directory.",
    )
    p.add_argument(
        "--bios", type=Path, default=None, help="Override OpenSBI firmware binary."
    )
    p.set_defaults(handler=cmd_bench)


def cmd_bench(args: argparse.Namespace) -> int:
    bios = resolve_bios(args.bios, args.linux_dir)
    if not (args.prism_bin.is_file() and os.access(args.prism_bin, os.X_OK)):
        print(
            f"error: prism-rv binary not found at '{args.prism_bin}'", file=sys.stderr
        )
        return 1
    if bios is None or not bios.is_file():
        print("error: OpenSBI BIOS not found (pass --bios)", file=sys.stderr)
        return 1
    for name in ("Image", "initramfs.cpio.gz", "disk.ext4"):
        if not (args.linux_dir / name).is_file():
            print(
                f"error: missing '{args.linux_dir / name}' (run ./scripts/linux.py fetch first)",
                file=sys.stderr,
            )
            return 1
    if (
        not args.prism_only
        and not args.stats
        and not shutil.which("qemu-system-riscv64")
    ):
        print(
            "error: qemu-system-riscv64 not found in PATH (or pass --prism-only)",
            file=sys.stderr,
        )
        return 1

    if args.stats:
        if args.stats not in ALL_CASES:
            print(
                f"error: unknown benchmark case '{args.stats}' (valid: {', '.join(ALL_CASES)})",
                file=sys.stderr,
            )
            return 2
        elapsed, stats_out = _run_once(
            "prism",
            args.stats,
            prism_bin=args.prism_bin,
            bios=bios,
            linux_dir=args.linux_dir,
            stats=True,
        )
        print(f"=== prism-rv --stats ({args.stats}): {elapsed:.3f} s ===")
        print(stats_out.strip())
        return 0

    if args.only:
        cases = [c.strip() for c in args.only.split(",") if c.strip()]
        unknown = [c for c in cases if c not in ALL_CASES]
        if unknown:
            print(f"error: unknown benchmark case(s): {unknown}", file=sys.stderr)
            return 2
    else:
        cases = list(ALL_CASES)

    other = "(skipped)" if args.prism_only else "qemu-system-riscv64"
    print(f"Benchmarking ({args.runs}-run median): prism-rv vs. {other}")
    print("-" * 86)
    print(f"{'Workload':<30} | {'prism-rv':>18} | {'QEMU':>18} | {'Ratio':>8}")
    print("-" * 86)

    for case in cases:
        p_times = [
            _run_once(
                "prism",
                case,
                prism_bin=args.prism_bin,
                bios=bios,
                linux_dir=args.linux_dir,
            )[0]
            for _ in range(args.runs)
        ]
        p_med = statistics.median(p_times)
        p_str = f"{p_med:.3f}s ({min(p_times):.3f}-{max(p_times):.3f})"

        if args.prism_only:
            print(
                f"{CASE_LABELS[case]:<30} | {p_str:>18} | {'-':>18} | {'-':>8}",
                flush=True,
            )
            continue

        q_times = [
            _run_once(
                "qemu",
                case,
                prism_bin=args.prism_bin,
                bios=bios,
                linux_dir=args.linux_dir,
            )[0]
            for _ in range(args.runs)
        ]
        q_med = statistics.median(q_times)
        q_str = f"{q_med:.3f}s ({min(q_times):.3f}-{max(q_times):.3f})"
        ratio = p_med / q_med if q_med > 0 else 0.0
        print(
            f"{CASE_LABELS[case]:<30} | {p_str:>18} | {q_str:>18} | {ratio:>7.2f}x",
            flush=True,
        )

    print("-" * 86)
    return 0
