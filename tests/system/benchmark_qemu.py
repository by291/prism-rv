"""Side-by-side benchmark comparing prism-rv against qemu-system-riscv64."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional

from conftest import (
    PtyConsole,
    parse_prism_stats,
    resolve_prism_rv_path,
    resolve_xv6_dir,
)

WORKLOADS_DIR = Path(__file__).resolve().parent / "workloads"
_CHECKSUM_RE = re.compile(r"CHECKSUM=(0x[0-9a-fA-F]+)")
_INSTRET_RE = re.compile(r"INSTRET=([0-9]+)")


@dataclass
class RunResult:
    emulator: str
    wall_sec: float
    boot_sec: Optional[float] = None
    guest_insns: Optional[int] = None
    mips: Optional[float] = None
    tbs_compiled: Optional[int] = None
    tlb_hit_rate: Optional[float] = None
    direct_chain_hits: Optional[int] = None
    indirect_cache_hits: Optional[int] = None
    code_cache_flushes: Optional[int] = None
    page_invalidations: Optional[int] = None
    checksum: Optional[str] = None
    inline_stats_enabled: bool = False


def compile_compute_bench(out_elf: Path) -> None:
    """Compile freestanding compute_bench.c into `out_elf` using riscv64-elf-gcc."""
    cc = (
        shutil.which("riscv64-elf-gcc")
        or shutil.which("riscv64-unknown-elf-gcc")
        or shutil.which("riscv64-linux-gnu-gcc")
        or "/opt/homebrew/bin/riscv64-elf-gcc"
    )
    if not (shutil.which(cc) or os.path.isfile(cc)):
        raise RuntimeError(
            "RISC-V GCC not found (install via: brew install riscv64-elf-gcc on macOS, "
            "or apt install gcc-riscv64-linux-gnu / gcc-riscv64-unknown-elf on Linux)"
        )

    cmd = [
        cc,
        "-O2",
        "-march=rv64imac_zicsr_zifencei",
        "-mabi=lp64",
        "-mcmodel=medany",
        "-nostdlib",
        "-nostartfiles",
        "-ffreestanding",
        "-fno-builtin",
        "-fno-stack-protector",
        "-fno-pie",
        "-no-pie",
        "-Wall",
        "-Wextra",
        "-T",
        str(WORKLOADS_DIR / "link.ld"),
        str(WORKLOADS_DIR / "start.S"),
        str(WORKLOADS_DIR / "compute_bench.c"),
        "-o",
        str(out_elf),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile compute_bench.c:\n{proc.stderr}")


def _parse_compute_output(stdout_text: str, label: str) -> tuple[str, Optional[int]]:
    cs_match = _CHECKSUM_RE.search(stdout_text)
    if not cs_match:
        raise RuntimeError(f"{label} did not print CHECKSUM=:\n{stdout_text}")
    ir_match = _INSTRET_RE.search(stdout_text)
    instret = int(ir_match.group(1)) if ir_match else None
    return cs_match.group(1).lower(), instret


def run_prism_compute(
    prism_rv_bin: Path,
    elf_path: Path,
    inline_stats: bool,
    timeout: float,
) -> RunResult:
    cmd = [str(prism_rv_bin), "--kernel", str(elf_path), "--stats"]
    if inline_stats:
        cmd.append("--inline-stats")

    t_start = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t_start
    if proc.returncode != 0:
        raise RuntimeError(
            f"prism-rv failed on compute_bench with code {proc.returncode}:\n{proc.stderr}"
        )

    checksum, _ = _parse_compute_output(proc.stdout, "prism-rv")
    stats = parse_prism_stats(proc.stderr)
    return RunResult(
        emulator="prism-rv (jit)",
        wall_sec=float(stats.get("wall_sec", elapsed)),
        guest_insns=int(stats["guest_insns"]),
        mips=float(stats["mips"]),
        tbs_compiled=int(stats["tbs_compiled"]),
        tlb_hit_rate=float(stats["tlb_hit_rate"]) if inline_stats else None,
        direct_chain_hits=int(stats["direct_chain_hits"]),
        indirect_cache_hits=int(stats["indirect_cache_hits"]) if inline_stats else None,
        code_cache_flushes=int(stats["code_cache_flushes"]),
        page_invalidations=int(stats.get("page_invalidations", 0)),
        checksum=checksum,
        inline_stats_enabled=inline_stats,
    )


def run_qemu_compute(
    qemu_bin: str,
    elf_path: Path,
    ref_guest_insns: Optional[int],
    timeout: float,
) -> RunResult:
    cmd = [
        qemu_bin,
        "-machine",
        "virt",
        "-bios",
        "none",
        "-m",
        "128M",
        "-smp",
        "1",
        "-nographic",
        "-kernel",
        str(elf_path),
    ]
    t_start = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t_start
    if proc.returncode != 0:
        raise RuntimeError(
            f"qemu-system-riscv64 failed on compute_bench with code {proc.returncode}:\n{proc.stderr}"
        )

    checksum, _ = _parse_compute_output(proc.stdout, "qemu-system-riscv64")
    mips = (ref_guest_insns / (elapsed * 1.0e6)) if (ref_guest_insns and elapsed > 0) else None
    return RunResult(
        emulator="qemu-system-riscv64",
        wall_sec=elapsed,
        guest_insns=ref_guest_insns,
        mips=mips,
        checksum=checksum,
    )


def run_prism_xv6(
    prism_rv_bin: Path,
    xv6_dir: Path,
    run_usertests: bool,
    quick_usertests: bool,
    inline_stats: bool,
    smp: int,
    timeout: float,
) -> RunResult:
    kernel = xv6_dir / "kernel" / "kernel"
    with tempfile.TemporaryDirectory(prefix="prism-bench-") as tmp_dir:
        disk_copy = Path(tmp_dir) / "fs.img"
        shutil.copyfile(xv6_dir / "fs.img", disk_copy)

        cmd = [
            str(prism_rv_bin),
            "--kernel",
            str(kernel),
            "--drive",
            str(disk_copy),
            "--smp",
            str(smp),
            "--stats",
        ]
        if inline_stats:
            cmd.append("--inline-stats")

        t_start = time.monotonic()
        with PtyConsole(cmd) as console:
            pos = console.wait_for("xv6 kernel is booting", timeout=30.0)
            pos = console.wait_for("$ ", timeout=30.0, start_pos=pos)
            boot_sec = time.monotonic() - t_start

            if run_usertests:
                console.send_line("usertests -q" if quick_usertests else "usertests")
                pos = console.wait_for("ALL TESTS PASSED", timeout=timeout, start_pos=pos)
                console.wait_for("$ ", timeout=15.0, start_pos=pos)

            total_wall = time.monotonic() - t_start
            exit_code = console.shutdown_ctrl_a_x(timeout=10.0)
            if exit_code != 0:
                raise RuntimeError(f"prism-rv exited with {exit_code}:\n{console.stderr_text}")
            stats = parse_prism_stats(console.stderr_text)

    guest_insns = int(stats["guest_insns"])
    wall_sec = float(stats.get("wall_sec", total_wall))
    return RunResult(
        emulator="prism-rv (jit)",
        wall_sec=wall_sec,
        boot_sec=boot_sec,
        guest_insns=guest_insns,
        mips=float(stats["mips"]),
        tbs_compiled=int(stats["tbs_compiled"]),
        tlb_hit_rate=float(stats["tlb_hit_rate"]) if inline_stats else None,
        direct_chain_hits=int(stats["direct_chain_hits"]),
        indirect_cache_hits=int(stats["indirect_cache_hits"]) if inline_stats else None,
        code_cache_flushes=int(stats["code_cache_flushes"]),
        page_invalidations=int(stats.get("page_invalidations", 0)),
        inline_stats_enabled=inline_stats,
    )


def run_qemu_xv6(
    qemu_bin: str,
    xv6_dir: Path,
    run_usertests: bool,
    quick_usertests: bool,
    smp: int,
    timeout: float,
) -> RunResult:
    kernel = xv6_dir / "kernel" / "kernel"
    with tempfile.TemporaryDirectory(prefix="qemu-bench-") as tmp_dir:
        disk_copy = Path(tmp_dir) / "fs.img"
        shutil.copyfile(xv6_dir / "fs.img", disk_copy)

        cmd = [
            qemu_bin,
            "-machine",
            "virt",
            "-bios",
            "none",
            "-kernel",
            str(kernel),
            "-m",
            "128M",
            "-smp",
            str(smp),
            "-nographic",
            "-global",
            "virtio-mmio.force-legacy=false",
            "-drive",
            f"file={disk_copy},if=none,format=raw,id=x0",
            "-device",
            "virtio-blk-device,drive=x0,bus=virtio-mmio-bus.0",
        ]
        t_start = time.monotonic()
        with PtyConsole(cmd) as console:
            pos = console.wait_for("xv6 kernel is booting", timeout=30.0)
            pos = console.wait_for("$ ", timeout=30.0, start_pos=pos)
            boot_sec = time.monotonic() - t_start

            if run_usertests:
                console.send_line("usertests -q" if quick_usertests else "usertests")
                pos = console.wait_for("ALL TESTS PASSED", timeout=timeout, start_pos=pos)
                console.wait_for("$ ", timeout=15.0, start_pos=pos)

            total_wall = time.monotonic() - t_start
            exit_code = console.shutdown_ctrl_a_x(timeout=10.0)
            if exit_code != 0:
                raise RuntimeError(
                    f"qemu-system-riscv64 exited with {exit_code}:\n{console.stderr_text}"
                )

    return RunResult(
        emulator="qemu-system-riscv64",
        wall_sec=total_wall,
        boot_sec=boot_sec,
    )


def run_prism_elf(
    prism_rv_bin: Path,
    elf_path: Path,
    inline_stats: bool,
    timeout: float,
) -> RunResult:
    cmd = [str(prism_rv_bin), "--kernel", str(elf_path), "--htif", "--stats"]
    if inline_stats:
        cmd.append("--inline-stats")
    t_start = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t_start
    if proc.returncode != 0:
        raise RuntimeError(
            f"prism-rv failed on {elf_path} with code {proc.returncode}:\n{proc.stderr}"
        )
    stats = parse_prism_stats(proc.stderr)
    return RunResult(
        emulator="prism-rv (jit)",
        wall_sec=float(stats.get("wall_sec", elapsed)),
        guest_insns=int(stats["guest_insns"]),
        mips=float(stats["mips"]),
        tbs_compiled=int(stats["tbs_compiled"]),
        tlb_hit_rate=float(stats["tlb_hit_rate"]) if inline_stats else None,
        direct_chain_hits=int(stats["direct_chain_hits"]),
        indirect_cache_hits=int(stats["indirect_cache_hits"]) if inline_stats else None,
        code_cache_flushes=int(stats["code_cache_flushes"]),
        page_invalidations=int(stats.get("page_invalidations", 0)),
        inline_stats_enabled=inline_stats,
    )


def print_report(workload_label: str, prism: RunResult, qemu: Optional[RunResult]) -> None:
    print(f"\n=== prism-rv vs qemu-system-riscv64 Benchmark ({workload_label}) ===")
    print(f"{'Metric':<28} | {'prism-rv (jit)':>18} | {'qemu-system-riscv64':>20}")
    print("-" * 72)
    qemu_wall = f"{qemu.wall_sec:.3f} s" if qemu else "N/A"
    print(f"{'Total wall time':<28} | {prism.wall_sec:>16.3f} s | {qemu_wall:>20}")
    if prism.boot_sec is not None:
        qemu_boot = f"{qemu.boot_sec:.3f} s" if (qemu and qemu.boot_sec is not None) else "N/A"
        print(f"{'Boot to $ prompt':<28} | {prism.boot_sec:>16.3f} s | {qemu_boot:>20}")
    if qemu and qemu.wall_sec > 0:
        ratio = prism.wall_sec / qemu.wall_sec
        throughput_pct = (qemu.wall_sec / prism.wall_sec) * 100.0 if prism.wall_sec > 0 else 0.0
        print(f"{'Wall-time ratio (prism/qemu)':<28} | {ratio:>17.2f}x | {'1.00x':>20}")
        print(f"{'Throughput vs QEMU TCG':<28} | {throughput_pct:>17.1f}% | {'100.0%':>20}")
    if prism.checksum is not None:
        qemu_cs = qemu.checksum if (qemu and qemu.checksum is not None) else "-"
        print(f"{'Checksum':<28} | {prism.checksum:>18} | {qemu_cs:>20}")
    if prism.guest_insns is not None:
        qemu_insns = f"{qemu.guest_insns:,}" if (qemu and qemu.guest_insns is not None) else "-"
        print(f"{'Guest instructions':<28} | {prism.guest_insns:>18,} | {qemu_insns:>20}")
    if prism.mips is not None:
        qemu_mips = f"{qemu.mips:.2f}" if (qemu and qemu.mips is not None) else "-"
        print(f"{'Emulated throughput (MIPS)':<28} | {prism.mips:>18.2f} | {qemu_mips:>20}")
    if prism.tbs_compiled is not None:
        print(f"{'TBs compiled':<28} | {prism.tbs_compiled:>18,} | {'-':>20}")
    if prism.tlb_hit_rate is not None:
        print(f"{'SoftTLB hit rate':<28} | {prism.tlb_hit_rate * 100:>17.2f}% | {'-':>20}")
    if prism.direct_chain_hits is not None:
        print(f"{'Direct chain hits':<28} | {prism.direct_chain_hits:>18,} | {'-':>20}")
    if prism.indirect_cache_hits is not None:
        print(f"{'Indirect cache hits':<28} | {prism.indirect_cache_hits:>18,} | {'-':>20}")
    if prism.code_cache_flushes is not None:
        print(f"{'CodeCache flushes':<28} | {prism.code_cache_flushes:>18,} | {'-':>20}")
    if prism.page_invalidations is not None:
        print(f"{'Page invalidations':<28} | {prism.page_invalidations:>18,} | {'-':>20}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark prism-rv vs qemu-system-riscv64.")
    parser.add_argument(
        "--xv6-dir",
        type=Path,
        default=None,
        help="Path to built xv6-riscv directory (default: $XV6_DIR)",
    )
    parser.add_argument(
        "--elf",
        type=Path,
        default=None,
        help="Optional standalone HTIF ELF to benchmark with prism-rv",
    )
    parser.add_argument(
        "--prism-rv",
        type=Path,
        default=resolve_prism_rv_path(),
        help="Path to prism-rv binary",
    )
    parser.add_argument(
        "--qemu",
        type=str,
        default=shutil.which("qemu-system-riscv64") or "/opt/homebrew/bin/qemu-system-riscv64",
        help="Path to qemu-system-riscv64 binary",
    )
    parser.add_argument(
        "--workload",
        choices=("compute", "usertests", "usertests-q", "boot"),
        default="usertests",
        help="Benchmark workload (default: usertests)",
    )
    parser.add_argument(
        "--smp",
        type=int,
        default=1,
        help="Number of RISC-V harts for xv6 benchmarks (1..8, default: 1)",
    )
    parser.add_argument(
        "--inline-stats",
        action="store_true",
        help="Pass --inline-stats to prism-rv to record SoftTLB/JumpCache hit counters",
    )
    parser.add_argument("--timeout", type=float, default=900.0, help="Per-run timeout in seconds")
    args = parser.parse_args()

    if not 1 <= args.smp <= 8:
        print(f"Error: --smp must be in range 1..8 (got {args.smp})", file=sys.stderr)
        return 1

    if not args.prism_rv.is_file():
        print(f"Error: prism-rv binary not found at {args.prism_rv}", file=sys.stderr)
        return 1

    if args.elf is not None:
        if not args.elf.is_file():
            print(f"Error: ELF not found at {args.elf}", file=sys.stderr)
            return 1
        prism_res = run_prism_elf(args.prism_rv, args.elf, args.inline_stats, args.timeout)
        print_report(args.elf.name, prism_res, None)
        return 0

    if args.workload == "compute":
        with tempfile.TemporaryDirectory(prefix="prism-compute-") as tmp_dir:
            elf_path = Path(tmp_dir) / "compute_bench.elf"
            print("Compiling freestanding compute_bench.c...", flush=True)
            compile_compute_bench(elf_path)

            print("Running prism-rv (compute)...", flush=True)
            prism_res = run_prism_compute(args.prism_rv, elf_path, args.inline_stats, args.timeout)

            qemu_res: Optional[RunResult] = None
            if shutil.which(args.qemu) or os.path.isfile(args.qemu):
                print("Running qemu-system-riscv64 (compute)...", flush=True)
                qemu_res = run_qemu_compute(
                    args.qemu, elf_path, prism_res.guest_insns, args.timeout
                )
                if prism_res.checksum != qemu_res.checksum:
                    print(
                        f"Error: CHECKSUM mismatch! prism-rv={prism_res.checksum} vs "
                        f"qemu={qemu_res.checksum}",
                        file=sys.stderr,
                    )
                    return 1
            else:
                print(
                    f"Warning: qemu-system-riscv64 not found at {args.qemu}; skipping QEMU run.",
                    file=sys.stderr,
                )

        print_report("freestanding compute_bench", prism_res, qemu_res)
        return 0

    xv6_dir = args.xv6_dir.expanduser() if args.xv6_dir else resolve_xv6_dir()
    if xv6_dir is None or not xv6_dir.is_dir():
        print("Error: set XV6_DIR or pass --xv6-dir pointing to built xv6-riscv", file=sys.stderr)
        return 1

    run_usertests = args.workload in ("usertests", "usertests-q")
    quick_usertests = args.workload == "usertests-q"

    print(f"Running prism-rv ({args.workload}, smp={args.smp})...", flush=True)
    prism_res = run_prism_xv6(
        args.prism_rv,
        xv6_dir,
        run_usertests,
        quick_usertests,
        args.inline_stats,
        args.smp,
        args.timeout,
    )

    qemu_res = None
    if shutil.which(args.qemu) or os.path.isfile(args.qemu):
        print(f"Running qemu-system-riscv64 ({args.workload}, smp={args.smp})...", flush=True)
        qemu_res = run_qemu_xv6(
            args.qemu, xv6_dir, run_usertests, quick_usertests, args.smp, args.timeout
        )
    else:
        print(
            f"Warning: qemu-system-riscv64 not found at {args.qemu}; skipping QEMU run.",
            file=sys.stderr,
        )

    print_report(f"xv6-riscv {args.workload}, smp={args.smp}", prism_res, qemu_res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
