"""Headless xv6-riscv (CPUS=1) boot, shell sanity, and usertests verification."""

from __future__ import annotations

from pathlib import Path

from conftest import PtyConsole, parse_prism_stats


def test_xv6_boot_shell_and_usertests(
    prism_rv_bin: Path,
    xv6_dir: Path,
    xv6_disk_copy: Path,
) -> None:
    """Boot xv6-riscv cleanly, verify shell commands, and pass full usertests."""
    kernel = xv6_dir / "kernel" / "kernel"
    cmd = [
        str(prism_rv_bin),
        "--kernel",
        str(kernel),
        "--drive",
        str(xv6_disk_copy),
        "--stats",
        "--inline-stats",
    ]

    with PtyConsole(cmd) as console:
        pos = console.wait_for("xv6 kernel is booting", timeout=20.0)
        pos = console.wait_for("$ ", timeout=30.0, start_pos=pos)

        console.send_line("echo hello")
        pos = console.wait_for("hello\n", timeout=10.0, start_pos=pos)
        pos = console.wait_for("$ ", timeout=10.0, start_pos=pos)

        console.send_line("ls")
        pos = console.wait_for("usertests", timeout=10.0, start_pos=pos)
        pos = console.wait_for("$ ", timeout=10.0, start_pos=pos)

        console.send_line("usertests")
        pos = console.wait_for("ALL TESTS PASSED", timeout=900.0, start_pos=pos)
        console.wait_for("$ ", timeout=15.0, start_pos=pos)

        exit_code = console.shutdown_ctrl_a_x(timeout=10.0)
        stats = parse_prism_stats(console.stderr_text)

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert stats.get("guest_insns", 0) > 0, f"Expected --stats output in stderr:\n{console.stderr_text}"
    assert stats.get("tlb_hit_rate", 0.0) >= 0.90, (
        f"Unexpectedly low SoftTLB hit rate ({stats.get('tlb_hit_rate'):.2%}): {stats}"
    )
    assert stats.get("code_cache_flushes", 0) <= 2, (
        f"Unexpected CodeCache flush storm under page-granular invalidation: {stats}"
    )
