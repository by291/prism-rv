"""Headless unmodified xv6-riscv (--smp 3) boot, repeated usertests -q, and full usertests."""

from __future__ import annotations

from pathlib import Path

from conftest import PtyConsole, parse_prism_stats


def test_xv6_smp3_boot_repeated_quick_and_full_usertests(
    prism_rv_bin: Path,
    xv6_dir: Path,
    xv6_disk_copy: Path,
) -> None:
    """Boot unmodified xv6-riscv with --smp 3, pass usertests -q twice and full usertests."""
    kernel = xv6_dir / "kernel" / "kernel"
    cmd = [
        str(prism_rv_bin),
        "--kernel",
        str(kernel),
        "--drive",
        str(xv6_disk_copy),
        "--smp",
        "3",
        "--stats",
    ]

    with PtyConsole(cmd) as console:
        boot_pos = console.wait_for("xv6 kernel is booting", timeout=20.0)
        prompt_pos = console.wait_for("$ ", timeout=30.0, start_pos=boot_pos)

        # Verify both secondary harts came online (output order between hart 1 and
        # hart 2 is non-deterministic across host cores, so check both substrings
        # within the boot banner window before the shell prompt).
        boot_banner = console.output[boot_pos:prompt_pos]
        assert "hart 1 starting" in boot_banner, f"Hart 1 did not start:\n{boot_banner}"
        assert "hart 2 starting" in boot_banner, f"Hart 2 did not start:\n{boot_banner}"

        pos = prompt_pos

        # Two back-to-back `usertests -q` runs to stress SMP process/page reuse.
        for run_idx in range(2):
            console.send_line("usertests -q")
            pos = console.wait_for(
                "ALL TESTS PASSED",
                timeout=180.0,
                start_pos=pos,
            )
            pos = console.wait_for("$ ", timeout=20.0, start_pos=pos)
            assert "panic:" not in console.output, (
                f"xv6 panicked during usertests -q run {run_idx + 1}:\n{console.output[-2000:]}"
            )

        # Full `usertests` under 3 concurrent harts.
        console.send_line("usertests")
        pos = console.wait_for("ALL TESTS PASSED", timeout=600.0, start_pos=pos)
        console.wait_for("$ ", timeout=20.0, start_pos=pos)
        assert "panic:" not in console.output, (
            f"xv6 panicked during full usertests:\n{console.output[-2000:]}"
        )

        exit_code = console.shutdown_ctrl_a_x(timeout=10.0)
        stats = parse_prism_stats(console.stderr_text)

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert stats.get("guest_insns", 0) > 0, (
        f"Expected --stats output in stderr:\n{console.stderr_text}"
    )
    assert stats.get("code_cache_flushes", 0) <= 6, (
        f"Unexpected CodeCache flush storm across 3 harts: {stats}"
    )
