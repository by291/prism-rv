"""Headless upstream OpenSBI + Linux + BusyBox + ext4 VirtIO-blk SMP system tests."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import termios
import time

import pytest

from conftest import PtyConsole, parse_prism_stats


@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_busybox_ext4_boot_and_poweroff(
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
    tmp_path: Path,
    smp: int,
) -> None:
    """Boot OpenSBI + Linux + BusyBox under --smp {1,3}, verify RTC/RNG/hvc0/ext4, and poweroff."""
    disk_copy = tmp_path / f"disk_smp{smp}.ext4"
    shutil.copyfile(linux_artifacts["disk"], disk_copy)

    cmd = [
        str(prism_rv_bin),
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--drive",
        str(disk_copy),
        "--ram-mb",
        "256",
        "--smp",
        str(smp),
        "--stats",
    ]

    with PtyConsole(cmd) as console:
        # 1. Wait for OpenSBI -> Linux kernel -> virtio_blk probe -> BusyBox `# ` shell.
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        vda_pos = console.wait_for("vda", timeout=20.0, start_pos=linux_pos)
        pos = console.wait_for("\n# ", timeout=15.0, start_pos=vda_pos)

        # 2. Verify kernel identity, SMP CPU count, VirtIO-blk, VirtIO-console (/dev/hvc0),
        #    Goldfish RTC UTC clock sync, and VirtIO-RNG (/dev/hwrng).
        host_epoch = int(time.time())
        probe_start = pos
        console.send_line(
            'uname -a; echo "CPUS=$(grep -c ^processor /proc/cpuinfo)"; '
            'ls /dev/vda; echo "TTY=$(tty)"; echo "EPOCH=$(date -u +%s)"; '
            'echo "HWRNG=$(dd if=/dev/hwrng bs=16 count=1 2>/dev/null | wc -c)"'
        )
        pos = console.wait_for("HWRNG=", timeout=15.0, start_pos=probe_start)
        pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)
        info_out = console.output[probe_start:pos]
        assert "Linux" in info_out and "riscv64" in info_out, (
            f"Unexpected uname output:\n{info_out}"
        )
        assert f"CPUS={smp}\n" in info_out, f"Unexpected CPU count:\n{info_out}"
        assert "/dev/vda" in info_out, f"Missing /dev/vda node:\n{info_out}"
        assert "TTY=/dev/hvc0\n" in info_out, f"Expected shell on /dev/hvc0:\n{info_out}"

        epoch_match = re.search(r"EPOCH=(\d+)", info_out)
        assert epoch_match is not None, f"Missing EPOCH output:\n{info_out}"
        guest_epoch = int(epoch_match.group(1))
        assert abs(guest_epoch - host_epoch) <= 30, (
            f"Goldfish RTC drift too large: guest={guest_epoch}, host={host_epoch}"
        )

        hwrng_match = re.search(r"HWRNG=\s*(\d+)", info_out)
        assert hwrng_match is not None and int(hwrng_match.group(1)) == 16, (
            f"Unexpected /dev/hwrng read count:\n{info_out}"
        )

        # 3. Verify pre-seeded ext4 filesystem integrity, read/write persistence, and
        #    repeated mount/e2fsck cycles (regression test for SMP mip RMW + VirtIO-blk).
        stress_cmd = (
            "e2fsck -fn /dev/vda && "
            "mount -t ext4 /dev/vda /mnt && "
            "cat /mnt/seed.txt && "
            f"echo phase5_smp_{smp} > /mnt/phase5_check.txt && "
            "sync && umount /mnt && "
            "for i in 1 2 3; do "
            "e2fsck -fn /dev/vda && mount -t ext4 /dev/vda /mnt && "
            "cat /mnt/phase5_check.txt && echo iter_$i > /mnt/iter_$i.txt && "
            'umount /mnt || { echo EXT4""_FAIL_$i; false; }; '
            'done && echo EXT4""_ALL_OK'
        )
        stress_start = pos
        console.send_line(stress_cmd)
        pos = console.wait_for("\nEXT4_ALL_OK\n", timeout=30.0, start_pos=stress_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)

        stress_out = console.output[stress_start:pos]
        assert "\nprism-ext4-seed\n" in stress_out, (
            f"Missing seed file contents:\n{stress_out}"
        )
        assert f"\nphase5_smp_{smp}\n" in stress_out, (
            f"Missing persisted write:\n{stress_out}"
        )
        assert "\nEXT4_FAIL_" not in stress_out, f"ext4 stress cycle failed:\n{stress_out}"

        # 4. Trigger clean OpenSBI SRST -> SiFive Test (0x5555) poweroff.
        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        stats = parse_prism_stats(console.stderr_text)
        full_output = console.output

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "can't access tty" not in full_output, (
        f"BusyBox shell lacked controlling TTY:\n{full_output[-2000:]}"
    )
    assert "Kernel panic" not in full_output, f"Linux kernel panicked:\n{full_output[-2000:]}"
    assert "Oops" not in full_output, f"Linux kernel Oops:\n{full_output[-2000:]}"
    assert "rcu_preempt detected stalls" not in full_output, (
        f"Linux RCU stall detected:\n{full_output[-2000:]}"
    )
    assert stats.get("guest_insns", 0) > 0, (
        f"Expected --stats output in stderr:\n{console.stderr_text}"
    )


def test_linux_interactive_ctrl_c_resize_and_warm_reboot(
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
) -> None:
    """Verify SIGWINCH resize sync, Ctrl+C passthrough, warm reboot, and --no-reboot."""
    base_cmd = [
        str(prism_rv_bin),
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi",
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]

    with PtyConsole(base_cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)

        # 1. Resize host PTY and send SIGWINCH -> guest `stty size` on /dev/hvc0 updates.
        assert console.master_fd is not None and console.proc is not None
        winsz = struct.pack("HHHH", 42, 120, 0, 0)
        fcntl.ioctl(console.master_fd, termios.TIOCSWINSZ, winsz)
        os.kill(console.proc.pid, signal.SIGWINCH)
        time.sleep(0.25)

        resize_start = pos
        console.send_line("stty size")
        pos = console.wait_for("\n# ", timeout=10.0, start_pos=resize_start)
        resize_out = console.output[resize_start:pos]
        assert "42 120" in resize_out, f"Expected resized hvc0 dimensions 42 120:\n{resize_out}"

        # 2. Ctrl+C (0x03) interrupts foreground guest `sleep 30` without killing prism-rv.
        sigint_start = pos
        console.send_line("sleep 30")
        time.sleep(0.3)
        console.send_bytes(b"\x03")
        pos = console.wait_for("# ", timeout=10.0, start_pos=sigint_start + len("sleep 30"))

        console.send_line('echo AFTER_SIGINT""_OK')
        pos = console.wait_for("\nAFTER_SIGINT_OK\n", timeout=10.0, start_pos=pos)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)

        # 3. `reboot -f` triggers a true warm reboot back through OpenSBI -> Linux -> shell.
        reboot_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=reboot_start)
        linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
        pos2 = console.wait_for("\n# ", timeout=20.0, start_pos=linux2_pos)

        console.send_line('echo WARM_REBOOT""_OK')
        pos2 = console.wait_for("\nWARM_REBOOT_OK\n", timeout=10.0, start_pos=pos2)
        pos2 = console.wait_for("# ", timeout=10.0, start_pos=pos2)

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "can't access tty" not in full_output
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output

    # 4. Verify `--console uart` fallback (/dev/ttyS0) and `--no-reboot` on `reboot -f`.
    with PtyConsole([*base_cmd, "--console", "uart", "--no-reboot"]) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=20.0, start_pos=linux_pos)

        tty_start = pos
        console.send_line('echo "TTY=$(tty)"')
        pos = console.wait_for("\n# ", timeout=10.0, start_pos=tty_start)
        assert "TTY=/dev/ttyS0\n" in console.output[tty_start:pos], (
            f"Expected UART fallback /dev/ttyS0:\n{console.output[tty_start:pos]}"
        )

        console.send_line("reboot -f")
        exit_code = console.wait_exit(timeout=15.0)
        no_reboot_output = console.output

    assert exit_code == 0, f"prism-rv --no-reboot exited with {exit_code}"
    assert no_reboot_output.count("OpenSBI") == 1, (
        f"Expected single OpenSBI boot under --no-reboot:\n{no_reboot_output[-2000:]}"
    )
