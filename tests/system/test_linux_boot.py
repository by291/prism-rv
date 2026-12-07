"""Headless upstream OpenSBI + Linux + BusyBox + ext4 VirtIO-blk SMP system tests."""

from __future__ import annotations

import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import termios
import threading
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


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_virtio_net_dhcp_outbound_wget_hostfwd_and_warm_reboot(
    prism_rv_bin: Path,
    linux_artifacts: dict[str, Path],
    smp: int,
) -> None:
    """Offline end-to-end VirtIO-net test: DHCP, ping, 68 KiB outbound wget, hostfwd, and reboot."""
    bulk_payload = bytes(((i * 31 + 17) & 0xFF) for i in range(68 * 1024))
    expected_sha256 = hashlib.sha256(bulk_payload).hexdigest()

    class _PayloadHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/payload":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(bulk_payload)))
                self.end_headers()
                self.wfile.write(bulk_payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    http_server = ThreadingHTTPServer(("127.0.0.1", 0), _PayloadHandler)
    http_port = int(http_server.server_address[1])
    http_thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    http_thread.start()

    fwd_port = _pick_free_tcp_port()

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
        "--ram-mb",
        "256",
        "--smp",
        str(smp),
        "--net",
        "user",
        "--hostfwd",
        f"tcp:127.0.0.1:{fwd_port}-:9000",
    ]

    try:
        with PtyConsole(cmd) as console:
            sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
            linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
            pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

            # 1. Verify DHCP lease (`10.0.2.15/24`), DNS config (`10.0.2.3`), and ICMP ping.
            net_start = pos
            console.send_line(
                'ip addr show eth0; cat /etc/resolv.conf; ping -c 1 -W 2 10.0.2.2 && echo PING""_OK'
            )
            pos = console.wait_for("\nPING_OK\n", timeout=15.0, start_pos=net_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            net_out = console.output[net_start:pos]
            assert "10.0.2.15/24" in net_out, f"Missing DHCP address on eth0:\n{net_out}"
            assert "nameserver 10.0.2.3" in net_out, f"Missing virtual DNS entry:\n{net_out}"

            # 2. Verify outbound TCP NAT (68 KiB HTTP download via gateway alias `10.0.2.2`).
            wget_start = pos
            console.send_line(
                f"wget -qO- http://10.0.2.2:{http_port}/payload | sha256sum"
            )
            pos = console.wait_for(expected_sha256, timeout=20.0, start_pos=wget_start)
            pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)

            # 3. Verify inbound TCP `hostfwd` (`127.0.0.1:<fwd_port>` -> guest `:9000`).
            def verify_hostfwd_roundtrip(start_pos: int, tag: str) -> int:
                console.send_line(
                    f"nc -l -p 9000 -e /bin/sh -c "
                    f"\"cat > /tmp/hf_{tag}.txt; printf 'GUEST_REPLY_{tag}\\n'\" < /dev/null & "
                    f"echo NC_STARTED''_{tag}"
                )
                cur = console.wait_for(f"\nNC_STARTED_{tag}\n", timeout=10.0, start_pos=start_pos)
                cur = console.wait_for("# ", timeout=10.0, start_pos=cur)
                time.sleep(0.25)

                with socket.create_connection(("127.0.0.1", fwd_port), timeout=5.0) as sock:
                    sock.settimeout(5.0)
                    sock.sendall(f"HOST_MSG_{tag}\n".encode())
                    sock.shutdown(socket.SHUT_WR)
                    chunks: list[bytes] = []
                    while True:
                        data = sock.recv(4096)
                        if not data:
                            break
                        chunks.append(data)
                reply = b"".join(chunks).decode("utf-8", errors="replace")
                assert f"GUEST_REPLY_{tag}\n" in reply, f"Unexpected hostfwd reply: {reply!r}"

                chk_start = cur
                console.send_line(f"wait; cat /tmp/hf_{tag}.txt")
                cur = console.wait_for(f"HOST_MSG_{tag}\n", timeout=10.0, start_pos=chk_start)
                return console.wait_for("# ", timeout=10.0, start_pos=cur)

            pos = verify_hostfwd_roundtrip(pos, "boot1")

            # 4. On `--smp 1`, verify warm reboot preserves `hostfwd` and restores DHCP + wget.
            if smp == 1:
                reboot_start = pos
                console.send_line("reboot -f")
                sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=reboot_start)
                linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
                pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux2_pos)

                wget2_start = pos
                console.send_line(
                    f"wget -qO- http://10.0.2.2:{http_port}/payload | sha256sum"
                )
                pos = console.wait_for(expected_sha256, timeout=20.0, start_pos=wget2_start)
                pos = console.wait_for("\n# ", timeout=10.0, start_pos=pos)

                pos = verify_hostfwd_roundtrip(pos, "boot2")

            console.send_line("poweroff -f")
            exit_code = console.wait_exit(timeout=15.0)
            full_output = console.output
    finally:
        http_server.shutdown()
        http_server.server_close()
        http_thread.join(timeout=5.0)

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


@pytest.mark.parametrize("smp", [1, 3], ids=["smp1", "smp3"])
def test_linux_virtio_fs_bidirectional_ro_and_warm_reboot(
    prism_rv_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path, smp: int
) -> None:
    """Verify VirtIO-fs host directory sharing end-to-end (100% offline):
    - Multi-share mounting (`host` rw + `rodata` ro in Slots 4 & 5)
    - Host->guest & guest->host reads/writes including 192 KiB multi-page SHA-256
    - `mkdir`, `ls`, `mv`, `ln -s`, `readlink`, `chmod`, `rm`
    - Read-only `:ro` `-EROFS` enforcement
    - Host symlink escape confinement (never leaks outside host secret file)
    - Clean warm-reboot remount on `--smp 1`
    """
    outside_dir = tmp_path / "outside"
    rw_dir = tmp_path / "rw_share"
    ro_dir = tmp_path / "ro_share"
    outside_dir.mkdir()
    rw_dir.mkdir()
    ro_dir.mkdir()

    secret_file = outside_dir / "secret.txt"
    secret_file.write_text("TOP_SECRET_HOST_DATA\n", encoding="utf-8")

    (rw_dir / "seed.txt").write_text("hello-from-host\n", encoding="utf-8")
    (ro_dir / "ro_seed.txt").write_text("readonly-from-host\n", encoding="utf-8")

    # Seed a 192 KiB binary file on the host (exceeds single 128 KiB FUSE transfer).
    host_bulk = bytes(((i * 73 + 19) & 0xFF) for i in range(192 * 1024))
    host_bulk_sha = hashlib.sha256(host_bulk).hexdigest()
    (rw_dir / "host_bulk.bin").write_bytes(host_bulk)

    # Plant a host symlink inside `rw_dir` pointing to the outside secret file.
    os.symlink(secret_file, rw_dir / "escape_link")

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
        "--ram-mb",
        "256",
        "--smp",
        str(smp),
        "--share",
        f"{rw_dir}:host",
        "--share",
        f"{ro_dir}:rodata:ro",
    ]

    with PtyConsole(cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

        # 1. Mount both shares and verify host-seeded reads + 192 KiB SHA-256.
        mnt_start = pos
        console.send_line(
            "mkdir -p /mnt/host /mnt/ro && "
            "mount -t virtiofs host /mnt/host && "
            "mount -t virtiofs rodata /mnt/ro && "
            "cat /mnt/host/seed.txt && cat /mnt/ro/ro_seed.txt && "
            "sha256sum /mnt/host/host_bulk.bin && echo FS_MOUNT''_OK"
        )
        pos = console.wait_for("\nFS_MOUNT_OK\n", timeout=20.0, start_pos=mnt_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        mnt_out = console.output[mnt_start:pos]
        assert "hello-from-host" in mnt_out
        assert "readonly-from-host" in mnt_out
        assert host_bulk_sha in mnt_out, f"192 KiB read SHA mismatch:\n{mnt_out}"

        # 2. Guest->host mutations: create/write 192 KiB copy, mkdir, mv, symlink, rm.
        mut_start = pos
        console.send_line(
            "cp /mnt/host/host_bulk.bin /mnt/host/guest_bulk.bin && "
            "mkdir -p /mnt/host/sub && "
            "echo guest-written > /mnt/host/sub/tmp.txt && "
            "mv /mnt/host/sub/tmp.txt /mnt/host/sub/final.txt && "
            "ln -s ../seed.txt /mnt/host/sub/rel_link && "
            "readlink /mnt/host/sub/rel_link && "
            "chmod 0640 /mnt/host/sub/final.txt && "
            "touch /mnt/host/sub/delete_me && rm /mnt/host/sub/delete_me && "
            "ls -a /mnt/host/sub && echo FS_MUT''_OK"
        )
        pos = console.wait_for("\nFS_MUT_OK\n", timeout=20.0, start_pos=mut_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        mut_out = console.output[mut_start:pos]
        assert "../seed.txt" in mut_out
        assert "final.txt" in mut_out

        # Verify byte-identical visibility on the host filesystem.
        assert (rw_dir / "guest_bulk.bin").read_bytes() == host_bulk
        assert (rw_dir / "sub" / "final.txt").read_text(encoding="utf-8") == "guest-written\n"
        assert os.readlink(rw_dir / "sub" / "rel_link") == "../seed.txt"
        assert not (rw_dir / "sub" / "delete_me").exists()

        # 3. Verify read-only enforcement on `/mnt/ro` and host symlink confinement.
        sec_start = pos
        console.send_line(
            "(touch /mnt/ro/should_fail 2>&1 || echo RO_REJECT''_OK); "
            "(cat /mnt/host/escape_link 2>&1 || echo ESCAPE_BLOCKED''_OK)"
        )
        pos = console.wait_for("\nESCAPE_BLOCKED_OK\n", timeout=15.0, start_pos=sec_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        sec_out = console.output[sec_start:pos]
        assert "RO_REJECT_OK" in sec_out
        assert "TOP_SECRET_HOST_DATA" not in sec_out
        assert not (ro_dir / "should_fail").exists()

        # 4. On `--smp 1`, verify warm reboot resets server cleanly and remounts.
        if smp == 1:
            rb_start = pos
            console.send_line("umount /mnt/ro; umount /mnt/host; reboot -f")
            sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
            linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
            pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux2_pos)

            rm_start = pos
            console.send_line(
                "mount -t virtiofs host /mnt/host && "
                "cat /mnt/host/sub/final.txt && echo FS_REBOOT''_OK"
            )
            pos = console.wait_for("\nFS_REBOOT_OK\n", timeout=15.0, start_pos=rm_start)
            pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
            assert "guest-written" in console.output[rm_start:pos]

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
    assert "rcu_preempt detected stalls" not in full_output


def test_linux_persistent_ext4_switch_root_across_warm_reboot(
    prism_rv_bin: Path, linux_artifacts: dict[str, Path], tmp_path: Path
) -> None:
    """Verify persistent ext4 rootfs boot (`root=/dev/vda` -> `switch_root`)
    completely offline by self-bootstrapping a temporary 16 MiB ext4 rootfs
    via `prism-rv` + `VirtIO-fs`, booting into it, writing a file under `/etc`,
    warm-rebooting (`reboot -f`), and confirming persistence on `/`.
    """
    stage_dir = tmp_path / "rootfs_stage"
    for sub in ("bin", "sbin", "dev", "dev/pts", "etc", "etc/init.d", "mnt", "mnt/host",
                "proc", "run", "sys", "tmp", "usr/bin", "usr/sbin"):
        (stage_dir / sub).mkdir(parents=True, exist_ok=True)

    (stage_dir / "etc" / "init.d" / "rcS").write_text(
        "#!/bin/sh\n"
        "mount -t proc none /proc 2>/dev/null || true\n"
        "mount -t sysfs none /sys 2>/dev/null || true\n"
        "mount -t devtmpfs none /dev 2>/dev/null || true\n"
        "mkdir -p /dev/pts /run /tmp /mnt/host\n"
        "chmod 1777 /tmp 2>/dev/null || true\n",
        encoding="utf-8",
    )
    os.chmod(stage_dir / "etc" / "init.d" / "rcS", 0o755)

    (stage_dir / "etc" / "inittab").write_text(
        "::sysinit:/etc/init.d/rcS\n"
        "hvc0::respawn:-/bin/sh # prism-rv-console\n"
        "::ctrlaltdel:/sbin/reboot\n"
        "::shutdown:/bin/umount -a -r\n",
        encoding="utf-8",
    )

    (stage_dir / "etc" / "profile").write_text(
        "export PATH=/bin:/sbin:/usr/bin:/usr/sbin\n"
        "export PS1='# '\n",
        encoding="utf-8",
    )

    rootfs_img = tmp_path / "test_rootfs.ext4"
    with rootfs_img.open("wb") as f:
        f.truncate(16 * 1024 * 1024)

    # Phase A: Format and populate `test_rootfs.ext4` offline using guest `mke2fs`
    # + our `VirtIO-fs` staging share + static BusyBox from the initramfs.
    build_cmd = [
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
        str(rootfs_img),
        "--share",
        f"{stage_dir}:stage:ro",
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]

    with PtyConsole(build_cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

        console.send_line(
            "mke2fs -q -t ext4 -F /dev/vda && "
            "mount -t ext4 /dev/vda /mnt && "
            "mkdir -p /stage && mount -t virtiofs stage /stage && "
            "cp -a /stage/. /mnt/ && "
            "cp /bin/busybox /mnt/bin/busybox && chmod 0755 /mnt/bin/busybox && "
            "for cmd in sh mount umount mkdir chmod cat echo sync grep sed rm ls; do "
            "  ln -sf /bin/busybox /mnt/bin/$cmd; "
            "done && "
            "ln -sf /bin/busybox /mnt/sbin/init && "
            "ln -sf /bin/busybox /mnt/sbin/reboot && "
            "ln -sf /bin/busybox /mnt/sbin/poweroff && "
            "sync && umount /stage && umount /mnt && echo ROOTFS_BUILD''_OK"
        )
        pos = console.wait_for("\nROOTFS_BUILD_OK\n", timeout=25.0, start_pos=pos)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        console.send_line("poweroff -f")
        rc_build = console.wait_exit(timeout=15.0)

    assert rc_build == 0

    # Phase B: Boot directly into persistent `root=/dev/vda`, verify `/` is ext4,
    # write a marker file, warm reboot, and confirm the file persists across reboot.
    boot_cmd = [
        str(prism_rv_bin),
        "--bios",
        str(linux_artifacts["bios"]),
        "--kernel",
        str(linux_artifacts["kernel"]),
        "--initrd",
        str(linux_artifacts["initrd"]),
        "--cmdline",
        "console=ttyS0 earlycon=sbi root=/dev/vda",
        "--drive",
        str(rootfs_img),
        "--ram-mb",
        "256",
        "--smp",
        "1",
    ]

    with PtyConsole(boot_cmd) as console:
        sbi_pos = console.wait_for("OpenSBI", timeout=15.0)
        linux_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux_pos)

        chk1_start = pos
        console.send_line(
            "mount | grep ' on / ' && "
            "echo persistent-marker-42 > /etc/prism_persist.txt && sync && "
            "echo PERSIST_WRITE''_OK"
        )
        pos = console.wait_for("\nPERSIST_WRITE_OK\n", timeout=15.0, start_pos=chk1_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        assert "ext4" in console.output[chk1_start:pos]

        # Warm reboot and verify `/etc/prism_persist.txt` survived on `/`.
        rb_start = pos
        console.send_line("reboot -f")
        sbi2_pos = console.wait_for("OpenSBI", timeout=20.0, start_pos=rb_start)
        linux2_pos = console.wait_for("Linux version", timeout=20.0, start_pos=sbi2_pos)
        pos = console.wait_for("\n# ", timeout=25.0, start_pos=linux2_pos)

        chk2_start = pos
        console.send_line("cat /etc/prism_persist.txt && echo PERSIST_READ''_OK")
        pos = console.wait_for("\nPERSIST_READ_OK\n", timeout=15.0, start_pos=chk2_start)
        pos = console.wait_for("# ", timeout=10.0, start_pos=pos)
        assert "persistent-marker-42" in console.output[chk2_start:pos]

        console.send_line("poweroff -f")
        exit_code = console.wait_exit(timeout=15.0)
        full_output = console.output

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
    assert "Kernel panic" not in full_output
    assert "Oops" not in full_output
