"""Unit tests for `scripts/linux.py`, `scripts/linux_tools/`, and `scripts/linux_assets/`."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import linux
from linux_tools import env, fetch


class TestLinuxAssets(unittest.TestCase):
    """Verify required guest templates exist with expected executable permissions."""

    def test_required_assets_exist_and_scripts_are_executable(self) -> None:
        required = (
            ("initramfs/init", True),
            ("initramfs/etc/udhcpc.script", True),
            ("rootfs/etc/fstab", False),
            ("rootfs/etc/hostname", False),
            ("rootfs/etc/hosts", False),
            ("rootfs/etc/inittab", False),
            ("rootfs/etc/profile", False),
            ("rootfs/etc/init.d/rcS", True),
        )
        for rel, expect_exec in required:
            path = env.ASSETS_DIR / rel
            self.assertTrue(path.is_file(), f"Missing guest asset: {path}")
            is_exec = bool(path.stat().st_mode & stat.S_IXUSR)
            self.assertEqual(is_exec, expect_exec, f"Unexpected exec bit on {rel}")


class TestFetchParsers(unittest.TestCase):
    """Verify pure-Python Alpine index and release parsers."""

    def test_parse_apkindex_resolves_requested_packages(self) -> None:
        sample = (
            "C:Q1abc=\n"
            "P:linux-lts\n"
            "V:6.12.20-r0\n"
            "\n"
            "P:busybox-static\n"
            "V:1.37.0-r12\n"
            "\n"
            "P:musl\n"
            "V:1.2.5-r9\n"
        )
        resolved = fetch.parse_apkindex(sample, ("linux-lts", "musl"))
        self.assertEqual(
            resolved,
            {
                "linux-lts": "linux-lts-6.12.20-r0.apk",
                "musl": "musl-1.2.5-r9.apk",
            },
        )

    def test_parse_apkindex_raises_on_missing_package(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            fetch.parse_apkindex("P:musl\nV:1.2.5-r9\n", ("musl", "e2fsprogs"))
        self.assertIn("e2fsprogs", str(ctx.exception))

    def test_parse_minirootfs_filename(self) -> None:
        yaml_text = (
            "- flavor: alpine-standard\n"
            "  file: alpine-standard-3.21.3-riscv64.iso\n"
            "- flavor: alpine-minirootfs\n"
            "  file: alpine-minirootfs-3.21.3-riscv64.tar.gz\n"
        )
        self.assertEqual(
            fetch.parse_minirootfs_filename(yaml_text),
            "alpine-minirootfs-3.21.3-riscv64.tar.gz",
        )

    def test_parse_minirootfs_filename_raises_when_absent(self) -> None:
        with self.assertRaises(RuntimeError):
            fetch.parse_minirootfs_filename(
                "- flavor: alpine-standard\n  file: foo.iso\n"
            )


class TestEnvAndCommandBuilders(unittest.TestCase):
    """Verify OpenSBI resolution and prism-rv / QEMU command assembly."""

    def test_resolve_bios_prefers_explicit_then_env_then_linux_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            linux_dir = Path(td)
            local_bios = linux_dir / "fw_dynamic.bin"
            local_bios.write_bytes(b"bios")
            explicit = linux_dir / "custom.bin"

            self.assertEqual(env.resolve_bios(explicit, linux_dir), explicit)

            with mock.patch.dict(os.environ, {"OPENSBI_BIOS": "/env/bios.bin"}):
                self.assertEqual(
                    env.resolve_bios(None, linux_dir), Path("/env/bios.bin")
                )

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OPENSBI_BIOS", None)
                self.assertEqual(env.resolve_bios(None, linux_dir), local_bios)

    def test_build_prism_cmd_includes_all_flags(self) -> None:
        cmd = env.build_prism_cmd(
            prism_bin=Path("/bin/prism-rv"),
            bios=Path("/fw.bin"),
            kernel=Path("/Image"),
            initrd=Path("/initrd.gz"),
            smp=3,
            ram_mb=512,
            disk=Path("/disk.ext4"),
            net_mode="user",
            hostfwd=["tcp::8080-:80"],
            shares=["/src:src:ro"],
            console="uart",
            stats=True,
            no_reboot=True,
            gdb="1234",
            extra_args=["--exec", "ir-interp"],
        )
        self.assertEqual(cmd[0], "/bin/prism-rv")
        self.assertIn("--smp", cmd)
        self.assertEqual(cmd[cmd.index("--smp") + 1], "3")
        self.assertIn("--drive", cmd)
        self.assertIn("--net", cmd)
        self.assertIn("--hostfwd", cmd)
        self.assertIn("--share", cmd)
        self.assertIn("--console", cmd)
        self.assertIn("--stats", cmd)
        self.assertIn("--no-reboot", cmd)
        self.assertIn("--gdb", cmd)
        self.assertEqual(cmd[-2:], ["--exec", "ir-interp"])

    def test_build_qemu_cmd_formats_netdev_and_drive(self) -> None:
        cmd = env.build_qemu_cmd(
            bios=Path("/fw.bin"),
            kernel=Path("/Image"),
            initrd=Path("/initrd.gz"),
            smp=2,
            ram_mb=256,
            disk=Path("/disk.ext4"),
            enable_net=True,
            hostfwd=["tcp::8080-:80", "tcp::2222-:22"],
        )
        self.assertEqual(cmd[0], "qemu-system-riscv64")
        self.assertIn("file=/disk.ext4,format=raw,id=hd0,if=none", cmd)
        self.assertIn("user,id=net0,hostfwd=tcp::8080-:80,hostfwd=tcp::2222-:22", cmd)


class TestCliParsing(unittest.TestCase):
    """Verify subcommand CLI parsing across fetch, run, and bench."""

    def test_run_optional_gdb_rootfs_and_passthrough(self) -> None:
        parser = linux.build_parser()

        args = parser.parse_args(
            [
                "run",
                "--smp",
                "3",
                "--gdb",
                "--rootfs",
                "--share",
                "./src:src:ro",
                "--",
                "--exec",
                "ir-interp",
            ]
        )
        self.assertEqual(args.command, "run")
        self.assertEqual(args.smp, 3)
        self.assertEqual(args.gdb, "1234")
        self.assertEqual(args.rootfs, "")
        self.assertEqual(args.share, ["./src:src:ro"])
        self.assertEqual(args.extra_args, ["--", "--exec", "ir-interp"])

        args2 = parser.parse_args(["run", "--gdb", "9000", "--rootfs", "custom.ext4"])
        self.assertEqual(args2.gdb, "9000")
        self.assertEqual(args2.rootfs, "custom.ext4")

    def test_fetch_and_bench_subcommands(self) -> None:
        parser = linux.build_parser()

        f_args = parser.parse_args(
            ["fetch", "--rootfs", "--rootfs-mb", "512", "--force"]
        )
        self.assertEqual(f_args.command, "fetch")
        self.assertTrue(f_args.rootfs)
        self.assertEqual(f_args.rootfs_mb, 512)
        self.assertTrue(f_args.force)

        b_args = parser.parse_args(
            ["bench", "--runs", "5", "--only", "boot1,sha256", "--prism-only"]
        )
        self.assertEqual(b_args.command, "bench")
        self.assertEqual(b_args.runs, 5)
        self.assertEqual(b_args.only, "boot1,sha256")
        self.assertTrue(b_args.prism_only)


if __name__ == "__main__":
    unittest.main()
