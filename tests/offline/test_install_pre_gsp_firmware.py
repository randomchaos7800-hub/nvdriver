"""Exercise installer configuration and pre-GSP firmware staging in a private namespace."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKS = ("gv100.fw", "gm20x.fw", "gp100.fw", "gp10x.fw")
GP107 = ("gp107-acr.fw", "gp107-pmu.fw", "gp107-nvenc.fw")
ALL_FW = PACKS + GP107
FIRMWARE = Path("nvidia-rs/580.178.04")
STAGED = Path("target/firmware") / FIRMWARE
RM_OBJECT = Path("nvidia-580.178.04/nvidia/nv-kernel.o_binary")
# First candidate in install.sh. A partial --family all stops after gv100.fw.
SRV_OBJECT = Path("nvidia-srv-580.178.04/nvidia/nv-kernel.o_binary")
GP107_ASSETS = ("sw_nonctx.bin", "sw_ctx.bin", "sw_bundle_init.bin", "sw_method_init.bin")
# 10de:1c82 is the GTX 1050 Ti entry in abi/hardware/product-matrix.json and matches
# install.sh's GP107 device case.
GP107_DEVICE = "0x1c82"
HOOKS = r"""
make() { :; }
lsmod() { :; }
mokutil() { return 1; }
mountpoint() { return 1; }
systemctl() { return 1; }
modinfo() { echo fixture; }
sudo() {
    case "$1:${!#}" in
        install:/lib/firmware/*) "$@" ;;
        modprobe:*)
            if [ "$2" = nvidia_rs ]; then
                shift 2
                printf '%s\n' "$@" > /work/modprobe-args
            fi ;;
        tee:/etc/modprobe.d/nvdriver.conf) cat > /work/modprobe.conf ;;
        tee:/etc/modules-load.d/nvdriver.conf|tee:/etc/systemd/system/nvdriver-devnodes.service)
            cat >/dev/null ;;
        install:*|systemctl:*|depmod:*|bash:--bind) return 0 ;;
        *) echo "unexpected sudo command: $*" >&2; return 98 ;;
    esac
}
"""


class InstallPreGspFirmware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise unittest.SkipTest("requires bubblewrap")
        cls.sandbox = [
            bwrap, "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        ]
        probe = subprocess.run([*cls.sandbox, "/usr/bin/true"], capture_output=True, timeout=15)
        if probe.returncode:
            raise unittest.SkipTest("requires unprivileged user namespaces")

    def exercise(self, staged, extract="1", extra_objects=(), pci_gp107=False,
                 firmware_class_path=None, extra_files=None, kernel_config=None, **settings):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            shutil.copyfile(ROOT / "install.sh", work / "install.sh")
            (work / "hooks.sh").write_text(HOOKS)
            (work / "sys/module/nvidia_rs").mkdir(parents=True)
            (work / "sys/module/nvidia_rs/srcversion").write_text("fixture\n")
            (work / "firmware").mkdir()
            for rel in (RM_OBJECT, *extra_objects):
                obj = work / "src" / rel
                obj.parent.mkdir(parents=True, exist_ok=True)
                obj.touch()
            if pci_gp107:
                dev = work / "sys/bus/pci/devices/0000:01:00.0"
                dev.mkdir(parents=True)
                (dev / "vendor").write_text("0x10de\n")
                (dev / "device").write_text(GP107_DEVICE + "\n")
            if firmware_class_path is not None:
                path_file = work / "sys/module/firmware_class/parameters/path"
                path_file.parent.mkdir(parents=True, exist_ok=True)
                path_file.write_text(firmware_class_path)
            for rel, payload in (extra_files or {}).items():
                dest = work / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
            if staged:
                (work / STAGED).mkdir(parents=True, exist_ok=True)
            for name in staged:
                (work / STAGED / name).write_bytes(b"staged")
            (work / "tools").mkdir()
            (work / "tools/extract_gv100_firmware.py").write_text(f"""
from pathlib import Path
import sys

args = sys.argv[1:]
with Path("extract-args").open("a") as log:
    print(*args, file=log)

def flag(name):
    if name in args:
        return args[args.index(name) + 1]
    return None

rm = flag("--rm-object") or ""
family = flag("--family")
if family is None:
    for arg in args:
        if arg.startswith("--gp107-"):
            family = arg[2:]
stage = Path({str(STAGED)!r})
stage.mkdir(parents=True, exist_ok=True)
# The real extractor writes gv100.fw before the legacy packs. The srv object
# stops there, which is an interrupted --family all.
partial = "nvidia-srv-580.178.04" in rm
if family == "all":
    names = ("gv100.fw",) if partial else {ALL_FW!r}
elif family:
    names = (f"{{family}}.fw",)
else:
    names = ()
for name in names:
    (stage / name).write_bytes(b"extracted")
""")
            options = []
            for name, value in {"BIND_DEV_NODES": "0", "CONFIGURE_MODPROBE": "0", **settings}.items():
                if value is not None:
                    options.extend(["--setenv", name, value])
            mounts = []
            if kernel_config is not None:
                boot = work / "boot"
                boot.mkdir()
                krel = os.uname().release
                (boot / f"config-{krel}").write_text(kernel_config)
                mounts.extend([
                    "--ro-bind", str(boot), "/boot",
                    "--tmpfs", "/usr/lib/modules",
                ])
            proc = subprocess.run([
                *self.sandbox, "--dev", "/dev", "--ro-bind", str(work / "sys"), "/sys",
                "--ro-bind", str(work / "src"), "/usr/src",
                "--bind", str(work / "firmware"), "/usr/lib/firmware",
                *mounts,
                "--bind", str(work), "/work", "--chdir", "/work", "--clearenv",
                "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh",
                "--setenv", "BUILD_BRIDGES", "0", "--setenv", "CONFIGURE_UDEV", "0",
                "--setenv", "SKIP_VOLTA_FOREVER", "1", "--setenv", "EXTRACT_FIRMWARE", extract,
                *options,
                "/bin/bash", "/work/install.sh",
            ], capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            args = work / "extract-args"
            installed = {pack.name: pack.read_bytes()
                         for pack in (work / "firmware" / FIRMWARE).glob("*.fw")}
            config = work / "modprobe.conf"
            loaded = (work / "modprobe-args").read_text().splitlines()
            return (args.read_text().splitlines() if args.exists() else [], installed,
                    loaded, config.read_text() if config.exists() else None, proc.stderr)

    def test_extracts_when_any_pack_is_missing(self):
        for missing in PACKS:
            with self.subTest(missing=missing):
                staged = [name for name in (*PACKS, *GP107) if name != missing]
                args, installed, _, _, _ = self.exercise(staged)
                self.assertEqual(args, [f"--rm-object /usr/src/{RM_OBJECT} --family all"])
                self.assertEqual(installed, dict.fromkeys(ALL_FW, b"extracted"))

    def test_extracts_maxwell_and_pascal_when_only_volta_is_staged(self):
        args, installed, _, _, _ = self.exercise(["gv100.fw", *GP107])
        self.assertEqual(args, [f"--rm-object /usr/src/{RM_OBJECT} --family all"])
        self.assertEqual(installed, dict.fromkeys(ALL_FW, b"extracted"))

    def test_interrupted_family_all_retries_until_legacy_packs_exist(self):
        # srv writes gv100.fw and the separate GP107 flags then stops. The legacy
        # packs are still absent, so the next kernel object must be tried.
        args, installed, _, _, _ = self.exercise([], extra_objects=(SRV_OBJECT,))
        self.assertEqual(args, [
            f"--rm-object /usr/src/{SRV_OBJECT} --family all",
            f"--rm-object /usr/src/{SRV_OBJECT} --gp107-acr",
            f"--rm-object /usr/src/{SRV_OBJECT} --gp107-pmu",
            f"--rm-object /usr/src/{SRV_OBJECT} --gp107-nvenc",
            f"--rm-object /usr/src/{RM_OBJECT} --family all",
        ])
        self.assertEqual(installed, dict.fromkeys(ALL_FW, b"extracted"))

    def test_extracts_with_no_staging_directory(self):
        args, installed, _, _, _ = self.exercise([])
        self.assertEqual(args, [f"--rm-object /usr/src/{RM_OBJECT} --family all"])
        self.assertEqual(installed, dict.fromkeys(ALL_FW, b"extracted"))

    def test_skips_extraction_when_all_packs_are_staged(self):
        args, installed, _, _, _ = self.exercise(ALL_FW)
        self.assertEqual(args, [])
        self.assertEqual(installed, dict.fromkeys(ALL_FW, b"staged"))

    def test_extraction_opt_out_still_installs_staged_packs(self):
        args, installed, _, _, _ = self.exercise(["gv100.fw"], extract="0")
        self.assertEqual(args, [])
        self.assertEqual(installed, {"gv100.fw": b"staged"})

    def _gp107_graphics(self, names, kernel_config=None, firmware_class_path=None, under="custom-fw"):
        files = {f"{under}/nvidia/gp107/gr/{name}": b"list" for name in names}
        _, _, _, _, stderr = self.exercise(
            ALL_FW, pci_gp107=True, firmware_class_path=firmware_class_path,
            extra_files=files, kernel_config=kernel_config,
        )
        return stderr

    def test_gp107_graphics_firmware_uses_firmware_class_path(self):
        stderr = self._gp107_graphics(GP107_ASSETS, firmware_class_path="/work/custom-fw/\n")
        self.assertNotIn("GP107 CUDA needs", stderr)

    def test_gp107_firmware_class_path_accepts_configured_zstd(self):
        names = tuple(f"{asset}.zst" for asset in GP107_ASSETS)
        stderr = self._gp107_graphics(
            names, kernel_config="CONFIG_FW_LOADER_COMPRESS_ZSTD=y\n",
            firmware_class_path="/work/custom-fw\n",
        )
        self.assertNotIn("GP107 CUDA needs", stderr)

    def test_gp107_firmware_class_path_rejects_unsupported_xz(self):
        names = tuple(f"{asset}.xz" for asset in GP107_ASSETS)
        stderr = self._gp107_graphics(
            names, kernel_config="# CONFIG_FW_LOADER_COMPRESS_XZ is not set\n",
            firmware_class_path="/work/custom-fw\n",
        )
        self.assertIn("GP107 CUDA needs nvidia/gp107/gr/sw_nonctx.bin", stderr)

    def test_gp107_graphics_firmware_in_the_default_directory(self):
        stderr = self._gp107_graphics(GP107_ASSETS, under="firmware")
        self.assertNotIn("GP107 CUDA needs", stderr)

    def test_uvm_sysfs_compat_install_options(self):
        cases = (
            ("standalone defaults", None, None, {}, ["uvm_sysfs_compat=1"]),
            ("side by side", "0", "0", {}, []),
            ("without node binding", "0", "1", {}, []),
            ("without modprobe configuration", "1", "0", {}, []),
            ("keep stock loaded", "1", "1", {"UNLOAD_STOCK": "0"}, []),
            ("explicit override", "1", "1", {"MODPROBE_ARGS": "runtime_engines=1 uvm_sysfs_compat=0"},
             ["uvm_sysfs_compat=1", "uvm_sysfs_compat=0"]),
        )
        for name, bind_nodes, configure_modprobe, settings, expected in cases:
            with self.subTest(name=name):
                _, _, loaded, config, _ = self.exercise(
                    PACKS, BIND_DEV_NODES=bind_nodes, CONFIGURE_MODPROBE=configure_modprobe, **settings,
                )
                self.assertEqual([arg for arg in loaded if arg.startswith("uvm_sysfs_compat=")], expected)
                if configure_modprobe == "0":
                    self.assertIsNone(config)
                else:
                    self.assertIsNotNone(config)
                    directives = [line.split() for line in config.splitlines()]
                    saved = [words[2:] for words in directives if words[:2] == ["options", "nvidia_rs"]]
                    self.assertEqual(saved, [loaded])


if __name__ == "__main__":
    unittest.main()
