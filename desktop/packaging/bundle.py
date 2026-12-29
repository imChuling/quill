"""Assemble a standalone ARM64 app from a relocatable CPython and pinned installed wheels."""

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PYLIB = Path("lib/python3.10")
# Resource list is deliberately explicit. Never recursively include assets/ or checkpoints/.
SOURCE_PATTERNS = (
    "analysis/*.py",
    "synth/*.py",
    "runtime/*.py",
    "neural/*.py",
    "neural/hires_eq.json",
    "library.py",
    "snapshot.py",
    "quill_config.py",
    "config.yaml",
    "tools/extract_style.py",
    "ui/*.py",
    "ui/web/**/*",
    "desktop/*.py",
    "desktop/packaging/start.py",
    "LICENSE",
    "docs/third_party_licenses.md",
    "desktop/README.md",
    "assets/brand/quill_icon_1024.png",
    "assets/snapshots/synth_pad.npz",
)


def copy_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)


def copy_packages(site):
    for line in (HERE / "runtime-lock.txt").read_text().splitlines():
        name, version = line.split("==")
        dist = md.distribution(name)
        if dist.version != version or not dist.files:
            raise RuntimeError(f"{name}: expected installed wheel {version}, found {dist.version}")
        for relative in dist.files:
            path = Path(relative)
            if (
                ".." in path.parts
                or path.is_absolute()
                or "__pycache__" in path.parts
                or path.suffix == ".pyc"
                or path.name in {"direct_url.json", ".DS_Store", "TimGM6mb.sf2"}
            ):
                continue
            source = Path(dist.locate_file(relative))
            if not source.is_file():
                raise FileNotFoundError(source)
            copy_file(source, site / path)


def configure_peak_picker(site):
    """Do not persist librosa 0.11's peak-picking GUFunc across arm64 processes.

    A warm Numba cache has caused EXC_BAD_ACCESS in __peak_pick in the
    relocatable interpreter. Keep the implementation, signatures, compiled
    execution and other caches unchanged. Patch only the staged wheel copy.
    """
    target = site / "librosa/util/utils.py"
    src = target.read_text()
    needle = "nopython=True, cache=True)\ndef __peak_pick("
    if src.count(needle) != 1:
        raise RuntimeError("Recheck the peak picker cache policy for this librosa wheel")
    modified = src.replace(needle, needle.replace("cache=True", "cache=False"))
    target.write_text(modified + "\n# Quill arm64 build: __peak_pick disk cache disabled.\n")


def build(app, runtime):
    if sys.version_info[:2] != (3, 10) or platform.machine() != "arm64" or sys.platform != "darwin":
        raise SystemExit("Build with the ARM64 macOS Python 3.10 wheel environment.")
    if (runtime / "BUILD").read_text().strip() != "20260510":
        raise SystemExit("Provide python-build-standalone 3.10.20 build 20260510.")
    check = subprocess.check_output(
        [
            runtime / "bin/python3.10",
            "-I",
            "-c",
            "import platform;print(platform.python_version(),platform.machine())",
        ],
        text=True,
    )
    if check.strip() != "3.10.20 arm64":
        raise SystemExit(check)
    app.mkdir()  # require a fresh staging directory
    contents = app / "Contents"
    resources = contents / "Resources"
    embedded = resources / "python"
    code = resources / "quill"
    (contents / "MacOS").mkdir(parents=True)
    ignore = shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc", ".DS_Store")
    shutil.copytree(runtime / "lib", embedded / "lib", symlinks=True, ignore=ignore)
    # uv rewrites this install ID to its build machine path; make the shipped ID relocatable.
    libpython = embedded / "lib/libpython3.10.dylib"
    subprocess.run(
        ["install_name_tool", "-id", "@rpath/libpython3.10.dylib", str(libpython)], check=True
    )
    subprocess.run(["codesign", "--force", "--sign", "-", str(libpython)], check=True)
    copy_file(runtime / "bin/python3.10", embedded / "bin/python3.10")
    copy_file(runtime / "BUILD", embedded / "BUILD")
    site = embedded / PYLIB / "site-packages"
    # Use the runtime's accompanying wheel, not conda setuptools' source-tree egg metadata.
    for name in ("setuptools", "setuptools-82.0.1.dist-info", "_distutils_hack"):
        shutil.copytree(runtime / PYLIB / "site-packages" / name, site / name, ignore=ignore)
    copy_file(
        runtime / PYLIB / "site-packages/distutils-precedence.pth",
        site / "distutils-precedence.pth",
    )
    copy_packages(site)
    configure_peak_picker(site)

    sources = {}
    for pattern in SOURCE_PATTERNS:
        for src in sorted(ROOT.glob(pattern)):
            if src.is_file() and not src.name.startswith(".") and "__pycache__" not in src.parts:
                rel = src.relative_to(ROOT)
                copy_file(src, code / rel)
                sources[str(rel)] = hashlib.sha256(src.read_bytes()).hexdigest()
    copy_file(HERE / "runtime-lock.txt", resources / "runtime-lock.txt")
    copy_file(ROOT / "assets/brand/quill.icns", resources / "Quill.icns")
    (resources / "source-sha256.json").write_text(json.dumps(sources, indent=2, sort_keys=True))
    plist = dict(
        CFBundleName="Quill",
        CFBundleDisplayName="Quill",
        CFBundleExecutable="Quill",
        CFBundleIdentifier="com.imchuling.quill",
        CFBundlePackageType="APPL",
        CFBundleVersion="147",
        CFBundleShortVersionString="1.1.5",
        CFBundleIconFile="Quill.icns",
        LSMinimumSystemVersion="15.0",
        NSHighResolutionCapable=True,
        NSMicrophoneUsageDescription="Record an instrument for timbre and behavior capture.",
        CFBundleDocumentTypes=[
            dict(
                CFBundleTypeName=title,
                CFBundleTypeRole="Viewer",
                LSHandlerRank="Alternate",
                LSItemContentTypes=types,
                CFBundleTypeExtensions=extensions,
            )
            for title, types, extensions in (
                ("MIDI melody", ["public.midi-audio"], ["mid", "midi"]),
                (
                    "Audio recording",
                    [
                        "com.microsoft.waveform-audio",
                        "public.aiff-audio",
                        "public.aifc-audio",
                        "org.xiph.flac",
                    ],
                    ["wav", "aif", "aiff", "aifc", "flac"],
                ),
            )
        ],
    )
    (contents / "Info.plist").write_bytes(plistlib.dumps(plist))
    subprocess.run(
        [
            "xcrun",
            "clang",
            "-arch",
            "arm64",
            "-mmacosx-version-min=15.0",
            "-O2",
            str(HERE / "launch.c"),
            "-framework",
            "CoreFoundation",
            "-o",
            str(contents / "MacOS/Quill"),
        ],
        check=True,
    )
    subprocess.run(["codesign", "--force", "--sign", "-", str(app)], check=True)
    subprocess.run(["codesign", "--verify", "--strict", str(app)], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("app", type=Path)
    ap.add_argument("runtime", type=Path)
    args = ap.parse_args()
    build(args.app, args.runtime.resolve())
