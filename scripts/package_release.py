"""Assemble Steam-ready distribution bundles for Windows, macOS, and Linux.

Stages ONLY the lean runtime payload (~78 MB uncompressed):
  - executable (`natural-frontiers` / `natural-frontiers.exe`)
  - `data/{continuum.bin, visual_4k.bin, overlays.bin, places.bin}`
    (explicitly excludes `data/raw/` and unused `data/world.bin`)
  - `assets/music/{manifest.json, *.ogg}` (and `assets/sfx/` when present)
  - `THIRD_PARTY_LICENSES.txt`

On macOS, produces a proper `Natural Frontiers.app` bundle with `Info.plist`
and `AppIcon.icns` (built directly from `assets/icon.png`), with optional
Developer ID `codesign` and `xcrun notarytool` hooks for CI releases.

Usage:
    python3 scripts/package_release.py --platform macos --binary target/release/natural-frontiers --out-dir dist
"""

from __future__ import annotations

import argparse
import os
import pathlib
import plistlib
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP_NAME = "Natural Frontiers"
BIN_NAME = "natural-frontiers"
BUNDLE_ID = "com.naturalfrontiers.game"

REQUIRED_DATA = [
    "continuum.bin",
    "overlays.bin",
    "places.bin",
    "visual_4k.bin",
]
FORBIDDEN_DATA = {"world.bin", "raw"}


def read_cargo_version() -> str:
    for line in (ROOT / "Cargo.toml").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("version") and "=" in s:
            return s.split("=", 1)[1].strip().strip('"')
    return "0.1.0"


def build_icns_from_png(png_path: pathlib.Path, out_icns: pathlib.Path) -> None:
    """Wrap a 256x256 PNG as an `ic08` Apple Icon Image (valid on macOS 10.7+ without `iconutil`)."""
    png_bytes = png_path.read_bytes()
    # Chunk: 4-byte OSType + 4-byte big-endian chunk length (including 8-byte header) + payload
    chunk = b"ic08" + struct.pack(">I", 8 + len(png_bytes)) + png_bytes
    total_len = 8 + len(chunk)
    out_icns.write_bytes(b"icns" + struct.pack(">I", total_len) + chunk)


def copy_runtime_assets(data_dst: pathlib.Path, assets_dst: pathlib.Path, allow_no_4k: bool) -> None:
    data_src = ROOT / "data"
    data_dst.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_DATA:
        src = data_src / fname
        if not src.exists():
            if fname == "visual_4k.bin" and allow_no_4k:
                print(f"warning: skipping missing optional {fname}")
                continue
            raise FileNotFoundError(f"missing required baked data file: {src}")
        # Follow symlinks (worktrees symlink continuum.bin and visual_4k.bin).
        shutil.copy2(src.resolve(), data_dst / fname)

    for bad in FORBIDDEN_DATA:
        if (data_dst / bad).exists():
            raise RuntimeError(f"forbidden file leaked into staged data/: {bad}")

    music_src = ROOT / "assets" / "music"
    music_dst = assets_dst / "music"
    music_dst.mkdir(parents=True, exist_ok=True)
    manifest = music_src / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing music manifest: {manifest}")
    shutil.copy2(manifest, music_dst / "manifest.json")
    ogg_count = 0
    for f in sorted(music_src.glob("*.ogg")):
        shutil.copy2(f, music_dst / f.name)
        ogg_count += 1
    if ogg_count == 0:
        raise RuntimeError(f"no .ogg tracks found in {music_src}")

    sfx_src = ROOT / "assets" / "sfx"
    if sfx_src.is_dir():
        shutil.copytree(sfx_src, assets_dst / "sfx", dirs_exist_ok=True)


def write_licenses(dst_file: pathlib.Path) -> None:
    gen = ROOT / "scripts" / "gen_licenses.py"
    subprocess.run([sys.executable, str(gen), "--out", str(dst_file)], check=True)


def dir_size_bytes(path: pathlib.Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def zip_directory(src_dir: pathlib.Path, out_zip: pathlib.Path, root_name: str | None = None) -> None:
    if out_zip.exists():
        out_zip.unlink()
    base = root_name or src_dir.name
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_dir)
            arc = str(pathlib.Path(base) / rel)
            zi = zipfile.ZipInfo.from_file(p, arc)
            # Preserve executable permission bit for Unix unzip tools.
            zi.external_attr = (p.stat().st_mode & 0xFFFF) << 16
            with p.open("rb") as fh:
                zf.writestr(zi, fh.read(), compress_type=zipfile.ZIP_DEFLATED)


def package_windows(binary: pathlib.Path, out_dir: pathlib.Path, version: str, allow_no_4k: bool) -> pathlib.Path:
    stage = out_dir / f"{BIN_NAME}-{version}-windows-x86_64"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copy2(binary, stage / f"{BIN_NAME}.exe")
    copy_runtime_assets(stage / "data", stage / "assets", allow_no_4k)
    write_licenses(stage / "THIRD_PARTY_LICENSES.txt")
    archive = out_dir / f"{stage.name}.zip"
    zip_directory(stage, archive)
    return archive


def package_linux(binary: pathlib.Path, out_dir: pathlib.Path, version: str, allow_no_4k: bool) -> pathlib.Path:
    stage = out_dir / f"{BIN_NAME}-{version}-linux-x86_64"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    dst_bin = stage / BIN_NAME
    shutil.copy2(binary, dst_bin)
    os.chmod(dst_bin, 0o755)
    copy_runtime_assets(stage / "data", stage / "assets", allow_no_4k)
    write_licenses(stage / "THIRD_PARTY_LICENSES.txt")
    archive = out_dir / f"{stage.name}.tar.gz"
    if archive.exists():
        archive.unlink()
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(stage, arcname=stage.name)
    return archive


def package_macos(
    binary: pathlib.Path,
    out_dir: pathlib.Path,
    version: str,
    arch: str,
    allow_no_4k: bool,
    sign_identity: str | None,
    notarize: bool,
) -> pathlib.Path:
    stage_root = out_dir / f"{BIN_NAME}-{version}-macos-{arch}"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    app = stage_root / f"{APP_NAME}.app"
    macos_dir = app / "Contents" / "MacOS"
    res_dir = app / "Contents" / "Resources"
    macos_dir.mkdir(parents=True)
    res_dir.mkdir(parents=True)

    dst_bin = macos_dir / BIN_NAME
    shutil.copy2(binary, dst_bin)
    os.chmod(dst_bin, 0o755)
    copy_runtime_assets(res_dir / "data", res_dir / "assets", allow_no_4k)
    write_licenses(res_dir / "THIRD_PARTY_LICENSES.txt")

    icon_png = ROOT / "assets" / "icon.png"
    if icon_png.is_file():
        build_icns_from_png(icon_png, res_dir / "AppIcon.icns")

    plist = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": APP_NAME,
        "CFBundleExecutable": BIN_NAME,
        "CFBundleIconFile": "AppIcon",
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": APP_NAME,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSApplicationCategoryType": "public.app-category.strategy-games",
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        "NSSupportsAutomaticGraphicsSwitching": False,
    }
    with (app / "Contents" / "Info.plist").open("wb") as fh:
        plistlib.dump(plist, fh)

    if sign_identity:
        subprocess.run(
            [
                "codesign",
                "--force",
                "--deep",
                "--options",
                "runtime",
                "--timestamp",
                "--sign",
                sign_identity,
                str(app),
            ],
            check=True,
        )
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)

    archive = out_dir / f"{BIN_NAME}-{version}-macos-{arch}.zip"
    if archive.exists():
        archive.unlink()
    if shutil.which("ditto"):
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(app), str(archive)], check=True)
    else:
        zip_directory(app, archive, root_name=app.name)

    if notarize:
        if not sign_identity:
            raise RuntimeError("--notarize requires --sign-identity")
        apple_id = os.environ["APPLE_NOTARY_APPLE_ID"]
        team_id = os.environ["APPLE_NOTARY_TEAM_ID"]
        password = os.environ["APPLE_NOTARY_PASSWORD"]
        subprocess.run(
            [
                "xcrun",
                "notarytool",
                "submit",
                str(archive),
                "--apple-id",
                apple_id,
                "--team-id",
                team_id,
                "--password",
                password,
                "--wait",
            ],
            check=True,
        )
        subprocess.run(["xcrun", "stapler", "staple", str(app)], check=True)
        # Re-zip the stapled bundle so offline Gatekeeper checks pass immediately.
        archive.unlink()
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(app), str(archive)], check=True)

    return archive


def main() -> int:
    ap = argparse.ArgumentParser(description="Package Natural Frontiers release bundle")
    ap.add_argument("--platform", choices=["windows", "macos", "linux"], required=True)
    ap.add_argument("--binary", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "dist")
    ap.add_argument("--version", default=read_cargo_version())
    ap.add_argument("--arch", default="arm64", help="macOS arch label (arm64 or universal)")
    ap.add_argument("--allow-no-4k", action="store_true")
    ap.add_argument("--sign-identity", default=os.environ.get("APPLE_SIGNING_IDENTITY") or None)
    ap.add_argument("--notarize", action="store_true")
    args = ap.parse_args()

    if not args.binary.is_file():
        raise FileNotFoundError(f"release binary not found: {args.binary}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.platform == "windows":
        archive = package_windows(args.binary, args.out_dir, args.version, args.allow_no_4k)
        stage_dir = args.out_dir / f"{BIN_NAME}-{args.version}-windows-x86_64"
    elif args.platform == "linux":
        archive = package_linux(args.binary, args.out_dir, args.version, args.allow_no_4k)
        stage_dir = args.out_dir / f"{BIN_NAME}-{args.version}-linux-x86_64"
    else:
        archive = package_macos(
            args.binary,
            args.out_dir,
            args.version,
            args.arch,
            args.allow_no_4k,
            args.sign_identity,
            args.notarize,
        )
        stage_dir = args.out_dir / f"{BIN_NAME}-{args.version}-macos-{args.arch}"

    staged_mb = dir_size_bytes(stage_dir) / (1024 * 1024)
    arch_mb = archive.stat().st_size / (1024 * 1024)
    print(f"[ok] staged {stage_dir} ({staged_mb:.1f} MB) -> {archive} ({arch_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
