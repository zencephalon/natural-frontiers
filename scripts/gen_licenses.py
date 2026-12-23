"""Generate `THIRD_PARTY_LICENSES.txt` for Natural Frontiers distributions.

Combines geographic dataset attributions (NOAA ETOPO 2022, Natural Earth),
bundled SIL OFL font licenses, Phosphor Icons attribution, and every Rust crate
resolved by `cargo metadata --locked`.

Usage:
    python3 scripts/gen_licenses.py [--out THIRD_PARTY_LICENSES.txt]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_cargo_packages(manifest_path: pathlib.Path) -> list[dict]:
    res = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", str(manifest_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(res.stdout)
    pkgs = []
    for p in meta.get("packages", []):
        # Exclude the root workspace package itself.
        if p.get("source") is None:
            continue
        pkgs.append(
            {
                "name": p["name"],
                "version": p["version"],
                "license": p.get("license") or (f"See {p['license_file']}" if p.get("license_file") else "Unknown"),
                "repository": p.get("repository") or p.get("homepage") or "",
            }
        )
    pkgs.sort(key=lambda x: (x["name"].lower(), x["version"]))
    return pkgs


def generate_text(root: pathlib.Path) -> str:
    lines: list[str] = []
    lines.append("NATURAL FRONTIERS — THIRD-PARTY LICENSES & ATTRIBUTIONS")
    lines.append("=" * 60)
    lines.append("")
    lines.append("1. GEOGRAPHIC DATASETS")
    lines.append("-" * 60)
    lines.append("NOAA National Centers for Environmental Information (NCEI)")
    lines.append("  ETOPO 2022 60 Arc-Second Global Relief Model (Public Domain)")
    lines.append("  https://www.ncei.noaa.gov/products/etopo-global-relief-model")
    lines.append("")
    lines.append("Natural Earth")
    lines.append("  1:50m Physical & Cultural Vectors, Populated Places, and Shaded Relief")
    lines.append("  Public Domain — https://www.naturalearthdata.com/")
    lines.append("")
    lines.append("2. BUNDLED TYPEFACES & ICONS")
    lines.append("-" * 60)
    lines.append("Phosphor Icons (bundled via egui-phosphor) — MIT License")
    lines.append("  https://phosphoricons.com/")
    lines.append("")

    for font_name, rel in [
        ("Alegreya Sans (SIL Open Font License 1.1)", "assets/fonts/AlegreyaSans-OFL.txt"),
        ("Marcellus (SIL Open Font License 1.1)", "assets/fonts/Marcellus-OFL.txt"),
    ]:
        ofl_path = root / rel
        lines.append(font_name)
        lines.append("~" * len(font_name))
        if ofl_path.is_file():
            lines.append(ofl_path.read_text(encoding="utf-8").strip())
        else:
            lines.append(f"(License file missing at {rel})")
        lines.append("")

    lines.append("3. RUST CRATE DEPENDENCIES")
    lines.append("-" * 60)
    pkgs = load_cargo_packages(root / "Cargo.toml")
    for p in pkgs:
        repo = f" — {p['repository']}" if p["repository"] else ""
        lines.append(f"- {p['name']} {p['version']} ({p['license']}){repo}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate THIRD_PARTY_LICENSES.txt")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "THIRD_PARTY_LICENSES.txt")
    args = ap.parse_args()
    text = generate_text(ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text.encode('utf-8'))} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
