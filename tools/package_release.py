#!/usr/bin/env python3
"""
SLLM ("SLL1") RFSoC 4x2 Self-Contained Release Packager.

Bundles:
  - Vivado 2025.2 post-route bitstream & handoff (`sllm_rfsoc4x2.bit`, `sllm_rfsoc4x2.hwh`)
  - Deployment runtime (`deploy/sllm_driver.py`, `deploy/sllm_tui.py`, `deploy/sllm_plan.py`, `deploy/dcache_clean.c`, `deploy/spec_decode.py`, `deploy/serve_sllm.py`, `deploy/DEPLOY.md`)
  - Model converter (`tools/convert_sllm.py`)
  - Hardware DDR4 sweep & benchmark suite (`bench/ddr_bw_sweep.py`, `bench/run_sllm_bench.py`)
  - Design & Benchmark reports (`docs/DESIGN_REPORT.md`, `docs/BENCHMARK_REPORT.md`)
  - Exact SHA-256 `MANIFEST.sha256` with ZERO `__pycache__` pollution

Emits:
  - `build/sllm_rfsoc4x2_release.tar.gz` + `.sha256`
  - `build/sllm_rfsoc4x2_release.zip` + `.sha256`
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent.parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_release_files(allow_missing_bit: bool = False) -> List[Tuple[Path, str]]:
    art_dir = HERE / "build" / "vivado_bitstream" / "artifacts"
    items: List[Tuple[Path, str]] = []

    for fname in ("sllm_rfsoc4x2.bit", "sllm_rfsoc4x2.hwh"):
        fp = art_dir / fname
        if fp.exists():
            items.append((fp, fname))
        elif not allow_missing_bit:
            raise FileNotFoundError(f"Missing silicon artifact {fp}; close bitstream before packaging!")

    for rel in (
        "deploy/sllm_driver.py",
        "deploy/sllm_plan.py",
        "deploy/dcache_clean.c",
        "deploy/spec_decode.py",
        "deploy/serve_sllm.py",
        "deploy/DEPLOY.md",
        "tools/convert_sllm.py",
        "bench/ddr_bw_sweep.py",
        "bench/live_silicon_verify.py",
        "bench/run_sllm_bench.py",
        "DESIGN_REPORT.md",
        "BENCHMARK_REPORT.md",
    ):
        fp = HERE / rel
        if fp.exists():
            items.append((fp, rel))
        else:
            raise FileNotFoundError(f"Missing release file {fp}")

    return items


def build_release(out_dir: Path, allow_missing_bit: bool = False, verify: bool = True) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = collect_release_files(allow_missing_bit=allow_missing_bit)

    root_name = "sllm_rfsoc4x2_release"
    tgz_path = out_dir / f"{root_name}.tar.gz"
    zip_path = out_dir / f"{root_name}.zip"

    with tempfile.TemporaryDirectory(prefix="sllm_stage_") as td:
        stage = Path(td) / root_name
        stage.mkdir(parents=True)
        manifest_lines: List[str] = []

        for src, rel in items:
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            manifest_lines.append(f"{sha256_file(dst)}  {rel}")

        manifest_lines.sort(key=lambda l: l.split("  ", 1)[1])
        (stage / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n")

        # Verify zero __pycache__ / .pyc
        for bad in list(stage.rglob("__pycache__")) + list(stage.rglob("*.pyc")):
            raise RuntimeError(f"Staged cache artifact found: {bad}")

        with tarfile.open(tgz_path, "w:gz") as tf:
            tf.add(stage, arcname=root_name)

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=f"{root_name}/{p.relative_to(stage)}")

    for arc in (tgz_path, zip_path):
        digest = sha256_file(arc)
        (arc.with_suffix(arc.suffix + ".sha256")).write_text(f"{digest}  {arc.name}\n")

    if verify:
        with tempfile.TemporaryDirectory(prefix="sllm_verify_") as vd:
            vp = Path(vd)
            with tarfile.open(tgz_path, "r:gz") as tf:
                tf.extractall(vp)
            ex = vp / root_name
            for line in (ex / "MANIFEST.sha256").read_text().splitlines():
                want, rel = line.split("  ", 1)
                got = sha256_file(ex / rel)
                assert got == want, f"SHA-256 mismatch for {rel}: {got} != {want}"
            # Out-of-repo smoke tests!
            for script, flag in (
                ("tools/convert_sllm.py", "--self-test"),
                ("deploy/spec_decode.py", "--self-test"),
                ("deploy/serve_sllm.py", "--self-test"),
                ("bench/ddr_bw_sweep.py", "--dry-run"),
            ):
                subprocess.run(["python3", str(ex / script), flag], cwd=ex, check=True)

    print(f"PACKAGED & VERIFIED: {tgz_path} ({tgz_path.stat().st_size:,} B), {zip_path} ({zip_path.stat().st_size:,} B)")
    return tgz_path, zip_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Package SLLM RFSoC 4x2 release tarball & zip")
    ap.add_argument("--out-dir", type=Path, default=HERE / "build")
    ap.add_argument("--allow-missing-bit", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    build_release(args.out_dir, allow_missing_bit=args.allow_missing_bit, verify=not args.no_verify)


if __name__ == "__main__":
    main()
