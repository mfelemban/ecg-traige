"""ECG-Image-Kit wrapper: renders PTB-XL records (WFDB) with a renderer that is never used for training,
giving the cross-renderer test set. Runs ECG-Image-Kit in its own Python environment (config render.eik.python).
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path


def render_ptbxl_records(eik_repo: Path, ptbxl_root: Path, filenames_hr: list[str], out_dir: Path,
                         python: str = "python", extra_args: str = "", seed: int = 2026, chunk: int = 200) -> dict:
    """filenames_hr: PTB-XL 'filename_hr' values (records500/xxxxx/NNNNN_hr). Returns {ecg_id: png path}."""
    gen = eik_repo / "codes" / "ecg-image-generator"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {}
    for i in range(0, len(filenames_hr), chunk):
        inp = out_dir / f"_in_{i // chunk:04d}"
        inp.mkdir(exist_ok=True)
        for fn in filenames_hr[i:i + chunk]:
            for ext in (".hea", ".dat"):
                src = (ptbxl_root / fn).with_suffix(ext)
                dst = inp / src.name
                if not dst.exists():
                    try:
                        os.symlink(src.resolve(), dst)
                    except OSError:
                        shutil.copy(src, dst)
        cmd = (f"{python} gen_ecg_images_from_data_batch.py -i {shlex.quote(str(inp))} -o {shlex.quote(str(out_dir))} "
               f"-se {seed + i} --num_columns 4 --full_mode II {extra_args}")
        print(f"[eik] chunk {i // chunk}: {cmd}")
        subprocess.run(cmd, shell=True, cwd=gen, check=True)
        shutil.rmtree(inp, ignore_errors=True)
    for png in out_dir.rglob("*.png"):
        stem = png.stem.split("_hr")[0]
        if stem.isdigit():
            done.setdefault(str(int(stem)), str(png))
    return done
