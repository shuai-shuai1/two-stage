from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


def _sort_key_num(path: Path) -> Tuple[int, str]:
    nums = re.findall(r"\d+", path.name)
    return (int(nums[-1]) if nums else -1, path.name)


def _collect_files(source_dir: Path) -> Tuple[List[Path], List[Path]]:
    train_files = sorted(source_dir.glob("*训练集.txt"), key=_sort_key_num)
    test_files = sorted(source_dir.glob("验证集*.txt"), key=_sort_key_num)
    if len(train_files) < 12:
        raise RuntimeError(f"expected at least 12 train txt files under {source_dir}, got {len(train_files)}")
    if len(test_files) < 1:
        raise RuntimeError(f"expected at least 1 test txt file under {source_dir}, got {len(test_files)}")
    return train_files[:12], test_files


def _remove_existing(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    if path.exists():
        raise RuntimeError(f"refuse to replace non-file target: {path}")


def _link_or_copy(src: Path, dst: Path, mode: str) -> str:
    if dst.exists() or dst.is_symlink():
        try:
            if dst.resolve() == src.resolve():
                return "kept"
        except OSError:
            pass
        _remove_existing(dst)

    if mode in {"auto", "symlink"}:
        try:
            os.symlink(src, dst)
            return "symlink"
        except OSError:
            if mode == "symlink":
                raise

    if mode in {"auto", "hardlink"}:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            if mode == "hardlink":
                raise

    shutil.copy2(src, dst)
    return "copy"


def _materialize_group(files: List[Path], out_dir: Path, mode: str) -> List[Dict[str, str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, str]] = []
    for src in files:
        dst = out_dir / src.name
        action = _link_or_copy(src=src, dst=dst, mode=mode)
        items.append(
            {
                "name": src.name,
                "source": str(src),
                "target": str(dst),
                "action": action,
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/test wrapper dirs for /tmp/dataset/leida")
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/dataset/leida"))
    parser.add_argument("--output-root", type=Path, default=Path("/tmp/dataset/leida_v1"))
    parser.add_argument("--link-mode", type=str, default="auto", choices=["auto", "symlink", "hardlink", "copy"])
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    output_root = args.output_root.resolve()
    train_dir = output_root / "train"
    test_dir = output_root / "test"

    if not source_dir.exists():
        raise FileNotFoundError(f"source dataset dir not found: {source_dir}")

    train_files, test_files = _collect_files(source_dir)
    train_items = _materialize_group(train_files, train_dir, args.link_mode)
    test_items = _materialize_group(test_files, test_dir, args.link_mode)

    manifest = {
        "source_dir": str(source_dir),
        "output_root": str(output_root),
        "link_mode": str(args.link_mode),
        "train_count": len(train_items),
        "test_count": len(test_items),
        "train_files": train_items,
        "test_files": test_items,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[prepare_openi_leida_dataset] source_dir={source_dir}")
    print(f"[prepare_openi_leida_dataset] output_root={output_root}")
    print(f"[prepare_openi_leida_dataset] train_count={len(train_items)} test_count={len(test_items)}")
    print(f"[prepare_openi_leida_dataset] manifest={output_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
