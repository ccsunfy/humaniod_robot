#!/usr/bin/env python3
"""Check the robot arm MJCF file."""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "robot_arm.xml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to the MJCF model file.",
    )
    return parser.parse_args()


def check_xml(path: Path) -> None:
    ET.parse(path)
    print(f"XML parse ok: {path}")


def check_mujoco_compile(path: Path) -> None:
    try:
        import mujoco
    except ModuleNotFoundError:
        print("MuJoCo Python package is not installed; skipped compile check.")
        print("Install with: python -m pip install -r requirements.txt")
        return

    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print("MuJoCo compile ok")
    print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}, ngeom={model.ngeom}")


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        return 1

    check_xml(model_path)
    check_mujoco_compile(model_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
