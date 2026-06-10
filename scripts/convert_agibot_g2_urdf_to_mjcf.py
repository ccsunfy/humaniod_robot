#!/usr/bin/env python3
"""Convert the downloaded AgiBot Genie G2 URDF to a mesh-free MJCF model.

The official URDF references FBX and STL assets. MuJoCo cannot load FBX
directly, and large Git LFS mesh downloads are brittle in headless setups.
This converter keeps the official kinematic tree and primitive collision
geometry, which is enough for robust MuJoCo visualization and joint inspection.
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = ROOT / "third_party" / "agibot_g2" / "urdf" / "G2.urdf"
DEFAULT_OUTPUT = ROOT / "models" / "agibot_g2_collision.xml"


def parse_xyz(value: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not value:
        return default
    parts = [float(item) for item in value.split()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 values, got {value!r}")
    return tuple(parts)


def fmt(values: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{value:.8g}" for value in values)


def positive_extent(values: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(max(abs(value), 1e-4) for value in values)


def add(parent: ET.Element, tag: str, **attrs: str) -> ET.Element:
    elem = ET.SubElement(parent, tag)
    for key, value in attrs.items():
        if value is not None:
            elem.set(key, value)
    return elem


def material_for(name: str) -> str:
    lower = name.lower()
    if "wheel" in lower:
        return "wheel"
    if "arm_" in lower or "wrist" in lower or "elbow" in lower:
        return "arm"
    if "joint" in lower or "head" in lower:
        return "joint"
    return "body"


def link_collisions(link: ET.Element) -> list[dict[str, str]]:
    geoms: list[dict[str, str]] = []
    link_name = link.attrib["name"]
    for idx, collision in enumerate(link.findall("collision")):
        origin = collision.find("origin")
        pos = parse_xyz(origin.attrib.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
        rpy = parse_xyz(origin.attrib.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
        geometry = collision.find("geometry")
        if geometry is None:
            continue

        box = geometry.find("box")
        cylinder = geometry.find("cylinder")
        sphere = geometry.find("sphere")
        if box is not None:
            size = tuple(float(item) * 0.5 for item in box.attrib["size"].split())
            geoms.append(
                {
                    "name": f"{link_name}_box_{idx}",
                    "type": "box",
                    "size": fmt(positive_extent(size)),
                    "pos": fmt(pos),
                    "euler": fmt(rpy),
                }
            )
        elif cylinder is not None:
            radius = max(float(cylinder.attrib["radius"]), 1e-4)
            half_length = max(float(cylinder.attrib["length"]) * 0.5, 1e-4)
            geoms.append(
                {
                    "name": f"{link_name}_cylinder_{idx}",
                    "type": "cylinder",
                    "size": fmt((radius, half_length)),
                    "pos": fmt(pos),
                    "euler": fmt(rpy),
                }
            )
        elif sphere is not None:
            radius = max(float(sphere.attrib["radius"]), 1e-4)
            geoms.append(
                {
                    "name": f"{link_name}_sphere_{idx}",
                    "type": "sphere",
                    "size": fmt((radius,)),
                    "pos": fmt(pos),
                    "euler": fmt(rpy),
                }
            )
    return geoms


def child_joint_offset(joint: ET.Element) -> tuple[float, float, float]:
    origin = joint.find("origin")
    return parse_xyz(origin.attrib.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))


def add_proxy_capsules(body: ET.Element, link_name: str, joints: list[ET.Element]) -> None:
    for idx, child_joint in enumerate(joints):
        offset = child_joint_offset(child_joint)
        length = math.sqrt(sum(value * value for value in offset))
        if length < 0.04:
            continue
        radius = min(max(length * 0.045, 0.012), 0.035)
        add(
            body,
            "geom",
            name=f"{link_name}_proxy_{idx}",
            type="capsule",
            fromto=f"0 0 0 {fmt(offset)}",
            size=f"{radius:.8g}",
            material=material_for(link_name),
            contype="0",
            conaffinity="0",
        )


def add_link_inertial(body: ET.Element, link: ET.Element) -> None:
    inertial = link.find("inertial")
    if inertial is None:
        add(body, "inertial", pos="0 0 0", mass="0.05", diaginertia="0.0005 0.0005 0.0005")
        return

    origin = inertial.find("origin")
    pos = parse_xyz(origin.attrib.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
    rpy = parse_xyz(origin.attrib.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
    mass_elem = inertial.find("mass")
    inertia_elem = inertial.find("inertia")
    mass = max(float(mass_elem.attrib.get("value", "0.05")) if mass_elem is not None else 0.05, 1e-4)
    if inertia_elem is not None:
        diaginertia = (
            max(float(inertia_elem.attrib.get("ixx", "0.0005")), 1e-8),
            max(float(inertia_elem.attrib.get("iyy", "0.0005")), 1e-8),
            max(float(inertia_elem.attrib.get("izz", "0.0005")), 1e-8),
        )
    else:
        diaginertia = (0.0005, 0.0005, 0.0005)
    add(body, "inertial", pos=fmt(pos), euler=fmt(rpy), mass=f"{mass:.8g}", diaginertia=fmt(diaginertia))


def joint_limit_attrs(joint: ET.Element) -> dict[str, str]:
    limit = joint.find("limit")
    joint_type = joint.attrib.get("type", "fixed")
    if limit is None or joint_type == "continuous":
        return {}
    lower = float(limit.attrib.get("lower", "-3.14159265"))
    upper = float(limit.attrib.get("upper", "3.14159265"))
    if math.isclose(lower, upper):
        lower -= 1e-3
        upper += 1e-3
    return {"range": fmt((lower, upper))}


def build_mjcf(urdf_root: ET.Element) -> ET.Element:
    links = {link.attrib["name"]: link for link in urdf_root.findall("link")}
    child_joints: dict[str, list[ET.Element]] = defaultdict(list)
    children = set()
    for joint in urdf_root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None:
            continue
        parent_name = parent.attrib["link"]
        child_name = child.attrib["link"]
        child_joints[parent_name].append(joint)
        children.add(child_name)

    base_candidates = sorted(set(links) - children)
    base_link = "base_link" if "base_link" in links else base_candidates[0]

    mujoco = ET.Element("mujoco", {"model": "agibot_genie_g2_collision"})
    add(mujoco, "compiler", angle="radian", autolimits="true")
    add(mujoco, "option", timestep="0.002", gravity="0 0 -9.81", integrator="RK4")
    visual = add(mujoco, "visual")
    add(visual, "global", offwidth="1280", offheight="900")
    add(visual, "headlight", diffuse="0.55 0.55 0.55", ambient="0.25 0.25 0.25", specular="0.2 0.2 0.2")
    add(visual, "quality", shadowsize="2048")

    asset = add(mujoco, "asset")
    add(asset, "texture", name="grid", type="2d", builtin="checker", rgb1="0.17 0.18 0.19", rgb2="0.24 0.25 0.26", width="512", height="512")
    add(asset, "material", name="floor", texture="grid", texrepeat="6 6", reflectance="0.15")
    add(asset, "material", name="body", rgba="0.78 0.81 0.84 1", specular="0.35", shininess="0.25")
    add(asset, "material", name="joint", rgba="0.12 0.30 0.52 1", specular="0.45", shininess="0.35")
    add(asset, "material", name="wheel", rgba="0.05 0.055 0.06 1", specular="0.2", shininess="0.15")
    add(asset, "material", name="arm", rgba="0.72 0.74 0.76 1", specular="0.35", shininess="0.25")

    default = add(mujoco, "default")
    add(default, "joint", damping="1.0", armature="0.02", limited="true")
    add(default, "geom", density="450", friction="0.8 0.005 0.0001", condim="3")

    world = add(mujoco, "worldbody")
    add(world, "light", name="key_light", pos="1.6 -1.8 3.0", dir="-0.4 0.45 -1", directional="true")
    add(world, "geom", name="floor", type="plane", size="4 4 0.05", material="floor")
    add(world, "camera", name="overview", pos="2.7 -3.1 1.8", xyaxes="0.754 0.657 0 -0.304 0.349 0.887")

    def add_link_body(parent_body: ET.Element, link_name: str, joint: ET.Element | None = None) -> None:
        if joint is None:
            body = add(parent_body, "body", name=link_name, pos="0 0 0")
        else:
            origin = joint.find("origin")
            pos = parse_xyz(origin.attrib.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
            rpy = parse_xyz(origin.attrib.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
            body = add(parent_body, "body", name=link_name, pos=fmt(pos), euler=fmt(rpy))
            joint_type = joint.attrib.get("type", "fixed")
            if joint_type in {"revolute", "continuous"}:
                axis_elem = joint.find("axis")
                axis = parse_xyz(axis_elem.attrib.get("xyz") if axis_elem is not None else None, (1.0, 0.0, 0.0))
                attrs = {
                    "name": joint.attrib["name"],
                    "type": "hinge",
                    "axis": fmt(axis),
                    "damping": "1.0",
                }
                attrs.update(joint_limit_attrs(joint))
                if "range" not in attrs:
                    attrs["range"] = "-3.14159265 3.14159265"
                add(body, "joint", **attrs)
            elif joint_type == "prismatic":
                axis_elem = joint.find("axis")
                axis = parse_xyz(axis_elem.attrib.get("xyz") if axis_elem is not None else None, (1.0, 0.0, 0.0))
                attrs = {
                    "name": joint.attrib["name"],
                    "type": "slide",
                    "axis": fmt(axis),
                    "damping": "1.0",
                }
                attrs.update(joint_limit_attrs(joint))
                add(body, "joint", **attrs)

        add_link_inertial(body, links[link_name])

        geoms = link_collisions(links[link_name])
        if not geoms:
            add(body, "site", name=f"{link_name}_frame", type="sphere", size="0.015", rgba="0.95 0.12 0.10 1")
        for geom in geoms:
            geom["material"] = material_for(link_name)
            add(body, "geom", **geom)

        outgoing_joints = child_joints.get(link_name, [])
        add_proxy_capsules(body, link_name, outgoing_joints)

        for child_joint in outgoing_joints:
            child_elem = child_joint.find("child")
            if child_elem is None:
                continue
            add_link_body(body, child_elem.attrib["link"], child_joint)

    add_link_body(world, base_link)

    actuator = add(mujoco, "actuator")
    for joint in urdf_root.findall("joint"):
        joint_type = joint.attrib.get("type", "fixed")
        if joint_type not in {"revolute", "continuous", "prismatic"}:
            continue
        limit = joint.find("limit")
        if limit is not None:
            lower = limit.attrib.get("lower", "-3.14159265")
            upper = limit.attrib.get("upper", "3.14159265")
        else:
            lower, upper = "-3.14159265", "3.14159265"
        if joint_type == "prismatic":
            kp = "120"
        else:
            kp = "45"
        add(
            actuator,
            "position",
            name=f"{joint.attrib['name']}_ctrl",
            joint=joint.attrib["name"],
            kp=kp,
            ctrlrange=f"{lower} {upper}",
        )

    return mujoco


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    urdf_path = args.urdf.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not urdf_path.exists():
        print(f"URDF not found: {urdf_path}", file=sys.stderr)
        return 1

    urdf = ET.parse(urdf_path).getroot()
    mjcf = build_mjcf(urdf)
    ET.indent(mjcf, space="  ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mjcf).write(output_path, encoding="utf-8", xml_declaration=True)
    print(f"Saved MJCF: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
