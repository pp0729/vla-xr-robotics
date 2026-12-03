#!/usr/bin/env python3
"""Finite, offscreen closeups of the current simplified OmniPicker scene.

This is an inspection aid. It changes only the in-memory rendering colors and
joint positions; it does not step physics or write a model. Run a single copy
under the project's bounded test runner. The output directory must be new.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


POSES = (("open", -0.9), ("half", -0.5), ("closed", -0.1))
WIDTH, HEIGHT = 960, 720
SIDES = ("left", "right")


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _set_joint(model: mujoco.MjModel, data: mujoco.MjData, name: str, value: float) -> None:
    joint = model.joint(name)
    if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(f"Expected hinge joint: {name}")
    data.qpos[joint.qposadr[0]] = value


def _initial_data(model: mujoco.MjModel, config: dict) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    initial = config["initial_joint_positions_rad"]
    if len(initial) != 14:
        raise ValueError("Expected fourteen arm joints in initial_joint_positions_rad")
    for side, values in (("left", initial[:7]), ("right", initial[7:])):
        robot = config[f"{side}_robot_name"]
        for index, value in enumerate(values, start=1):
            _set_joint(model, data, f"{robot}_joint_{index}", value)
    free = model.joint("bottle_free")
    if free.type != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("bottle_free must be a free joint")
    qadr = free.qposadr[0]
    data.qpos[qadr:qadr + 7] = [*config["bottle_start_xyz_m"], 1, 0, 0, 0]
    return data


def _set_grippers(model: mujoco.MjModel, data: mujoco.MjData, narrow: float) -> None:
    for side in SIDES:
        _set_joint(model, data, f"{side}_omni_narrow_hinge", narrow)
        _set_joint(model, data, f"{side}_omni_wide_hinge", -narrow)
    mujoco.mj_forward(model, data)


def _color_inspection_geoms(model: mujoco.MjModel) -> None:
    """Color moving meshes in memory, leaving green visual pad twins green."""
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if "_omni_hand_narrow" in name and "_visual_" in name:
            model.geom_rgba[gid] = (0.28, 0.65, 1.0, 1.0)
        elif "_omni_hand_wide" in name and "_visual_" in name:
            model.geom_rgba[gid] = (1.0, 0.66, 0.20, 1.0)
        elif "_finger_pad_" in name and "_visual_" not in name:
            model.geom_rgba[gid] = (0.12, 0.80, 0.24, 1.0)
        elif "_omni_base_collision" in name:
            model.geom_rgba[gid] = (0.85, 0.22, 0.36, 0.75)


def _camera(model: mujoco.MjModel, data: mujoco.MjData, side: str,
            azimuth: float, elevation: float, distance: float) -> mujoco.MjvCamera:
    pad_ids = [model.geom(f"{side}_{kind}_finger_pad_1").id
               for kind in ("narrow", "wide")]
    pad_mid = np.mean(data.geom_xpos[pad_ids], axis=0)
    tcp = data.site(f"{side}_grasp_tcp").xpos
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = 0.7 * pad_mid + 0.3 * tcp
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def _render(renderer: mujoco.Renderer, data: mujoco.MjData,
            camera: mujoco.MjvCamera, collision_debug: bool) -> np.ndarray:
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[0 if collision_debug else 1] = 1
    if collision_debug:
        options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
        options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
    renderer.update_scene(data, camera=camera, scene_option=options)
    return renderer.render().copy()


def _annotate(rgb: np.ndarray, side: str, pose: str, angle: float,
              collision_debug: bool, contact_count: int) -> Image.Image:
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    regular, title = _font(17), _font(23)
    draw.rectangle((12, 12, WIDTH - 12, 122), fill=(15, 20, 26))
    kind = "COLLISION DEBUG" if collision_debug else pose.upper()
    draw.text((25, 19), f"{side.upper()} OmniPicker  |  {kind}  |  narrow={angle:+.2f} rad",
              font=title, fill="white")
    if collision_debug:
        lines = (
            "Red: base collision  |  Green: active finger contact pads  |  Gray: other collision geoms",
            f"MuJoCo contact points/forces shown if present; total scene contacts: {contact_count}",
            "Blue/amber moving-finger visuals hidden here; fixed loop visuals hidden in both views.",
        )
    else:
        lines = (
            "Blue: moving narrow main finger  |  Amber: moving wide main finger",
            "Green: active contact pad visual twins  |  Green site: TCP (gripper local +Z)",
            "Fixed loop links retain mass, but their misleading extra-finger meshes are hidden.",
        )
    for row, line in enumerate(lines):
        draw.text((25, 56 + 21 * row), line, font=regular, fill="white")
    return image


def render_closeups(root: Path, scene: Path, output: Path, side: str,
                    azimuth: float, elevation: float, distance: float) -> list[Path]:
    config = json.loads((root / "configs/ar5_pick.json").read_text())
    if not scene.is_file():
        raise FileNotFoundError(scene)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    model = mujoco.MjModel.from_xml_path(str(scene))
    # Renderer checks this in-memory framebuffer size; leave the scene XML intact.
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    data = _initial_data(model, config)
    _color_inspection_geoms(model)
    output.mkdir(parents=True)
    written: list[Path] = []
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    try:
        # A fixed camera from the half-closed pose makes the three images directly comparable.
        _set_grippers(model, data, -0.5)
        camera = _camera(model, data, side, azimuth, elevation, distance)
        for pose, angle in POSES:
            _set_grippers(model, data, angle)
            rgb = _render(renderer, data, camera, collision_debug=False)
            path = output / f"{side}_{pose}.png"
            _annotate(rgb, side, pose, angle, False, data.ncon).save(path)
            written.append(path)
        _set_grippers(model, data, -0.5)
        rgb = _render(renderer, data, camera, collision_debug=True)
        path = output / f"{side}_collision_debug.png"
        _annotate(rgb, side, "half", -0.5, True, data.ncon).save(path)
        written.append(path)
    finally:
        renderer.close()
    index = output / "INDEX.md"
    index.write_text(
        "# Simplified OmniPicker closeups\n\n"
        f"Rendered: {datetime.now().astimezone().isoformat()}\n\n"
        f"Scene: `{scene.resolve()}`\n\n"
        f"Config: `{(root / 'configs/ar5_pick.json').resolve()}`\n\n"
        f"Side: `{side}`. Images show open -0.9 rad, half -0.5 rad, and closed -0.1 rad "
        "for the narrow hinge; the wide hinge has the opposite angle. "
        "The three poses and debug view use the same camera.\n\n"
        "Blue and amber are the moving main finger mesh groups, recolored only in memory. "
        "Green visual pads coincide with active collision pads. The green site marks the "
        "grasp TCP. The fixed loop links and their inertias remain in the model, while "
        "their meshes are hidden in this simplified mechanism. "
        "The collision view shows group-0 collision geoms and any contact points/forces "
        "present in this static inspection pose; it does not force a grasp or step physics.\n\n"
        "These are diagnostic images of the simplified mechanism, not a reconstruction "
        "of the manufacturer's underactuated linkage.\n",
        encoding="utf-8",
    )
    written.append(index)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=root / "logs/ar5_pick_regression" /
                        f"omni_closeups_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--side", choices=SIDES, default="left")
    parser.add_argument("--camera-azimuth", type=float, default=145.0)
    parser.add_argument("--camera-elevation", type=float, default=-15.0)
    parser.add_argument("--camera-distance", type=float, default=0.27)
    args = parser.parse_args()
    scene = args.scene or args.root / "third_party/rokae_ar5_v2/derived/operator_pick_omni/scene.xml"
    if args.camera_distance <= 0:
        parser.error("--camera-distance must be positive")
    for path in render_closeups(args.root, scene, args.output_dir, args.side,
                                args.camera_azimuth, args.camera_elevation,
                                args.camera_distance):
        print(path.resolve())


if __name__ == "__main__":
    main()
