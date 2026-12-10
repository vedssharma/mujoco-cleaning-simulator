# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Procedural MuJoCo MjSpec builder for the messy kitchen cleanup scene."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Literal

import mujoco
import numpy as np

ASSETS_DIR = pathlib.Path(__file__).resolve().parent / 'assets'
PANDA_XML = ASSETS_DIR / 'franka_emika_panda' / 'panda.xml'

# Kitchen geometry constants (SI meters, +Z up, +X front, +Y left).
COUNTER_Z = 0.75
COUNTER_THICK = 0.04
COUNTER_X_MIN = -0.15
COUNTER_X_MAX = 0.85
COUNTER_Y_MIN = -0.85
COUNTER_Y_MAX = 0.85

# Recessed sink cutout in the right-hand (-Y) side of the countertop.
SINK_X_MIN = 0.18
SINK_X_MAX = 0.48
SINK_Y_MIN = -0.58
SINK_Y_MAX = -0.32
SINK_FLOOR_Z = 0.64
SINK_CENTER_XY = (0.33, -0.45)

# Countertop trash bin on the left-hand (+Y) side.
BIN_CENTER_XY = (0.32, 0.48)
BIN_HALF_INNER = 0.11  # 22 cm x 22 cm clear opening
BIN_WALL_THICK = 0.012
BIN_WALL_HEIGHT = 0.11

# Bamboo pantry tray at the back center (+X).
TRAY_CENTER_XY = (0.57, 0.00)
TRAY_HALF_X = 0.075
TRAY_HALF_Y = 0.16
TRAY_RIM_HEIGHT = 0.018
PANTRY_SLOTS_Y = (-0.10, 0.00, 0.10)

# Sponge resting ledge beside the sink / tray.
SPONGE_HOME_XY = (0.55, -0.25)
SPONGE_HALF_SIZE = (0.055, 0.023, 0.018)

# Spill patch & sweep lanes (moving -Y into the recessed sink at y = -0.32).
SWEEP_X_LANES = (0.26, 0.32, 0.38, 0.44)
SWEEP_Y_START = 0.03
SWEEP_Y_END = -0.37

ItemCategory = Literal['trash', 'dish', 'pantry']


@dataclasses.dataclass(frozen=True)
class KitchenItemSpec:
  """Metadata for a manipulable messy kitchen item."""

  name: str
  category: ItemCategory
  half_height: float
  grasp_width: float
  dest_xy: tuple[float, float]
  place_z: float
  is_mug: bool = False
  tipped_yaw: float | None = None


@dataclasses.dataclass(frozen=True)
class KitchenSceneInfo:
  """Scene layout metadata passed to the robot controller and evaluator."""

  items: tuple[KitchenItemSpec, ...]
  crumb_names: tuple[str, ...]
  sponge_name: str = 'kitchen_sponge'
  has_bin_lid: bool = True


def _add_box(
    parent: mujoco.MjsBody,
    name: str,
    center: tuple[float, float, float],
    half_size: tuple[float, float, float],
    rgba: tuple[float, float, float, float] | None = None,
    material: str | None = None,
    contype: int = 1,
    conaffinity: int = 1,
    mass: float | None = None,
    group: int = 0,
) -> mujoco.MjsGeom:
  """Adds a static or dynamic box geom with optional material/rgba."""
  kwargs: dict[str, object] = {
      'name': name,
      'type': mujoco.mjtGeom.mjGEOM_BOX,
      'pos': list(center),
      'size': list(half_size),
      'contype': contype,
      'conaffinity': conaffinity,
      'group': group,
  }
  if rgba is not None:
    kwargs['rgba'] = list(rgba)
  if material is not None:
    kwargs['material'] = material
  if mass is not None:
    kwargs['mass'] = mass
  return parent.add_geom(**kwargs)


def _add_slab_bounds(
    world: mujoco.MjsBody,
    name: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
    material: str | None = None,
    rgba: tuple[float, float, float, float] | None = None,
    contype: int = 1,
    conaffinity: int = 1,
) -> mujoco.MjsGeom:
  """Adds an axis-aligned box geom specified by min/max bounds."""
  cx = 0.5 * (x_min + x_max)
  cy = 0.5 * (y_min + y_max)
  cz = 0.5 * (z_min + z_max)
  hx = 0.5 * (x_max - x_min)
  hy = 0.5 * (y_max - y_min)
  hz = 0.5 * (z_max - z_min)
  return _add_box(
      world,
      name=name,
      center=(cx, cy, cz),
      half_size=(hx, hy, hz),
      rgba=rgba,
      material=material,
      contype=contype,
      conaffinity=conaffinity,
  )


def _build_kitchen_architecture(
    spec: mujoco.MjSpec, use_bin_lid: bool = True
) -> None:
  """Adds enclosed kitchen room, counter/sink, cabinets, shelf, window, bin, and tray."""
  world = spec.worldbody

  # Tiled kitchen floor.
  world.add_geom(
      name='kitchen_floor',
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      material='tile_floor',
  )

  z_top = COUNTER_Z
  z_bot = COUNTER_Z - COUNTER_THICK

  # Four non-overlapping countertop slabs around the recessed sink opening.
  _add_slab_bounds(
      world,
      'counter_left',
      COUNTER_X_MIN,
      COUNTER_X_MAX,
      SINK_Y_MAX,
      COUNTER_Y_MAX,
      z_bot,
      z_top,
      material='counter_stone',
  )
  _add_slab_bounds(
      world,
      'counter_right_edge',
      COUNTER_X_MIN,
      COUNTER_X_MAX,
      COUNTER_Y_MIN,
      SINK_Y_MIN,
      z_bot,
      z_top,
      material='counter_stone',
  )
  _add_slab_bounds(
      world,
      'counter_sink_front',
      COUNTER_X_MIN,
      SINK_X_MIN,
      SINK_Y_MIN,
      SINK_Y_MAX,
      z_bot,
      z_top,
      material='counter_stone',
  )
  _add_slab_bounds(
      world,
      'counter_sink_back',
      SINK_X_MAX,
      COUNTER_X_MAX,
      SINK_Y_MIN,
      SINK_Y_MAX,
      z_bot,
      z_top,
      material='counter_stone',
  )

  # Recessed stainless-steel sink basin underneath the cutout.
  sink_wall_t = 0.012
  _add_slab_bounds(
      world,
      'sink_bottom',
      SINK_X_MIN - sink_wall_t,
      SINK_X_MAX + sink_wall_t,
      SINK_Y_MIN - sink_wall_t,
      SINK_Y_MAX + sink_wall_t,
      SINK_FLOOR_Z - sink_wall_t,
      SINK_FLOOR_Z,
      material='stainless',
  )
  _add_slab_bounds(
      world,
      'sink_wall_front',
      SINK_X_MIN - sink_wall_t,
      SINK_X_MIN,
      SINK_Y_MIN - sink_wall_t,
      SINK_Y_MAX + sink_wall_t,
      SINK_FLOOR_Z,
      z_top - 0.001,
      material='stainless',
  )
  _add_slab_bounds(
      world,
      'sink_wall_back',
      SINK_X_MAX,
      SINK_X_MAX + sink_wall_t,
      SINK_Y_MIN - sink_wall_t,
      SINK_Y_MAX + sink_wall_t,
      SINK_FLOOR_Z,
      z_top - 0.001,
      material='stainless',
  )
  _add_slab_bounds(
      world,
      'sink_wall_right',
      SINK_X_MIN,
      SINK_X_MAX,
      SINK_Y_MIN - sink_wall_t,
      SINK_Y_MIN,
      SINK_FLOOR_Z,
      z_top - 0.001,
      material='stainless',
  )
  _add_slab_bounds(
      world,
      'sink_wall_left',
      SINK_X_MIN,
      SINK_X_MAX,
      SINK_Y_MAX,
      SINK_Y_MAX + sink_wall_t,
      SINK_FLOOR_Z,
      z_top - 0.001,
      material='stainless',
  )
  # Clean drop-in stainless steel rim around the sink cutout (prevents seam z-fighting).
  rim_w = 0.014
  rim_h = 0.003
  _add_slab_bounds(
      world,
      'sink_rim_front',
      SINK_X_MIN - rim_w,
      SINK_X_MIN,
      SINK_Y_MIN - rim_w,
      SINK_Y_MAX + rim_w,
      z_top,
      z_top + rim_h,
      material='stainless',
      contype=0,
      conaffinity=0,
  )
  _add_slab_bounds(
      world,
      'sink_rim_back',
      SINK_X_MAX,
      SINK_X_MAX + rim_w,
      SINK_Y_MIN - rim_w,
      SINK_Y_MAX + rim_w,
      z_top,
      z_top + rim_h,
      material='stainless',
      contype=0,
      conaffinity=0,
  )
  _add_slab_bounds(
      world,
      'sink_rim_right',
      SINK_X_MIN,
      SINK_X_MAX,
      SINK_Y_MIN - rim_w,
      SINK_Y_MIN,
      z_top,
      z_top + rim_h,
      material='stainless',
      contype=0,
      conaffinity=0,
  )
  _add_slab_bounds(
      world,
      'sink_rim_left',
      SINK_X_MIN,
      SINK_X_MAX,
      SINK_Y_MAX,
      SINK_Y_MAX + rim_w,
      z_top,
      z_top + rim_h,
      material='stainless',
      contype=0,
      conaffinity=0,
  )
  # Sink drain accent.
  world.add_geom(
      name='sink_drain',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[SINK_CENTER_XY[0], SINK_CENTER_XY[1], SINK_FLOOR_Z + 0.001],
      size=[0.035, 0.001],
      rgba=[0.18, 0.20, 0.22, 1.0],
      contype=0,
      conaffinity=0,
  )

  # Gooseneck kitchen faucet behind the sink (out of arm transit path).
  faucet_x = SINK_X_MAX + 0.08
  faucet_y = SINK_CENTER_XY[1]
  world.add_geom(
      name='faucet_base',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[faucet_x, faucet_y, z_top + 0.015],
      size=[0.024, 0.015],
      material='chrome',
  )
  world.add_geom(
      name='faucet_stem',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[faucet_x, faucet_y, z_top + 0.12],
      size=[0.011, 0.11],
      material='chrome',
  )
  world.add_geom(
      name='faucet_neck',
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[faucet_x, faucet_y, z_top + 0.23, faucet_x - 0.09, faucet_y, z_top + 0.23],
      size=[0.010],
      material='chrome',
  )
  world.add_geom(
      name='faucet_spout',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[faucet_x - 0.09, faucet_y, z_top + 0.20],
      size=[0.009, 0.03],
      material='chrome',
  )
  world.add_geom(
      name='faucet_lever',
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[faucet_x, faucet_y + 0.02, z_top + 0.06, faucet_x, faucet_y + 0.07, z_top + 0.09],
      size=[0.006],
      material='chrome',
  )

  # Lower kitchen cabinets under the countertop (clearing the sink basin).
  _add_slab_bounds(
      world,
      'cabinet_main',
      COUNTER_X_MIN + 0.04,
      COUNTER_X_MAX,
      SINK_Y_MAX + 0.02,
      COUNTER_Y_MAX - 0.02,
      0.0,
      z_bot,
      material='cabinet_wood',
  )
  _add_slab_bounds(
      world,
      'cabinet_under_sink',
      COUNTER_X_MIN + 0.04,
      COUNTER_X_MAX,
      COUNTER_Y_MIN + 0.02,
      SINK_Y_MIN + 0.30,
      0.0,
      SINK_FLOOR_Z - sink_wall_t,
      material='cabinet_wood',
  )
  # Cabinet door fronts & brushed handles facing the viewer (-X).
  for idx, yc in enumerate((-0.45, -0.05, 0.35, 0.65)):
    _add_box(
        world,
        f'cabinet_door_{idx}',
        center=(COUNTER_X_MIN + 0.035, yc, 0.31),
        half_size=(0.008, 0.16, 0.27),
        rgba=(0.24, 0.32, 0.38, 1.0),
        contype=0,
        conaffinity=0,
    )
    _add_box(
        world,
        f'cabinet_handle_{idx}',
        center=(COUNTER_X_MIN + 0.018, yc, 0.45),
        half_size=(0.006, 0.065, 0.008),
        material='chrome',
        contype=0,
        conaffinity=0,
    )

  # Tiled backsplash, kitchen walls, framed window, & upper shelf (+X).
  _add_slab_bounds(
      world,
      'backsplash_wall',
      COUNTER_X_MAX,
      COUNTER_X_MAX + 0.05,
      -1.65,
      1.65,
      0.0,
      2.35,
      material='backsplash',
  )
  _add_slab_bounds(
      world,
      'room_wall_right',
      -1.35,
      COUNTER_X_MAX + 0.05,
      -1.70,
      -1.65,
      0.0,
      2.35,
      rgba=(0.91, 0.89, 0.85, 1.0),
      contype=0,
      conaffinity=0,
  )
  _add_slab_bounds(
      world,
      'room_wall_left',
      -1.35,
      COUNTER_X_MAX + 0.05,
      1.65,
      1.70,
      0.0,
      2.35,
      rgba=(0.91, 0.89, 0.85, 1.0),
      contype=0,
      conaffinity=0,
  )
  # Framed kitchen window above the sink.
  win_x = COUNTER_X_MAX - 0.005
  win_y0, win_y1 = -0.74, -0.16
  win_z0, win_z1 = 1.18, 1.88
  _add_slab_bounds(
      world,
      'window_glass',
      win_x - 0.006,
      win_x,
      win_y0 + 0.03,
      win_y1 - 0.03,
      win_z0 + 0.03,
      win_z1 - 0.03,
      rgba=(0.68, 0.84, 0.96, 1.0),
      contype=0,
      conaffinity=0,
  )
  for fname, bounds in (
      ('window_frame_bot', (win_y0, win_y1, win_z0, win_z0 + 0.03)),
      ('window_frame_top', (win_y0, win_y1, win_z1 - 0.03, win_z1)),
      ('window_frame_l', (win_y1 - 0.03, win_y1, win_z0, win_z1)),
      ('window_frame_r', (win_y0, win_y0 + 0.03, win_z0, win_z1)),
      ('window_mullion_v', (0.5 * (win_y0 + win_y1) - 0.012, 0.5 * (win_y0 + win_y1) + 0.012, win_z0, win_z1)),
      ('window_mullion_h', (win_y0, win_y1, 0.5 * (win_z0 + win_z1) - 0.012, 0.5 * (win_z0 + win_z1) + 0.012)),
  ):
    _add_slab_bounds(
        world,
        fname,
        win_x - 0.015,
        win_x,
        bounds[0],
        bounds[1],
        bounds[2],
        bounds[3],
        material='bamboo',
        contype=0,
        conaffinity=0,
    )

  # Upper kitchen shelf (placed to the left of the window).
  _add_slab_bounds(
      world,
      'upper_shelf',
      COUNTER_X_MAX - 0.18,
      COUNTER_X_MAX,
      -0.02,
      0.78,
      1.32,
      1.35,
      material='bamboo',
  )
  # Decorative static canister props on upper shelf (well above robot).
  for i, (sy, sr, sh, srgba) in enumerate((
      (0.08, 0.045, 0.065, (0.85, 0.85, 0.82, 1.0)),
      (0.24, 0.040, 0.055, (0.72, 0.48, 0.35, 1.0)),
      (0.46, 0.050, 0.050, (0.32, 0.52, 0.48, 1.0)),
      (0.64, 0.038, 0.070, (0.86, 0.72, 0.45, 1.0)),
  )):
    world.add_geom(
        name=f'shelf_jar_{i}',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[COUNTER_X_MAX - 0.09, sy, 1.35 + sh],
        size=[sr, sh],
        rgba=list(srgba),
        contype=0,
        conaffinity=0,
    )

  # Decorative static side props outside Panda reach: cutting board + drying mat.
  _add_box(
      world,
      'cutting_board',
      center=(0.35, 0.74, z_top + 0.008),
      half_size=(0.14, 0.09, 0.008),
      material='bamboo',
      contype=0,
      conaffinity=0,
  )
  _add_box(
      world,
      'knife_block',
      center=(0.64, 0.72, z_top + 0.075),
      half_size=(0.055, 0.05, 0.075),
      rgba=(0.36, 0.24, 0.15, 1.0),
      contype=0,
      conaffinity=0,
  )
  _add_box(
      world,
      'drying_mat',
      center=(0.36, -0.73, z_top + 0.003),
      half_size=(0.17, 0.09, 0.003),
      rgba=(0.36, 0.42, 0.46, 1.0),
      contype=0,
      conaffinity=0,
  )

  # Countertop trash bin at BIN_CENTER_XY (with optional articulated hinged lid).
  bx, by = BIN_CENTER_XY
  bi = BIN_HALF_INNER
  wt = BIN_WALL_THICK
  bh = BIN_WALL_HEIGHT
  bin_floor_z = z_top + 0.004
  _add_box(
      world,
      'trash_bin_bottom',
      center=(bx, by, bin_floor_z),
      half_size=(bi + wt, bi + wt, 0.004),
      material='trash_bin',
  )
  _add_box(
      world,
      'trash_bin_wall_front',
      center=(bx - bi - wt * 0.5, by, z_top + 0.5 * bh),
      half_size=(wt * 0.5, bi + wt, 0.5 * bh),
      material='trash_bin',
  )
  _add_box(
      world,
      'trash_bin_wall_back',
      center=(bx + bi + wt * 0.5, by, z_top + 0.5 * bh),
      half_size=(wt * 0.5, bi + wt, 0.5 * bh),
      material='trash_bin',
  )
  _add_box(
      world,
      'trash_bin_wall_left',
      center=(bx, by + bi + wt * 0.5, z_top + 0.5 * bh),
      half_size=(bi, wt * 0.5, 0.5 * bh),
      material='trash_bin',
  )
  _add_box(
      world,
      'trash_bin_wall_right',
      center=(bx, by - bi - wt * 0.5, z_top + 0.5 * bh),
      half_size=(bi, wt * 0.5, 0.5 * bh),
      material='trash_bin',
  )
  # Green recycle/trash badge stripe & metallic front foot pedal.
  _add_box(
      world,
      'trash_bin_badge',
      center=(bx - bi - wt - 0.001, by, z_top + bh * 0.65),
      half_size=(0.001, 0.05, 0.012),
      rgba=(0.24, 0.68, 0.42, 1.0),
      contype=0,
      conaffinity=0,
  )
  _add_box(
      world,
      'trash_bin_pedal',
      center=(bx - bi - wt - 0.008, by, z_top + 0.008),
      half_size=(0.010, 0.032, 0.005),
      material='chrome',
      contype=0,
      conaffinity=0,
  )
  if use_bin_lid:
    hinge_x = bx + bi + wt * 0.5
    lid_z = z_top + bh + 0.004
    lid_len = 2.0 * (bi + wt)
    lid_body = world.add_body(
        name='trash_bin_lid',
        pos=[hinge_x, by, lid_z],
    )
    lid_body.add_joint(
        name='trash_bin_lid_hinge',
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        range=[0.0, 2.02],
        damping=0.14,
        armature=0.005,
        frictionloss=0.015,
    )
    _add_box(
        lid_body,
        'trash_bin_lid_plate',
        center=(-0.5 * lid_len, 0.0, 0.004),
        half_size=(0.5 * lid_len, bi + wt, 0.004),
        rgba=(0.26, 0.28, 0.32, 1.0),
        mass=0.06,
    )
    # Protruding front pull-lip so Panda fingertips can lift the lid open cleanly.
    _add_box(
        lid_body,
        'trash_bin_lid_lip',
        center=(-lid_len - 0.014, 0.0, 0.004),
        half_size=(0.016, 0.045, 0.004),
        rgba=(0.24, 0.68, 0.42, 1.0),
        mass=0.005,
    )
    _add_box(
        lid_body,
        'trash_bin_lid_handle',
        center=(-0.5 * lid_len, 0.0, 0.011),
        half_size=(0.010, 0.040, 0.004),
        material='chrome',
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

  # Bamboo pantry organizer tray at TRAY_CENTER_XY.
  tx, ty = TRAY_CENTER_XY
  thx, thy = TRAY_HALF_X, TRAY_HALF_Y
  rim_t = 0.008
  _add_box(
      world,
      'pantry_tray_base',
      center=(tx, ty, z_top + 0.004),
      half_size=(thx, thy, 0.004),
      material='bamboo',
  )
  _add_box(
      world,
      'pantry_tray_front',
      center=(tx - thx + rim_t * 0.5, ty, z_top + 0.5 * TRAY_RIM_HEIGHT),
      half_size=(rim_t * 0.5, thy, 0.5 * TRAY_RIM_HEIGHT),
      material='bamboo',
  )
  _add_box(
      world,
      'pantry_tray_back',
      center=(tx + thx - rim_t * 0.5, ty, z_top + 0.5 * TRAY_RIM_HEIGHT),
      half_size=(rim_t * 0.5, thy, 0.5 * TRAY_RIM_HEIGHT),
      material='bamboo',
  )
  _add_box(
      world,
      'pantry_tray_left',
      center=(tx, ty + thy - rim_t * 0.5, z_top + 0.5 * TRAY_RIM_HEIGHT),
      half_size=(thx - rim_t, rim_t * 0.5, 0.5 * TRAY_RIM_HEIGHT),
      material='bamboo',
  )
  _add_box(
      world,
      'pantry_tray_right',
      center=(tx, ty - thy + rim_t * 0.5, z_top + 0.5 * TRAY_RIM_HEIGHT),
      half_size=(thx - rim_t, rim_t * 0.5, 0.5 * TRAY_RIM_HEIGHT),
      material='bamboo',
  )


def _attach_panda_arm(spec: mujoco.MjSpec) -> None:
  """Loads Franka Emika Panda from Menagerie, configures grasp site & friction, and attaches it."""
  panda_spec = mujoco.MjSpec.from_file(str(PANDA_XML))

  # Strip keyframes and any standalone lights so our kitchen scene stays clean.
  for key in list(panda_spec.keys):
    panda_spec.delete(key)
  for light in list(panda_spec.lights):
    panda_spec.delete(light)

  # Add grasp_site centered between the two fingertip pads and calibrated wrist camera.
  hand_body = panda_spec.body('hand')
  hand_body.add_site(
      name='grasp_site',
      pos=[0.0, 0.0, 0.1034],
      size=[0.006],
      rgba=[0.18, 0.85, 0.45, 0.4],
      group=4,
  )
  hand_body.add_camera(
      name='wrist_camera',
      pos=[0.045, 0.0, 0.035],
      xyaxes=[1, 0, 0, 0, -1, 0],
      fovy=58,
  )

  # Boost fingertip pad contact friction for crisp, slip-free grasping.
  for finger_name in ('left_finger', 'right_finger'):
    finger_body = panda_spec.body(finger_name)
    for geom in finger_body.geoms:
      cls_name = geom.classname.name if geom.classname is not None else ''
      if cls_name.startswith('fingertip_pad_collision'):
        geom.condim = 4
        geom.friction = [1.6, 0.03, 0.002]
        geom.solref = [0.005, 1.0]

  # Increase gripper tendon actuator stiffness 10x so normal force (~12 N/finger)
  # holds cans, mugs, bottles, and the sponge securely without slipping.
  grip_act = panda_spec.actuator('actuator8')
  grip_act.gainprm[0] = 0.04 * 1000.0 / 255.0
  grip_act.biasprm[1] = -1000.0
  grip_act.biasprm[2] = -40.0

  mount_frame = spec.worldbody.add_frame(
      name='panda_mount',
      pos=[0.0, 0.0, COUNTER_Z],
  )
  spec.attach(panda_spec, frame=mount_frame, prefix='panda_')


def _sample_mess_positions(
    rng: np.random.Generator, count: int, min_dist: float = 0.098
) -> list[tuple[float, float]]:
  """Rejection-samples well-spaced (x, y) spawn positions on the central countertop."""
  pts: list[tuple[float, float]] = []
  attempts = 0
  while len(pts) < count and attempts < 6000:
    attempts += 1
    x = float(rng.uniform(0.22, 0.44))
    y = float(rng.uniform(-0.21, 0.24))
    if all((x - px) ** 2 + (y - py) ** 2 >= min_dist**2 for px, py in pts):
      pts.append((x, y))
  # Deterministic fallback grid if tight seed ran out of attempts.
  if len(pts) < count:
    grid = [
        (0.22, -0.21),
        (0.33, -0.21),
        (0.44, -0.21),
        (0.22, -0.06),
        (0.33, -0.06),
        (0.44, -0.06),
        (0.22, 0.09),
        (0.33, 0.09),
        (0.44, 0.09),
        (0.22, 0.24),
        (0.33, 0.24),
        (0.44, 0.24),
    ]
    for min_g in (0.085, 0.070, 0.0):
      for gx, gy in grid:
        if len(pts) >= count:
          break
        if all((gx - px) ** 2 + (gy - py) ** 2 >= min_g**2 for px, py in pts):
          pts.append((gx, gy))
  assert len(pts) == count, f'Expected {count} spawn points, got {len(pts)}'
  return pts


def _yaw_to_quat(yaw_rad: float) -> list[float]:
  """Returns [w, x, y, z] quaternion for rotation around +Z."""
  return [float(np.cos(0.5 * yaw_rad)), 0.0, 0.0, float(np.sin(0.5 * yaw_rad))]


def _tipped_quat(yaw_rad: float) -> list[float]:
  """Returns [w, x, y, z] quaternion laying a +Z cylinder along yaw_rad in XY."""
  # First rotate +90 deg around Y (lays +Z onto +X), then rotate yaw around Z.
  cy, sy = np.cos(0.5 * yaw_rad), np.sin(0.5 * yaw_rad)
  c90 = np.cos(0.25 * np.pi)
  # q_z(yaw) * q_y(pi/2): q_y = (c90, 0, c90, 0)
  return [
      float(cy * c90),
      float(-sy * c90),
      float(cy * c90),
      float(sy * c90),
  ]


def _add_mess_items(
    spec: mujoco.MjSpec, seed: int, mess_level: int, use_bin_lid: bool = True
) -> KitchenSceneInfo:
  """Populates dynamic trash, dirty dishes, pantry items, sponge, and crumbs."""
  rng = np.random.default_rng(seed)
  world = spec.worldbody

  # Select subset of items by mess_level (1=Light: 5, 2=Moderate: 8, 3=Full: 10).
  active_defs: list[tuple[str, ItemCategory, bool]] = [
      ('soda_can_red', 'trash', mess_level >= 3),
      ('milk_carton', 'trash', False),
      ('coffee_mug', 'dish', False),
      ('soup_bowl', 'dish', False),
      ('condiment_ketchup', 'pantry', False),
  ]
  if mess_level >= 2:
    active_defs.extend([
        ('soda_can_blue', 'trash', False),
        ('dirty_cup', 'dish', False),
        ('condiment_mustard', 'pantry', False),
    ])
  if mess_level >= 3:
    active_defs.extend([
        ('crumpled_trash', 'trash', False),
        ('spice_jar', 'pantry', False),
    ])

  positions = _sample_mess_positions(rng, len(active_defs))
  item_specs: list[KitchenItemSpec] = []
  pantry_idx = 0

  for (name, category, allow_tipped), (px, py) in zip(active_defs, positions):
    yaw = float(rng.uniform(-np.pi, np.pi))
    tipped_yaw: float | None = None

    if name in ('soda_can_red', 'soda_can_blue'):
      r, hl = 0.024, 0.046
      is_tipped = bool(allow_tipped)
      if is_tipped:
        tipped_yaw = float(rng.uniform(-0.8, 0.8))
        pos = [px, py, COUNTER_Z + r + 0.002]
        quat = _tipped_quat(tipped_yaw)
      else:
        pos = [px, py, COUNTER_Z + hl + 0.002]
        quat = _yaw_to_quat(yaw)
      body = world.add_body(name=name, pos=pos, quat=quat)
      body.add_freejoint(name=f'{name}_free')
      body.add_geom(
          name=f'{name}_body',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[r, hl],
          rgba=[0.84, 0.16, 0.16, 1.0] if 'red' in name else [0.16, 0.42, 0.82, 1.0],
          mass=0.06,
          condim=6,
          friction=[0.9, 0.015, 0.005],
      )
      # Metallic rim caps (visual only).
      for sgn, rim_name in ((1.0, 'top'), (-1.0, 'bot')):
        body.add_geom(
            name=f'{name}_{rim_name}',
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, sgn * (hl - 0.002)],
            size=[r * 0.96, 0.003],
            material='stainless',
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
      item_specs.append(
          KitchenItemSpec(
              name=name,
              category=category,
              half_height=r if is_tipped else hl,
              grasp_width=2 * r,
              dest_xy=BIN_CENTER_XY,
              place_z=COUNTER_Z + 0.16,
              tipped_yaw=tipped_yaw,
          )
      )

    elif name == 'milk_carton':
      hs = (0.022, 0.022, 0.044)
      body = world.add_body(
          name=name,
          pos=[px, py, COUNTER_Z + hs[2] + 0.002],
          quat=_yaw_to_quat(yaw),
      )
      body.add_freejoint(name=f'{name}_free')
      body.add_geom(
          name=f'{name}_geom',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=list(hs),
          rgba=[0.95, 0.96, 0.98, 1.0],
          mass=0.05,
          condim=6,
          friction=[0.9, 0.015, 0.003],
      )
      body.add_geom(
          name=f'{name}_stripe',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0, 0, -0.006],
          size=[hs[0] + 0.0005, hs[1] + 0.0005, 0.016],
          rgba=[0.18, 0.48, 0.85, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      body.add_geom(
          name=f'{name}_cap',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, hs[2] + 0.003],
          size=[0.010, 0.003],
          rgba=[0.16, 0.44, 0.82, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      body.add_geom(
          name=f'{name}_gable_ridge',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.0, 0.0, hs[2] + 0.0015],
          size=[hs[0] * 0.96, 0.003, 0.002],
          rgba=[0.90, 0.92, 0.96, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      item_specs.append(
          KitchenItemSpec(
              name=name,
              category=category,
              half_height=hs[2],
              grasp_width=2 * hs[0],
              dest_xy=BIN_CENTER_XY,
              place_z=COUNTER_Z + 0.16,
          )
      )

    elif name == 'crumpled_trash':
      sz = (0.024, 0.021, 0.019)
      body = world.add_body(
          name=name,
          pos=[px, py, COUNTER_Z + sz[2] + 0.002],
          quat=_yaw_to_quat(yaw),
      )
      body.add_freejoint(name=f'{name}_free')
      body.add_geom(
          name=f'{name}_geom',
          type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
          size=list(sz),
          rgba=[0.74, 0.62, 0.44, 1.0],
          mass=0.025,
          condim=6,
          friction=[1.0, 0.02, 0.008],
      )
      item_specs.append(
          KitchenItemSpec(
              name=name,
              category=category,
              half_height=sz[2],
              grasp_width=2 * sz[1],
              dest_xy=BIN_CENTER_XY,
              place_z=COUNTER_Z + 0.16,
          )
      )

    elif name == 'coffee_mug':
      r, hl = 0.026, 0.040
      body = world.add_body(
          name=name,
          pos=[px, py, COUNTER_Z + hl + 0.002],
          quat=_yaw_to_quat(yaw),
      )
      body.add_freejoint(name=f'{name}_free')
      body.add_geom(
          name=f'{name}_cup',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[r, hl],
          rgba=[0.76, 0.36, 0.24, 1.0],
          mass=0.13,
          condim=6,
          friction=[0.95, 0.02, 0.003],
      )
      # Visual coffee stain on top & compact side handle along local +X.
      body.add_geom(
          name=f'{name}_coffee',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, hl - 0.002],
          size=[r * 0.82, 0.003],
          rgba=[0.20, 0.11, 0.06, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      body.add_geom(
          name=f'{name}_handle_outer',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[r + 0.009, 0.0, 0.0],
          size=[0.003, 0.0045, 0.019],
          rgba=[0.76, 0.36, 0.24, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      body.add_geom(
          name=f'{name}_handle_top',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[r + 0.004, 0.0, 0.016],
          size=[0.006, 0.0045, 0.003],
          rgba=[0.76, 0.36, 0.24, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      body.add_geom(
          name=f'{name}_handle_bot',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[r + 0.004, 0.0, -0.016],
          size=[0.006, 0.0045, 0.003],
          rgba=[0.76, 0.36, 0.24, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      item_specs.append(
          KitchenItemSpec(
              name=name,
              category=category,
              half_height=hl,
              grasp_width=2 * r,
              dest_xy=SINK_CENTER_XY,
              place_z=SINK_FLOOR_Z + hl + 0.03,
              is_mug=True,
          )
      )

    elif name == 'dirty_cup':
      r, hl = 0.024, 0.044
      body = world.add_body(
          name=name,
          pos=[px, py, COUNTER_Z + hl + 0.002],
          quat=_yaw_to_quat(yaw),
      )
      body.add_freejoint(name=f'{name}_free')
      body.add_geom(
          name=f'{name}_geom',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[r, hl],
          rgba=[0.24, 0.64, 0.66, 0.92],
          mass=0.10,
          condim=6,
          friction=[0.9, 0.015, 0.003],
      )
      body.add_geom(
          name=f'{name}_liquid',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, -hl * 0.35],
          size=[r * 0.88, hl * 0.45],
          rgba=[0.42, 0.24, 0.10, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      item_specs.append(
          KitchenItemSpec(
              name=name,
              category=category,
              half_height=hl,
              grasp_width=2 * r,
              dest_xy=(SINK_CENTER_XY[0] - 0.06, SINK_CENTER_XY[1] + 0.05),
              place_z=SINK_FLOOR_Z + hl + 0.03,
          )
      )

    elif name == 'soup_bowl':
      r, hl = 0.027, 0.022
      body = world.add_body(
          name=name,
          pos=[px, py, COUNTER_Z + hl + 0.002],
          quat=_yaw_to_quat(yaw),
      )
      body.add_freejoint(name=f'{name}_free')
      body.add_geom(
          name=f'{name}_geom',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[r, hl],
          rgba=[0.93, 0.91, 0.86, 1.0],
          mass=0.11,
          condim=6,
          friction=[0.95, 0.02, 0.003],
      )
      body.add_geom(
          name=f'{name}_residue',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, hl - 0.001],
          size=[r * 0.78, 0.002],
          rgba=[0.56, 0.26, 0.14, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      item_specs.append(
          KitchenItemSpec(
              name=name,
              category=category,
              half_height=hl,
              grasp_width=2 * r,
              dest_xy=(SINK_CENTER_XY[0] + 0.06, SINK_CENTER_XY[1] - 0.05),
              place_z=SINK_FLOOR_Z + hl + 0.03,
          )
      )

    elif name in ('condiment_ketchup', 'condiment_mustard', 'spice_jar'):
      if name == 'condiment_ketchup':
        r, hl, rgba = 0.022, 0.052, (0.80, 0.14, 0.12, 1.0)
        cap_rgba = (0.95, 0.95, 0.95, 1.0)
      elif name == 'condiment_mustard':
        r, hl, rgba = 0.021, 0.048, (0.92, 0.74, 0.12, 1.0)
        cap_rgba = (0.92, 0.74, 0.12, 1.0)
      else:
        r, hl, rgba = 0.020, 0.036, (0.58, 0.34, 0.14, 1.0)
        cap_rgba = (0.76, 0.60, 0.38, 1.0)

      slot_y = PANTRY_SLOTS_Y[pantry_idx % len(PANTRY_SLOTS_Y)]
      pantry_idx += 1

      body = world.add_body(
          name=name,
          pos=[px, py, COUNTER_Z + hl + 0.002],
          quat=_yaw_to_quat(yaw),
      )
      body.add_freejoint(name=f'{name}_free')
      body.add_geom(
          name=f'{name}_body',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[r, hl],
          rgba=list(rgba),
          mass=0.12,
          condim=6,
          friction=[0.95, 0.02, 0.003],
      )
      body.add_geom(
          name=f'{name}_cap',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, hl + 0.006],
          size=[r * 0.56, 0.006],
          rgba=list(cap_rgba),
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      body.add_geom(
          name=f'{name}_nozzle',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, hl + 0.014],
          size=[r * 0.24, 0.004],
          rgba=list(cap_rgba),
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      item_specs.append(
          KitchenItemSpec(
              name=name,
              category=category,
              half_height=hl,
              grasp_width=2 * r,
              dest_xy=(TRAY_CENTER_XY[0], slot_y),
              place_z=COUNTER_Z + 0.008 + hl + 0.012,
          )
      )

  # Kitchen sponge resting beside the sink.
  sx, sy = SPONGE_HOME_XY
  shx, shy, shz = SPONGE_HALF_SIZE
  sponge = world.add_body(
      name='kitchen_sponge',
      pos=[sx, sy, COUNTER_Z + shz + 0.002],
  )
  sponge.add_freejoint(name='kitchen_sponge_free')
  sponge.add_geom(
      name='kitchen_sponge_foam',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 0, -0.003],
      size=[shx, shy, shz - 0.003],
      rgba=[0.96, 0.84, 0.16, 1.0],
      mass=0.03,
      condim=6,
      friction=[1.1, 0.02, 0.003],
  )
  sponge.add_geom(
      name='kitchen_sponge_scrub',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 0, shz - 0.003],
      size=[shx, shy, 0.003],
      rgba=[0.16, 0.54, 0.28, 1.0],
      contype=0,
      conaffinity=0,
      mass=0.0,
  )

  # Crumbs scattered in the spill patch in front of the sink, clear of item footprints.
  num_crumbs = {1: 4, 2: 6, 3: 8}.get(mess_level, 6)
  crumb_names: list[str] = []
  crumb_pts: list[tuple[float, float]] = []
  for ci in range(num_crumbs):
    for _ in range(300):
      cx = float(rng.uniform(0.265, 0.425))
      cy = float(rng.uniform(-0.24, -0.03))
      clear_crumbs = all(
          (cx - ox) ** 2 + (cy - oy) ** 2 >= 0.032**2 for ox, oy in crumb_pts
      )
      clear_items = all(
          (cx - ix) ** 2 + (cy - iy) ** 2 >= 0.045**2 for ix, iy in positions
      )
      if clear_crumbs and clear_items:
        crumb_pts.append((cx, cy))
        break
    else:
      crumb_pts.append((0.27 + 0.022 * ci, -0.26))

    cx, cy = crumb_pts[-1]
    cname = f'crumb_{ci}'
    crumb_names.append(cname)
    crumb = world.add_body(name=cname, pos=[cx, cy, COUNTER_Z + 0.010])
    crumb.add_freejoint(name=f'{cname}_free')
    crumb.add_geom(
        name=f'{cname}_geom',
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.0085],
        rgba=[0.62, 0.42, 0.22, 1.0],
        mass=0.004,
        condim=6,
        friction=[0.5, 0.01, 0.003],
    )

  return KitchenSceneInfo(
      items=tuple(item_specs),
      crumb_names=tuple(crumb_names),
      has_bin_lid=use_bin_lid,
  )


def build_kitchen_spec(
    seed: int = 0, mess_level: int = 2, use_bin_lid: bool = True
) -> tuple[mujoco.MjSpec, KitchenSceneInfo]:
  """Builds the complete messy kitchen MjSpec and returns (spec, scene_info)."""
  spec = mujoco.MjSpec()
  spec.modelname = 'panda_kitchen_cleanup'
  spec.compiler.degree = False

  # Physics solver & integrator tuning.
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0
  spec.default.geom.solref = [0.006, 1.0]

  # Visual & lighting configuration.
  spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
  spec.visual.headlight.ambient = [0.26, 0.26, 0.26]
  spec.visual.headlight.specular = [0.10, 0.10, 0.10]
  spec.visual.rgba.haze = [0.16, 0.20, 0.24, 1.0]
  spec.visual.global_.azimuth = 145.0
  spec.visual.global_.elevation = -26.0
  spec.visual.global_.offwidth = 1280
  spec.visual.global_.offheight = 720
  spec.visual.map.znear = 0.05

  # Textures & materials.
  spec.add_texture(
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.24, 0.30, 0.36],
      rgb2=[0.11, 0.14, 0.18],
      width=256,
      height=1024,
  )
  spec.add_texture(
      name='tile_floor_tex',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.66, 0.64, 0.60],
      rgb2=[0.58, 0.57, 0.54],
      markrgb=[0.46, 0.46, 0.44],
      width=256,
      height=256,
  )
  tile_mat = spec.add_material(
      name='tile_floor', texrepeat=[8, 8], texuniform=True, reflectance=0.06
  )
  tile_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'tile_floor_tex'

  spec.add_texture(
      name='counter_tex',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=[0.70, 0.66, 0.60],
      rgb2=[0.66, 0.62, 0.56],
      width=256,
      height=256,
  )
  counter_mat = spec.add_material(
      name='counter_stone',
      texrepeat=[10, 10],
      texuniform=True,
      reflectance=0.05,
      specular=0.22,
      shininess=0.30,
  )
  counter_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'counter_tex'

  spec.add_texture(
      name='backsplash_tex',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.92, 0.94, 0.95],
      rgb2=[0.86, 0.90, 0.92],
      markrgb=[0.75, 0.78, 0.80],
      width=256,
      height=256,
  )
  bs_mat = spec.add_material(
      name='backsplash', texrepeat=[12, 8], texuniform=True, specular=0.3
  )
  bs_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'backsplash_tex'

  spec.add_material(
      name='stainless',
      rgba=[0.76, 0.79, 0.82, 1.0],
      metallic=0.85,
      roughness=0.28,
      specular=0.7,
  )
  spec.add_material(
      name='chrome',
      rgba=[0.88, 0.90, 0.92, 1.0],
      metallic=0.95,
      roughness=0.15,
      specular=0.9,
  )
  spec.add_material(
      name='cabinet_wood',
      rgba=[0.22, 0.29, 0.35, 1.0],
      specular=0.15,
      shininess=0.2,
  )
  spec.add_material(
      name='trash_bin',
      rgba=[0.20, 0.22, 0.25, 1.0],
      specular=0.15,
      shininess=0.2,
  )
  spec.add_material(
      name='bamboo',
      rgba=[0.78, 0.62, 0.40, 1.0],
      specular=0.15,
      shininess=0.25,
  )

  # Studio lighting.
  world = spec.worldbody
  world.add_light(
      name='overhead_main',
      pos=[-0.4, -0.2, 2.4],
      dir=[0.35, 0.12, -1.0],
      diffuse=[0.54, 0.52, 0.49],
      specular=[0.16, 0.16, 0.16],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )
  world.add_light(
      name='fill_light',
      pos=[0.3, 0.9, 1.9],
      dir=[-0.1, -0.4, -1.0],
      diffuse=[0.30, 0.32, 0.36],
      castshadow=False,
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )

  # Named inspection cameras.
  world.add_camera(
      name='overview',
      pos=[-1.15, -0.82, 1.72],
      xyaxes=[0.57, -0.82, 0.0, 0.38, 0.26, 0.89],
  )
  world.add_camera(
      name='side_view',
      pos=[0.35, -1.28, 1.25],
      xyaxes=[1.0, 0.0, 0.0, 0.0, 0.42, 0.91],
  )
  world.add_camera(
      name='top_down',
      pos=[0.35, 0.0, 1.95],
      xyaxes=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
  )
  world.add_camera(
      name='sink_view',
      pos=[-0.28, -0.82, 1.32],
      xyaxes=[0.52, -0.85, 0.0, 0.45, 0.27, 0.85],
  )

  # Attach Panda arm FIRST (hub body before freejoint clutter bodies).
  _attach_panda_arm(spec)
  _build_kitchen_architecture(spec, use_bin_lid=use_bin_lid)
  scene_info = _add_mess_items(
      spec, seed=seed, mess_level=mess_level, use_bin_lid=use_bin_lid
  )
  return spec, scene_info
