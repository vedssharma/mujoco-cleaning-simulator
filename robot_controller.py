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
"""DLS IK and contact-driven pick-place-wipe controller for Panda kitchen cleanup."""

from __future__ import annotations

import dataclasses
import json
import pathlib

import kitchen_scene
import mujoco
import numpy as np
import rl_wiper
import vision_perception

CHAMPION_PARAMS_PATH = (
    pathlib.Path(__file__).resolve().parent / 'checkpoints' / 'champion_params.json'
)


@dataclasses.dataclass(frozen=True)
class ControllerParams:
  """Tunable controller parameters optimized by the Gauntlet + RSI loop."""

  approach_speed: float = 0.30
  descend_speed: float = 0.22
  transit_speed: float = 0.42
  hover_clearance: float = 0.14
  grasp_hold_s: float = 0.48
  release_hold_s: float = 0.35
  ik_damping: float = 0.045
  pos_tol: float = 0.008
  max_joint_speed: float = 2.2
  wipe_mode: str = 'rl'
  wipe_timeout_s: float = 14.0
  retry_limit: int = 2

  def to_dict(self) -> dict[str, object]:
    return dataclasses.asdict(self)

  @classmethod
  def from_dict(cls, raw: dict[str, object]) -> 'ControllerParams':
    valid = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in valid})

  def save(self, path: pathlib.Path | str = CHAMPION_PARAMS_PATH) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
      json.dump(self.to_dict(), f, indent=2)

  @classmethod
  def load(cls, path: pathlib.Path | str = CHAMPION_PARAMS_PATH) -> 'ControllerParams':
    p = pathlib.Path(path)
    if not p.is_file():
      return cls()
    with open(p, 'r', encoding='utf-8') as f:
      return cls.from_dict(json.load(f))

ARM_JOINT_NAMES = tuple(f'panda_joint{i}' for i in range(1, 8))
ARM_ACTUATOR_NAMES = tuple(f'panda_actuator{i}' for i in range(1, 8))
GRIPPER_ACTUATOR_NAME = 'panda_actuator8'
GRASP_SITE_NAME = 'panda_grasp_site'

HOME_Q = np.array([0.0, -0.55, 0.0, -2.25, 0.0, 1.72, 0.785], dtype=np.float64)
GRIPPER_OPEN = 255.0
GRIPPER_CLOSED = 0.0

TRANSIT_Z = kitchen_scene.COUNTER_Z + 0.28  # 1.03 m, well clear of bin & faucet
CONTROL_DT = 0.02  # 50 Hz high-level control tick
MAX_JOINT_SPEED = 2.2  # rad/s per joint safety/smoothness clamp


@dataclasses.dataclass(frozen=True)
class ProgressReport:
  """Live physical completion summary derived from body positions."""

  trash_done: int
  trash_total: int
  dishes_done: int
  dishes_total: int
  pantry_done: int
  pantry_total: int
  crumbs_done: int
  crumbs_total: int
  progress: float


def _wrap_angle(angle: float) -> float:
  """Wraps angle into [-pi, pi]."""
  return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _wrap_gripper_yaw(angle: float) -> float:
  """Wraps symmetric parallel-jaw yaw into [-pi/2, pi/2] to keep wrist centered."""
  a = _wrap_angle(angle)
  if a > 0.5 * np.pi:
    a -= np.pi
  elif a < -0.5 * np.pi:
    a += np.pi
  return float(a)


def _desired_hand_rot(yaw_rad: float) -> np.ndarray:
  """Returns 3x3 world rotation for top-down grasp_site (Z down, Y = closing axis)."""
  cx, sx = np.cos(yaw_rad), np.sin(yaw_rad)
  x_axis = np.array([cx, sx, 0.0])
  z_axis = np.array([0.0, 0.0, -1.0])
  y_axis = np.cross(z_axis, x_axis)
  return np.column_stack((x_axis, y_axis, z_axis))


def _is_item_done(item: kitchen_scene.KitchenItemSpec, pos: np.ndarray) -> bool:
  """Checks physically whether an item has reached its target kitchen zone."""
  x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
  cz = kitchen_scene.COUNTER_Z
  if item.category == 'trash':
    bx, by = kitchen_scene.BIN_CENTER_XY
    return abs(x - bx) < 0.125 and abs(y - by) < 0.125 and z < cz + 0.22
  if item.category == 'dish':
    return (
        kitchen_scene.SINK_X_MIN - 0.02 < x < kitchen_scene.SINK_X_MAX + 0.02
        and kitchen_scene.SINK_Y_MIN - 0.02 < y < kitchen_scene.SINK_Y_MAX + 0.02
        and z < cz + 0.03
    )
  # pantry
  tx, ty = kitchen_scene.TRAY_CENTER_XY
  return (
      abs(x - tx) < kitchen_scene.TRAY_HALF_X + 0.025
      and abs(y - ty) < kitchen_scene.TRAY_HALF_Y + 0.025
      and z < cz + 0.12
  )


def _is_crumb_swept(pos: np.ndarray) -> bool:
  """Checks whether a crumb fell into the recessed sink or cleared the counter."""
  x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
  if z < kitchen_scene.COUNTER_Z - 0.015:
    return True
  return (
      kitchen_scene.SINK_X_MIN <= x <= kitchen_scene.SINK_X_MAX
      and kitchen_scene.SINK_Y_MIN <= y <= kitchen_scene.SINK_Y_MAX
      and z < kitchen_scene.COUNTER_Z + 0.01
  )


class KitchenCleaningController:
  """Autonomous pick-place-wipe controller running on the MuJoCo sim thread."""

  def __init__(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      scene_info: kitchen_scene.KitchenSceneInfo,
      params: ControllerParams | None = None,
      perception_mode: str = 'privileged',
      localizer: vision_perception.VisionLocalizer | None = None,
  ) -> None:
    self.model = model
    self.scene_info = scene_info
    self.params = params if params is not None else ControllerParams.load()
    self.perception_mode = perception_mode
    self._localizer = localizer
    self._ik_data = mujoco.MjData(model)

    # Cache indices once using named MuJoCo accessors.
    self._site_id = model.site(GRASP_SITE_NAME).id
    self._arm_qpos_adr = np.array(
        [model.joint(n).qposadr[0] for n in ARM_JOINT_NAMES], dtype=int
    )
    self._arm_dof_adr = np.array(
        [model.joint(n).dofadr[0] for n in ARM_JOINT_NAMES], dtype=int
    )
    self._q_min = np.array(
        [model.joint(n).range[0] for n in ARM_JOINT_NAMES], dtype=np.float64
    )
    self._q_max = np.array(
        [model.joint(n).range[1] for n in ARM_JOINT_NAMES], dtype=np.float64
    )
    self._arm_act_id = np.array(
        [model.actuator(n).id for n in ARM_ACTUATOR_NAMES], dtype=int
    )
    self._grip_act_id = model.actuator(GRIPPER_ACTUATOR_NAME).id

    self._jacp = np.zeros((3, model.nv), dtype=np.float64)
    self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    # Order items: trash -> dishes -> pantry.
    cat_order = {'trash': 0, 'dish': 1, 'pantry': 2}
    self._queue = sorted(
        scene_info.items, key=lambda it: cat_order.get(it.category, 9)
    )
    self._item_idx = 0
    self._retries = 0
    self.total_retries = 0
    self._skipped: set[str] = set()

    # High-level state machine.
    self.phase = 'IDLE'
    self.target_item = ''
    self.status_text = 'Starting kitchen cleanup'
    self.completed_at: float | None = None
    self.speed_scale = 1.0

    # Cartesian trajectory interpolation state.
    self._seg_t = 0.0
    self._seg_dur = 0.5
    self._is_wait = False
    self._start_pos = np.zeros(3, dtype=np.float64)
    self._goal_pos = np.zeros(3, dtype=np.float64)
    self._start_yaw = 0.0
    self._goal_yaw = 0.0
    self._gripper_cmd = GRIPPER_OPEN
    self._target_q = self._read_arm_q(data)
    self._last_ctrl_time = -1.0

    # Wipe sub-step tracking.
    self._wipe_waypoints: list[tuple[np.ndarray, float, float, str]] = []
    self._wipe_step_idx = 0
    self._sponge_picked = False

    # RL crumb-wiping policy state.
    self.wipe_mode = self.params.wipe_mode
    self.wipe_timeout_s = self.params.wipe_timeout_s
    self._rl_policy: rl_wiper.NumpyWiperPolicy | None = (
        rl_wiper.NumpyWiperPolicy()
        if rl_wiper.POLICY_NPZ_PATH.is_file()
        else None
    )
    self._rl_x = 0.35
    self._rl_y = 0.02
    self._rl_z = rl_wiper.WIPE_Z
    self._rl_prev_x = 0.35
    self._rl_prev_y = 0.02
    self._rl_prev_z = rl_wiper.WIPE_Z
    self._rl_tick_t = 0.0
    self._rl_elapsed = 0.0

    # Vision-only perception caches (used only when perception_mode == 'vision').
    self._vision_poses: dict[str, tuple[np.ndarray, float]] = {}
    self._vision_sponge: tuple[np.ndarray, float] | None = None
    self._vision_crumbs: list[np.ndarray] = []
    self._vision_scanned = False
    self.vision_mean_err_mm = 0.0
    self._prev_site_pos: np.ndarray | None = None
    self._vision_wipe_passes = 0
    self._wipe_pass_timeout = self.wipe_timeout_s
    self._transit_slip_ticks = 0

    # Articulated trash-bin lid waypoints.
    self._lid_waypoints: list[tuple[np.ndarray, float, str]] = []
    self._lid_idx = 0
    self._lid_open_attempts = 0
    self._lid_closed_after_trash = False

    if self.perception_mode == 'vision' and self._localizer is not None:
      self._start_vision_scan(data)
    else:
      self._advance_to_next_task(data)

  def _read_arm_q(self, data: mujoco.MjData) -> np.ndarray:
    return np.array(
        [data.joint(n).qpos[0] for n in ARM_JOINT_NAMES], dtype=np.float64
    )

  def _read_site_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, float]:
    pos = data.site(GRASP_SITE_NAME).xpos.copy()
    mat = data.site(GRASP_SITE_NAME).xmat.reshape(3, 3)
    yaw = float(np.arctan2(mat[1, 0], mat[0, 0]))
    return pos, yaw

  def solve_ik(
      self, target_pos: np.ndarray, yaw_rad: float, q_seed: np.ndarray
  ) -> np.ndarray:
    """Computes smooth 7-DOF Panda joint angles for a top-down grasp pose."""
    q = q_seed.copy()
    r_des = _desired_hand_rot(yaw_rad)
    damping = self.params.ik_damping
    eye6 = np.eye(6, dtype=np.float64)

    for _ in range(16):
      self._ik_data.qpos[self._arm_qpos_adr] = q
      mujoco.mj_kinematics(self.model, self._ik_data)
      mujoco.mj_comPos(self.model, self._ik_data)

      p_cur = self._ik_data.site(GRASP_SITE_NAME).xpos
      r_cur = self._ik_data.site(GRASP_SITE_NAME).xmat.reshape(3, 3)

      err_p = target_pos - p_cur
      err_r = 0.5 * (
          np.cross(r_cur[:, 0], r_des[:, 0])
          + np.cross(r_cur[:, 1], r_des[:, 1])
          + np.cross(r_cur[:, 2], r_des[:, 2])
      )
      err = np.concatenate([err_p, err_r])
      if np.linalg.norm(err_p) < 5e-4 and np.linalg.norm(err_r) < 3e-3:
        break

      self._jacp.fill(0.0)
      self._jacr.fill(0.0)
      mujoco.mj_jacSite(
          self.model, self._ik_data, self._jacp, self._jacr, self._site_id
      )
      j = np.vstack(
          [self._jacp[:, self._arm_dof_adr], self._jacr[:, self._arm_dof_adr]]
      )

      jjt = j @ j.T + (damping**2) * eye6
      dq_task = j.T @ np.linalg.solve(jjt, err)
      # Nullspace posture regularization toward HOME_Q.
      j_pinv = j.T @ np.linalg.inv(jjt)
      null_proj = np.eye(7) - j_pinv @ j
      dq_null = 0.12 * (HOME_Q - q)
      dq = dq_task + null_proj @ dq_null

      step_scale = min(1.0, 0.25 / max(float(np.linalg.norm(dq)), 1e-9))
      q = np.clip(q + step_scale * dq, self._q_min + 0.03, self._q_max - 0.03)

    return q

  def _start_segment(
      self,
      data: mujoco.MjData,
      goal_pos: np.ndarray,
      goal_yaw: float,
      min_duration: float = 0.45,
      nominal_speed: float = 0.30,
  ) -> None:
    cur_pos, cur_yaw = self._read_site_pose(data)
    self._is_wait = False
    self._start_pos = cur_pos
    self._goal_pos = np.asarray(goal_pos, dtype=np.float64)
    self._start_yaw = cur_yaw
    self._goal_yaw = _wrap_gripper_yaw(goal_yaw)
    dist = float(np.linalg.norm(self._goal_pos - self._start_pos))
    yaw_diff = abs(_wrap_angle(self._goal_yaw - self._start_yaw))
    dur = max(min_duration, dist / nominal_speed, yaw_diff / 1.5)
    self._seg_dur = dur / max(0.3, self.speed_scale)
    self._seg_t = 0.0

  def _start_wait(self, data: mujoco.MjData, duration: float) -> None:
    cur_pos, cur_yaw = self._read_site_pose(data)
    self._is_wait = True
    self._start_pos = cur_pos
    self._goal_pos = cur_pos
    self._start_yaw = cur_yaw
    self._goal_yaw = cur_yaw
    self._seg_dur = duration / max(0.3, self.speed_scale)
    self._seg_t = 0.0

  def _start_vision_scan(self, data: mujoco.MjData) -> None:
    """Moves arm clear of overhead camera before pure-RGB countertop scan."""
    self.phase = 'VISION_SCAN'
    self.target_item = ''
    self.status_text = 'Moving arm clear for overhead RGB scan'
    self._gripper_cmd = GRIPPER_OPEN
    self._start_segment(
        data, np.array([0.14, 0.35, 1.18]), 0.0, min_duration=1.0
    )

  def _item_grasp_pose(
      self, data: mujoco.MjData, item: kitchen_scene.KitchenItemSpec
  ) -> tuple[np.ndarray, float]:
    """Computes center position and optimal jaw yaw for grasping an item."""
    if self.perception_mode == 'vision' and item.name in self._vision_poses:
      pos, yaw = self._vision_poses[item.name]
      grasp_z = max(kitchen_scene.COUNTER_Z + 0.015, float(pos[2]))
      return np.array([pos[0], pos[1], grasp_z], dtype=np.float64), _wrap_gripper_yaw(yaw)

    pos = data.body(item.name).xpos.copy()
    mat = data.body(item.name).xmat.reshape(3, 3)

    # Check if cylindrical item is lying on its side.
    z_local = mat[:, 2]
    if abs(z_local[2]) < 0.5:
      # Tipped on its side: align X_hand with cylinder axis so jaws pinch diameter.
      yaw = _wrap_gripper_yaw(float(np.arctan2(z_local[1], z_local[0])))
    elif item.is_mug:
      # Align X_hand with mug's local +X handle so jaws close cleanly on sides.
      x_local = mat[:, 0]
      yaw = _wrap_gripper_yaw(float(np.arctan2(x_local[1], x_local[0])))
    else:
      # Align jaws across narrow axis for boxes/ellipsoids, or 0 for upright cylinders.
      x_local = mat[:, 0]
      yaw = _wrap_gripper_yaw(float(np.arctan2(x_local[1], x_local[0])))

    grasp_z = max(kitchen_scene.COUNTER_Z + 0.015, float(pos[2]))
    return np.array([pos[0], pos[1], grasp_z], dtype=np.float64), yaw

  def _current_item(self) -> kitchen_scene.KitchenItemSpec | None:
    if 0 <= self._item_idx < len(self._queue):
      return self._queue[self._item_idx]
    return None

  def _start_open_lid(self, data: mujoco.MjData) -> None:
    """Opens the hinged trash bin lid by scooping under its front lip."""
    bx, by = kitchen_scene.BIN_CENTER_XY
    bi = kitchen_scene.BIN_HALF_INNER
    wt = kitchen_scene.BIN_WALL_THICK
    z_lid = kitchen_scene.COUNTER_Z + kitchen_scene.BIN_WALL_HEIGHT + 0.004
    x_lip = bx - (bi + wt) - 0.020  # 0.178 m (center of protruding green lip)

    self._lid_open_attempts += 1
    self.phase = 'OPEN_LID'
    self.target_item = 'trash bin lid'
    self.status_text = 'Opening trash bin lid'
    self._gripper_cmd = GRIPPER_CLOSED
    self._lid_waypoints = [
        (np.array([x_lip - 0.040, by, z_lid + 0.08]), 0.35, 'Positioning above bin lip'),
        (np.array([x_lip - 0.040, by, z_lid - 0.016]), 0.25, 'Lowering in front of bin lip'),
        (np.array([x_lip + 0.006, by, z_lid - 0.010]), 0.22, 'Engaging bin lid lip'),
        (np.array([0.205, by, 0.965]), 0.28, 'Lifting trash bin lid'),
        (np.array([0.285, by, 1.060]), 0.32, 'Flipping trash bin lid open'),
        (np.array([0.415, by, 1.105]), 0.32, 'Opening lid past vertical'),
        (np.array([0.475, by, 1.090]), 0.30, 'Latching lid open'),
        (np.array([bx, by, TRANSIT_Z + 0.05]), 0.36, 'Clearing open bin lid'),
    ]
    self._lid_idx = 0
    wp, spd, msg = self._lid_waypoints[0]
    self.status_text = msg
    self._start_segment(data, wp, 0.0, min_duration=0.35, nominal_speed=spd)

  def _start_close_lid(self, data: mujoco.MjData) -> None:
    """Nudges the open trash bin lid forward past vertical so gravity closes it."""
    bx, by = kitchen_scene.BIN_CENTER_XY
    bi = kitchen_scene.BIN_HALF_INNER
    wt = kitchen_scene.BIN_WALL_THICK
    z_lid = kitchen_scene.COUNTER_Z + kitchen_scene.BIN_WALL_HEIGHT + 0.004
    x_back = bx + bi + wt + 0.115

    self.phase = 'CLOSE_LID'
    self.target_item = 'trash bin lid'
    self.status_text = 'Closing trash bin lid'
    self._gripper_cmd = GRIPPER_CLOSED
    self._lid_closed_after_trash = True
    self._lid_waypoints = [
        (np.array([0.44, by, 1.18]), 0.36, 'Lifting clear of open bin lid'),
        (np.array([0.60, by, 1.15]), 0.36, 'Moving behind open bin lid'),
        (np.array([0.60, by, z_lid + 0.125]), 0.28, 'Lowering behind bin lid'),
        (np.array([0.30, by, z_lid + 0.115]), 0.32, 'Closing trash bin lid'),
        (np.array([0.30, by, TRANSIT_Z + 0.04]), 0.36, 'Clearing closed bin lid'),
    ]
    self._lid_idx = 0
    wp, spd, msg = self._lid_waypoints[0]
    self.status_text = msg
    self._start_segment(data, wp, 0.0, min_duration=0.35, nominal_speed=spd)

  def _advance_to_next_task(self, data: mujoco.MjData) -> None:
    """Moves to the next unplaced item, opens/closes bin lid, or starts wipe."""
    while self._item_idx < len(self._queue):
      item = self._queue[self._item_idx]
      if self.perception_mode == 'vision':
        if item.name in self._skipped or item.name not in self._vision_poses:
          self._item_idx += 1
          self._retries = 0
          continue
      else:
        if item.name in self._skipped or _is_item_done(
            item, data.body(item.name).xpos
        ):
          self._item_idx += 1
          self._retries = 0
          continue
      if (
          item.category == 'trash'
          and self.scene_info.has_bin_lid
          and self._lid_open_attempts < 2
          and float(data.joint('trash_bin_lid_hinge').qpos[0]) < 1.35
      ):
        self._start_open_lid(data)
        return
      self._enter_pre_grasp(data, item)
      return

    # Close hinged trash lid before moving on to sponge wiping or home.
    if (
        self.scene_info.has_bin_lid
        and not self._lid_closed_after_trash
        and float(data.joint('trash_bin_lid_hinge').qpos[0]) > 0.6
    ):
      self._start_close_lid(data)
      return

    # All items handled -> check if crumbs or sponge wipe needed.
    if self.perception_mode == 'vision' and self._localizer is not None:
      if not self._sponge_picked:
        detected_crumbs = self._localizer.detect_crumbs_overhead(data)
        if len(detected_crumbs) > 0:
          self._vision_crumbs = [c.copy() for c in detected_crumbs]
        if len(self._vision_crumbs) > 0:
          self._start_sponge_wipe(data)
          return
    else:
      report = self.evaluate_progress(data)
      if report.crumbs_done < report.crumbs_total and not self._sponge_picked:
        self._start_sponge_wipe(data)
        return

    self._go_home(data)

  def _enter_pre_grasp(
      self, data: mujoco.MjData, item: kitchen_scene.KitchenItemSpec
  ) -> None:
    self.phase = 'PRE_GRASP'
    self.target_item = item.name.replace('_', ' ')
    self.status_text = f'Approaching {self.target_item}'
    self._gripper_cmd = GRIPPER_OPEN
    grasp_pos, yaw = self._item_grasp_pose(data, item)
    hover_z = max(
        grasp_pos[2] + self.params.hover_clearance,
        kitchen_scene.COUNTER_Z + 0.17,
    )
    self._start_segment(
        data,
        np.array([grasp_pos[0], grasp_pos[1], hover_z]),
        yaw,
        min_duration=0.45,
        nominal_speed=self.params.approach_speed,
    )

  def _start_sponge_wipe(self, data: mujoco.MjData) -> None:
    self.phase = 'WIPE_PRE_GRASP'
    self.target_item = 'kitchen sponge'
    self.status_text = 'Picking up sponge to wipe crumbs'
    self._gripper_cmd = GRIPPER_OPEN
    if self.perception_mode == 'vision' and self._vision_sponge is not None:
      s_pos, s_yaw = self._vision_sponge
      s_yaw = _wrap_gripper_yaw(s_yaw)
    else:
      s_pos = data.body(self.scene_info.sponge_name).xpos.copy()
      s_mat = data.body(self.scene_info.sponge_name).xmat.reshape(3, 3)
      s_yaw = _wrap_gripper_yaw(float(np.arctan2(s_mat[1, 0], s_mat[0, 0])))
    self._start_segment(
        data, np.array([s_pos[0], s_pos[1], kitchen_scene.COUNTER_Z + 0.15]), s_yaw
    )

  def _build_wipe_waypoints(self) -> list[tuple[np.ndarray, float, float, str]]:
    """Builds overlapping -Y sponge sweep lanes ending at the sink lip."""
    cz = kitchen_scene.COUNTER_Z
    wipe_z = cz + kitchen_scene.SPONGE_HALF_SIZE[2] + 0.001
    lift_z = cz + 0.095
    y0 = kitchen_scene.SWEEP_Y_START
    y1 = kitchen_scene.SWEEP_Y_END
    wps: list[tuple[np.ndarray, float, float, str]] = []

    for lane_i, lx in enumerate(kitchen_scene.SWEEP_X_LANES):
      wps.append((np.array([lx, y0, lift_z]), 0.0, 0.32, f'Aligning wipe lane {lane_i + 1}'))
      wps.append((np.array([lx, y0, wipe_z]), 0.0, 0.20, f'Lowering sponge (lane {lane_i + 1})'))
      wps.append((np.array([lx, y1, wipe_z]), 0.0, 0.24, f'Wiping crumbs into sink (lane {lane_i + 1})'))
      wps.append((np.array([lx, y1, lift_z]), 0.0, 0.30, f'Clearing sink lip (lane {lane_i + 1})'))

    sx, sy = kitchen_scene.SPONGE_HOME_XY
    wps.append((np.array([sx, sy, TRANSIT_Z]), 0.0, 0.34, 'Returning sponge to sink ledge'))
    wps.append((np.array([sx, sy, cz + kitchen_scene.SPONGE_HALF_SIZE[2] + 0.008]), 0.0, 0.22, 'Placing sponge'))
    return wps

  def _go_home(self, data: mujoco.MjData) -> None:
    self.phase = 'RETURNING_HOME'
    self.target_item = ''
    self.status_text = 'Returning arm to home pose'
    self._gripper_cmd = GRIPPER_OPEN
    self._start_segment(
        data, np.array([0.39, 0.0, 1.18]), 0.0, min_duration=1.2
    )

  def request_home(self, data: mujoco.MjData) -> None:
    """Commands an immediate safe lift & return to home posture."""
    self._go_home(data)

  def skip_current(self, data: mujoco.MjData) -> None:
    """Skips the currently targeted item and moves to the next task."""
    item = self._current_item()
    if item is not None:
      self._skipped.add(item.name)
      self._item_idx += 1
      self._retries = 0
      self._advance_to_next_task(data)

  def _on_segment_finished(self, data: mujoco.MjData) -> None:
    item = self._current_item()

    if self.phase == 'VISION_SCAN' and self._localizer is not None:
      dets, sponge_det, _ = self._localizer.scan_overhead(data, self._queue)
      self._vision_poses = {
          name: (det.pos.copy(), det.yaw) for name, det in dets.items()
      }
      if sponge_det is not None:
        self._vision_sponge = (sponge_det.pos.copy(), sponge_det.yaw)
      else:
        sx, sy = kitchen_scene.SPONGE_HOME_XY
        self._vision_sponge = (
            np.array([sx, sy, kitchen_scene.COUNTER_Z + kitchen_scene.SPONGE_HALF_SIZE[2]]),
            0.0,
        )
      # Diagnostic accuracy metric for UI display only (never fed to controller).
      errs = [
          float(np.linalg.norm(det.pos[:2] - data.body(name).xpos[:2]) * 1000.0)
          for name, det in dets.items()
      ]
      self.vision_mean_err_mm = float(np.mean(errs)) if errs else 0.0
      self._vision_crumbs = [
          c.copy() for c in self._localizer.detect_crumbs_overhead(data)
      ]
      self._vision_scanned = True
      self._advance_to_next_task(data)
      return

    if self.phase == 'PRE_GRASP' and item is not None:
      if self.perception_mode == 'vision' and self._localizer is not None:
        wrist_det, _ = self._localizer.refine_with_wrist(data, item)
        if wrist_det is not None and item.name in self._vision_poses:
          prev_pos, _ = self._vision_poses[item.name]
          if np.linalg.norm(wrist_det.pos[:2] - prev_pos[:2]) < 0.065:
            self._vision_poses[item.name] = (wrist_det.pos.copy(), wrist_det.yaw)
      self.phase = 'DESCEND'
      self.status_text = f'Descending to grasp {self.target_item}'
      grasp_pos, yaw = self._item_grasp_pose(data, item)
      self._start_segment(
          data,
          grasp_pos,
          yaw,
          min_duration=0.35,
          nominal_speed=self.params.descend_speed,
      )

    elif self.phase == 'DESCEND' and item is not None:
      self.phase = 'GRASP'
      self.status_text = f'Closing gripper on {self.target_item}'
      self._gripper_cmd = GRIPPER_CLOSED
      self._start_wait(data, self.params.grasp_hold_s)

    elif self.phase == 'GRASP' and item is not None:
      self.phase = 'LIFT'
      self.status_text = f'Lifting {self.target_item}'
      cur_pos, cur_yaw = self._read_site_pose(data)
      self._start_segment(
          data,
          np.array([cur_pos[0], cur_pos[1], TRANSIT_Z]),
          cur_yaw,
          min_duration=0.45,
          nominal_speed=0.32,
      )

    elif self.phase == 'LIFT' and item is not None:
      # Verify item actually lifted (proprioception in vision mode, xpos in privileged).
      if self.perception_mode == 'vision':
        f1 = float(data.joint('panda_finger_joint1').qpos[0])
        lifted = 0.004 < f1 < 0.037
      else:
        obj_z = float(data.body(item.name).xpos[2])
        lifted = obj_z >= kitchen_scene.COUNTER_Z + 0.065
      if not lifted:
        self._retries += 1
        self.total_retries += 1
        if self._retries <= self.params.retry_limit:
          self.status_text = f'Retry {self._retries}: re-grasping {self.target_item}'
          self._enter_pre_grasp(data, item)
          return
        self._skipped.add(item.name)
        self._item_idx += 1
        self._retries = 0
        self._advance_to_next_task(data)
        return

      self.phase = 'TRANSIT'
      self._transit_slip_ticks = 0
      dest_x, dest_y = item.dest_xy
      zone_name = {
          'trash': 'trash bin',
          'dish': 'sink',
          'pantry': 'pantry tray',
      }[item.category]
      self.status_text = f'Moving {self.target_item} to {zone_name}'
      self._start_segment(
          data,
          np.array([dest_x, dest_y, TRANSIT_Z]),
          0.0,
          nominal_speed=self.params.transit_speed,
      )

    elif self.phase == 'TRANSIT' and item is not None:
      self.phase = 'LOWER_PLACE'
      self.status_text = f'Lowering {self.target_item}'
      dest_x, dest_y = item.dest_xy
      self._start_segment(
          data,
          np.array([dest_x, dest_y, item.place_z]),
          0.0,
          min_duration=0.35,
          nominal_speed=self.params.descend_speed,
      )

    elif self.phase == 'LOWER_PLACE' and item is not None:
      self.phase = 'RELEASE'
      self.status_text = f'Releasing {self.target_item}'
      self._gripper_cmd = GRIPPER_OPEN
      self._start_wait(data, self.params.release_hold_s)

    elif self.phase == 'RELEASE' and item is not None:
      self.phase = 'RETREAT'
      self.status_text = f'Retreating from {self.target_item}'
      dest_x, dest_y = item.dest_xy
      self._start_segment(
          data, np.array([dest_x, dest_y, TRANSIT_Z]), 0.0, min_duration=0.40
      )

    elif self.phase in ('OPEN_LID', 'CLOSE_LID'):
      self._lid_idx += 1
      if self._lid_idx < len(self._lid_waypoints):
        wp, spd, msg = self._lid_waypoints[self._lid_idx]
        self.status_text = msg
        self._start_segment(data, wp, 0.0, min_duration=0.28, nominal_speed=spd)
      else:
        self._gripper_cmd = GRIPPER_OPEN
        self._advance_to_next_task(data)

    elif self.phase == 'RETREAT':
      self._item_idx += 1
      self._retries = 0
      if (
          item is not None
          and item.category == 'trash'
          and self.scene_info.has_bin_lid
          and not self._lid_closed_after_trash
      ):
        rem_trash = any(
            it.category == 'trash' and it.name not in self._skipped
            for it in self._queue[self._item_idx :]
        )
        if not rem_trash and float(data.joint('trash_bin_lid_hinge').qpos[0]) > 0.6:
          self._start_close_lid(data)
          return
      self._advance_to_next_task(data)

    # ---- Sponge Wipe Sub-State Machine ----
    elif self.phase == 'WIPE_PRE_GRASP':
      self.phase = 'WIPE_DESCEND'
      self.status_text = 'Descending onto kitchen sponge'
      if self.perception_mode == 'vision' and self._vision_sponge is not None:
        s_pos, s_yaw = self._vision_sponge
        s_yaw = _wrap_gripper_yaw(s_yaw)
      else:
        s_pos = data.body(self.scene_info.sponge_name).xpos.copy()
        s_mat = data.body(self.scene_info.sponge_name).xmat.reshape(3, 3)
        s_yaw = _wrap_gripper_yaw(float(np.arctan2(s_mat[1, 0], s_mat[0, 0])))
      self._start_segment(
          data,
          np.array([s_pos[0], s_pos[1], kitchen_scene.COUNTER_Z + kitchen_scene.SPONGE_HALF_SIZE[2]]),
          s_yaw,
          min_duration=0.40,
          nominal_speed=0.22,
      )

    elif self.phase == 'WIPE_DESCEND':
      self.phase = 'WIPE_GRASP'
      self.status_text = 'Gripping kitchen sponge'
      self._gripper_cmd = GRIPPER_CLOSED
      self._start_wait(data, 0.45)

    elif self.phase == 'WIPE_GRASP':
      self.phase = 'WIPE_LIFT'
      self.status_text = 'Lifting sponge'
      cur_pos, _ = self._read_site_pose(data)
      self._start_segment(
          data,
          np.array([cur_pos[0], cur_pos[1], kitchen_scene.COUNTER_Z + 0.14]),
          0.0,
          min_duration=0.35,
      )

    elif self.phase == 'WIPE_LIFT':
      self._sponge_picked = True
      if self.wipe_mode == 'rl' and self._rl_policy is not None:
        self._vision_wipe_passes = 0
        self._wipe_pass_timeout = self.wipe_timeout_s
        self.phase = 'WIPE_RL_ENTRY'
        self.status_text = 'Moving sponge behind spill patch (RL)'
        self._start_segment(
            data,
            np.array([0.35, 0.02, kitchen_scene.COUNTER_Z + 0.095]),
            0.0,
            min_duration=0.40,
            nominal_speed=0.35,
        )
      else:
        self._wipe_waypoints = self._build_wipe_waypoints()
        self._wipe_step_idx = 0
        self.phase = 'WIPING'
        wp, yaw, spd, msg = self._wipe_waypoints[0]
        self.status_text = msg
        self._start_segment(data, wp, yaw, min_duration=0.25, nominal_speed=spd)

    elif self.phase == 'WIPE_VERIFY_SCAN':
      rem = (
          self._localizer.detect_crumbs_overhead(data)
          if self._localizer is not None
          else []
      )
      if len(rem) > 0 and self._vision_wipe_passes < 1:
        self._vision_crumbs = [c.copy() for c in rem]
        self._vision_wipe_passes += 1
        self._wipe_pass_timeout = 7.0
        self.phase = 'WIPE_RL_ENTRY'
        self.status_text = f'Re-wiping {len(rem)} remaining crumbs (RL)'
        self._start_segment(
            data,
            np.array([float(rem[0][0]), min(0.05, float(rem[0][1]) + 0.06), kitchen_scene.COUNTER_Z + 0.095]),
            0.0,
            min_duration=0.35,
            nominal_speed=0.35,
        )
      else:
        sx, sy = kitchen_scene.SPONGE_HOME_XY
        cz = kitchen_scene.COUNTER_Z
        self._wipe_waypoints = [
            (
                np.array([sx, sy, cz + kitchen_scene.SPONGE_HALF_SIZE[2] + 0.008]),
                0.0,
                0.22,
                'Placing sponge',
            ),
        ]
        self._wipe_step_idx = 0
        self.phase = 'WIPING'
        wp, yaw, spd, msg = self._wipe_waypoints[0]
        self.status_text = msg
        self._start_segment(data, wp, yaw, min_duration=0.25, nominal_speed=spd)

    elif self.phase == 'WIPE_RL_ENTRY':
      self.phase = 'WIPE_RL_LOWER'
      self.status_text = 'Lowering sponge for RL wipe'
      entry_x = float(self._goal_pos[0])
      entry_y = float(self._goal_pos[1])
      self._start_segment(
          data,
          np.array([entry_x, entry_y, rl_wiper.WIPE_Z]),
          0.0,
          min_duration=0.35,
          nominal_speed=0.20,
      )

    elif self.phase == 'WIPE_RL_LOWER':
      self.phase = 'WIPING_RL'
      self.status_text = 'Wiping crumbs adaptively (RL PPO)'
      self._rl_x = float(self._goal_pos[0])
      self._rl_y = float(self._goal_pos[1])
      self._rl_z = rl_wiper.WIPE_Z
      self._rl_prev_x = self._rl_x
      self._rl_prev_y = self._rl_y
      self._rl_prev_z = rl_wiper.WIPE_Z
      self._rl_tick_t = 0.10
      self._rl_elapsed = 0.0

    elif self.phase == 'WIPING':
      self._wipe_step_idx += 1
      if self._wipe_step_idx < len(self._wipe_waypoints):
        wp, yaw, spd, msg = self._wipe_waypoints[self._wipe_step_idx]
        self.status_text = msg
        self._start_segment(data, wp, yaw, min_duration=0.25, nominal_speed=spd)
      else:
        self.phase = 'WIPE_RELEASE'
        self.status_text = 'Releasing kitchen sponge'
        self._gripper_cmd = GRIPPER_OPEN
        self._start_wait(data, 0.35)

    elif self.phase == 'WIPE_RELEASE':
      self.phase = 'WIPE_RETREAT'
      self.status_text = 'Retreating from sponge'
      sx, sy = kitchen_scene.SPONGE_HOME_XY
      self._start_segment(data, np.array([sx, sy, TRANSIT_Z]), 0.0, min_duration=0.40)

    elif self.phase == 'WIPE_RETREAT':
      self._go_home(data)

    elif self.phase == 'RETURNING_HOME':
      self.phase = 'DONE'
      self.status_text = 'Kitchen cleaned!'
      if self.completed_at is None:
        self.completed_at = float(data.time)
      self._target_q = HOME_Q.copy()

  def _step_rl_wipe(self, data: mujoco.MjData, dt: float) -> None:
    """Runs 10 Hz PPO wiping policy interpolated smoothly via 50 Hz IK."""
    self._rl_tick_t += dt
    self._rl_elapsed += dt

    if self._rl_tick_t >= 0.10 - 1e-6:
      if self.perception_mode == 'vision' and self._localizer is not None:
        sp_pos = data.site(GRASP_SITE_NAME).xpos.copy()
        sp_vel = (
            (sp_pos - self._prev_site_pos) / 0.10
            if self._prev_site_pos is not None
            else np.zeros(3, dtype=np.float64)
        )
        self._prev_site_pos = sp_pos.copy()

        # Occlusion-aware crumb belief update: push occluded crumbs along sponge
        # leading edge and refresh visible unoccluded crumbs outside arm shadow.
        visible = self._localizer.detect_crumbs_overhead(data)
        updated: list[np.ndarray] = []
        for cp in self._vision_crumbs:
          if (
              sp_pos[2] < kitchen_scene.COUNTER_Z + 0.032
              and abs(sp_pos[0] - cp[0]) < 0.052
              and abs(sp_pos[1] - cp[1]) < 0.030
          ):
            cp = cp.copy()
            cp[1] = min(cp[1], sp_pos[1] - 0.023)
          if not rl_wiper.is_crumb_swept(cp):
            updated.append(cp)
        for vp in visible:
          if np.hypot(vp[0] - sp_pos[0], vp[1] - sp_pos[1]) > 0.085:
            matched = False
            for idx, cp in enumerate(updated):
              if np.hypot(vp[0] - cp[0], vp[1] - cp[1]) < 0.045:
                updated[idx] = vp.copy()
                matched = True
                break
            if not matched:
              updated.append(vp.copy())
        self._vision_crumbs = updated
        crumb_positions = updated
        all_swept = len(crumb_positions) == 0
      else:
        sp_pos = data.body(self.scene_info.sponge_name).xpos.copy()
        sp_vel = data.body(self.scene_info.sponge_name).cvel[3:6].copy()
        crumb_positions = [
            data.body(n).xpos.copy() for n in self.scene_info.crumb_names
        ]
        all_swept = all(rl_wiper.is_crumb_swept(p) for p in crumb_positions)

      if all_swept or self._rl_elapsed >= self._wipe_pass_timeout:
        sx, sy = kitchen_scene.SPONGE_HOME_XY
        cz = kitchen_scene.COUNTER_Z
        if (
            self.perception_mode == 'vision'
            and self._localizer is not None
            and self._vision_wipe_passes == 0
        ):
          self.phase = 'WIPE_VERIFY_SCAN'
          self.status_text = 'Scanning spill zone after RL wipe'
          self._start_segment(
              data,
              np.array([sx, sy, TRANSIT_Z]),
              0.0,
              min_duration=0.45,
              nominal_speed=0.36,
          )
          self._apply_ctrl(data)
          return
        self._wipe_waypoints = [
            (
                np.array([self._rl_x, self._rl_y, cz + 0.11]),
                0.0,
                0.35,
                'Lifting sponge after RL wipe',
            ),
            (
                np.array([sx, sy, TRANSIT_Z]),
                0.0,
                0.34,
                'Returning sponge to sink ledge',
            ),
            (
                np.array([sx, sy, cz + kitchen_scene.SPONGE_HALF_SIZE[2] + 0.008]),
                0.0,
                0.22,
                'Placing sponge',
            ),
        ]
        self._wipe_step_idx = 0
        self.phase = 'WIPING'
        wp, yaw, spd, msg = self._wipe_waypoints[0]
        self.status_text = msg
        self._start_segment(data, wp, yaw, min_duration=0.25, nominal_speed=spd)
        self._apply_ctrl(data)
        return

      obs = rl_wiper.compute_wipe_obs(sp_pos, sp_vel, crumb_positions)
      act = self._rl_policy.act(obs)

      self._rl_prev_x = self._rl_x
      self._rl_prev_y = self._rl_y
      self._rl_prev_z = self._rl_z
      self._rl_x = float(np.clip(self._rl_x + 0.045 * act[0], 0.22, 0.47))
      self._rl_y = float(np.clip(self._rl_y + 0.055 * act[1], -0.37, 0.08))
      self._rl_z = (
          rl_wiper.WIPE_Z
          if act[2] <= 0.0
          else rl_wiper.WIPE_Z
          + float(act[2]) * (rl_wiper.LIFT_Z - rl_wiper.WIPE_Z)
      )
      self._rl_tick_t = 0.0

    frac = float(np.clip(self._rl_tick_t / 0.10, 0.0, 1.0))
    px = (1.0 - frac) * self._rl_prev_x + frac * self._rl_x
    py = (1.0 - frac) * self._rl_prev_y + frac * self._rl_y
    pz = (1.0 - frac) * self._rl_prev_z + frac * self._rl_z
    q_des = self.solve_ik(np.array([px, py, pz]), 0.0, self._target_q)
    max_dq = 2.6 * self.speed_scale * dt
    dq = np.clip(q_des - self._target_q, -max_dq, max_dq)
    self._target_q = np.clip(
        self._target_q + dq, self._q_min + 0.02, self._q_max - 0.02
    )
    self._apply_ctrl(data)

  def step(
      self,
      data: mujoco.MjData,
      auto_clean: bool,
      speed_scale: float,
      wipe_mode: str | None = None,
  ) -> None:
    """Called every physics step (PreStepEvent); updates actuators at 50 Hz."""
    self.speed_scale = float(np.clip(speed_scale, 0.3, 2.5))
    if wipe_mode is not None:
      self.wipe_mode = wipe_mode

    if not auto_clean or self.phase == 'DONE':
      if self.phase == 'DONE':
        self._target_q = HOME_Q.copy()
        self._gripper_cmd = GRIPPER_OPEN
      self._apply_ctrl(data)
      return

    # 50 Hz high-level control loop; intermediate 2 ms steps hold last ctrl.
    if self._last_ctrl_time >= 0.0 and (data.time - self._last_ctrl_time) < CONTROL_DT - 1e-6:
      self._apply_ctrl(data)
      return

    dt = CONTROL_DT if self._last_ctrl_time < 0.0 else float(data.time - self._last_ctrl_time)
    self._last_ctrl_time = float(data.time)

    if self.phase == 'WIPING_RL':
      self._step_rl_wipe(data, dt)
      return

    # Slip-reactive mid-air transit recovery via gripper finger proprioception.
    if self.phase == 'TRANSIT' and self._seg_t > 0.15:
      f1 = float(data.joint('panda_finger_joint1').qpos[0])
      if f1 < 0.003:
        self._transit_slip_ticks += 1
        if self._transit_slip_ticks >= 4:
          self._transit_slip_ticks = 0
          self._gripper_cmd = GRIPPER_OPEN
          self._retries += 1
          self.total_retries += 1
          item = self._current_item()
          if (
              item is not None
              and self.perception_mode != 'vision'
              and self._retries <= self.params.retry_limit
          ):
            self.status_text = f'Mid-air slip detected; recovering {self.target_item}'
            self._enter_pre_grasp(data, item)
            return
          elif item is not None:
            self._skipped.add(item.name)
            self._item_idx += 1
            self._retries = 0
            self._advance_to_next_task(data)
            return
      else:
        self._transit_slip_ticks = 0

    self._seg_t += dt
    alpha = min(1.0, self._seg_t / max(self._seg_dur, 1e-4))
    # Smooth cosine easing.
    s = 0.5 * (1.0 - np.cos(np.pi * alpha))

    pos_cmd = (1.0 - s) * self._start_pos + s * self._goal_pos
    yaw_delta = _wrap_angle(self._goal_yaw - self._start_yaw)
    yaw_cmd = _wrap_gripper_yaw(self._start_yaw + s * yaw_delta)

    if self.phase == 'RETURNING_HOME':
      # Blend directly toward HOME_Q in joint space for clean resting posture.
      q_cur = self._read_arm_q(data)
      q_des = (1.0 - s) * q_cur + s * HOME_Q
    elif self.phase == 'VISION_SCAN':
      q_cur = self._read_arm_q(data)
      q_des = (1.0 - s) * q_cur + s * vision_perception.SCAN_Q
    else:
      q_des = self.solve_ik(pos_cmd, yaw_cmd, self._target_q)

    # Clamp per-tick joint motion for smooth, jerk-free actuation.
    max_dq = self.params.max_joint_speed * self.speed_scale * dt
    dq = np.clip(q_des - self._target_q, -max_dq, max_dq)
    self._target_q = np.clip(self._target_q + dq, self._q_min + 0.02, self._q_max - 0.02)
    self._apply_ctrl(data)

    if alpha >= 1.0:
      if self._is_wait or self.phase in ('RETURNING_HOME', 'VISION_SCAN'):
        self._on_segment_finished(data)
      else:
        cur_pos, _ = self._read_site_pose(data)
        pos_err = float(np.linalg.norm(cur_pos - self._goal_pos))
        if pos_err < self.params.pos_tol or self._seg_t >= self._seg_dur + 0.75:
          self._on_segment_finished(data)

  def _apply_ctrl(self, data: mujoco.MjData) -> None:
    data.ctrl[self._arm_act_id] = self._target_q
    data.ctrl[self._grip_act_id] = self._gripper_cmd

  def evaluate_progress(self, data: mujoco.MjData) -> ProgressReport:
    """Computes live completion counts from physical item & crumb positions."""
    counts = {'trash': [0, 0], 'dish': [0, 0], 'pantry': [0, 0]}
    for item in self.scene_info.items:
      counts[item.category][1] += 1
      if _is_item_done(item, data.body(item.name).xpos):
        counts[item.category][0] += 1

    crumbs_total = len(self.scene_info.crumb_names)
    crumbs_done = sum(
        1
        for cname in self.scene_info.crumb_names
        if _is_crumb_swept(data.body(cname).xpos)
    )

    total_tasks = (
        counts['trash'][1]
        + counts['dish'][1]
        + counts['pantry'][1]
        + crumbs_total
    )
    done_tasks = (
        counts['trash'][0]
        + counts['dish'][0]
        + counts['pantry'][0]
        + crumbs_done
    )
    progress = float(done_tasks / total_tasks) if total_tasks > 0 else 1.0
    return ProgressReport(
        trash_done=counts['trash'][0],
        trash_total=counts['trash'][1],
        dishes_done=counts['dish'][0],
        dishes_total=counts['dish'][1],
        pantry_done=counts['pantry'][0],
        pantry_total=counts['pantry'][1],
        crumbs_done=crumbs_done,
        crumbs_total=crumbs_total,
        progress=progress,
    )
