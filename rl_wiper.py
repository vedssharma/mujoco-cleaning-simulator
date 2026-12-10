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
"""RL crumb-wiping environment, PPO trainer, and fast NumPy inference policy."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import pathlib
import time
from typing import Sequence

import kitchen_scene
import mujoco
import numpy as np

WORKSPACE_DIR = pathlib.Path(__file__).resolve().parent
CHECKPOINT_DIR = WORKSPACE_DIR / 'checkpoints'
POLICY_NPZ_PATH = CHECKPOINT_DIR / 'rl_wiper_policy.npz'
PPO_PT_PATH = CHECKPOINT_DIR / 'rl_wiper_ppo.pt'
METRICS_JSON_PATH = CHECKPOINT_DIR / 'rl_wiper_metrics.json'

OBS_DIM = 19
ACT_DIM = 3
MAX_CRUMBS = 8
WIPE_Z = kitchen_scene.COUNTER_Z + kitchen_scene.SPONGE_HALF_SIZE[2] + 0.001
LIFT_Z = kitchen_scene.COUNTER_Z + 0.075
ARM_JOINT_NAMES = tuple(f'panda_joint{i}' for i in range(1, 8))
ARM_ACTUATOR_NAMES = tuple(f'panda_actuator{i}' for i in range(1, 8))
GRASP_SITE_NAME = 'panda_grasp_site'
HOME_Q = np.array([0.0, -0.55, 0.0, -2.25, 0.0, 1.72, 0.785], dtype=np.float64)


def is_crumb_swept(pos: Sequence[float] | np.ndarray) -> bool:
  """Returns True when a crumb has fallen into or crossed into the recessed sink."""
  x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
  if z < kitchen_scene.COUNTER_Z - 0.015:
    return True
  return (
      kitchen_scene.SINK_X_MIN <= x <= kitchen_scene.SINK_X_MAX
      and kitchen_scene.SINK_Y_MIN <= y <= kitchen_scene.SINK_Y_MAX
      and z < kitchen_scene.COUNTER_Z + 0.01
  )


def compute_wipe_obs(
    sponge_pos: np.ndarray,
    sponge_vel: np.ndarray,
    crumb_positions: Sequence[np.ndarray] | np.ndarray,
) -> np.ndarray:
  """Computes the 19-dim permutation-invariant observation shared by RL and Studio."""
  sx, sy, sz = float(sponge_pos[0]), float(sponge_pos[1]), float(sponge_pos[2])
  vx, vy, vz = float(sponge_vel[0]), float(sponge_vel[1]), float(sponge_vel[2])

  obs = np.zeros(OBS_DIM, dtype=np.float32)
  obs[0] = (sx - 0.35) / 0.15
  obs[1] = (sy + 0.15) / 0.25
  obs[2] = (sz - WIPE_Z) / 0.06
  obs[3] = np.clip(vx / 0.5, -2.0, 2.0)
  obs[4] = np.clip(vy / 0.5, -2.0, 2.0)
  obs[5] = np.clip(vz / 0.5, -2.0, 2.0)

  unswept = [
      np.asarray(p, dtype=np.float64)
      for p in crumb_positions
      if not is_crumb_swept(p)
  ]
  if not unswept:
    return obs

  pts = np.asarray(unswept, dtype=np.float64)
  dists = np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)
  order = np.argsort(dists)
  nearest = pts[order[0]]
  second = pts[order[1]] if len(order) > 1 else nearest
  furthest = pts[int(np.argmax(pts[:, 1]))]
  centroid = pts.mean(axis=0)

  # Nearest unswept crumb relative (dx, dy) + sink clearance (3)
  obs[6] = (nearest[0] - sx) / 0.25
  obs[7] = (nearest[1] - sy) / 0.25
  obs[8] = (nearest[1] - kitchen_scene.SINK_Y_MAX) / 0.35

  # Furthest-from-sink (+Y) unswept crumb (3)
  obs[9] = (furthest[0] - sx) / 0.25
  obs[10] = (furthest[1] - sy) / 0.25
  obs[11] = (furthest[1] - kitchen_scene.SINK_Y_MAX) / 0.35

  # Unswept centroid + remaining count fraction (3)
  obs[12] = (centroid[0] - sx) / 0.25
  obs[13] = (centroid[1] - sy) / 0.25
  obs[14] = float(len(unswept)) / float(MAX_CRUMBS)

  # Second-nearest unswept crumb (2)
  obs[15] = (second[0] - sx) / 0.25
  obs[16] = (second[1] - sy) / 0.25

  # Behind-target alignment features relative to nearest crumb (2)
  obs[17] = float(np.tanh((sy - (nearest[1] + 0.045)) * 15.0))
  obs[18] = float(np.exp(-(((sx - nearest[0]) / 0.045) ** 2)))
  return obs


class NumpyWiperPolicy:
  """Zero-overhead pure-NumPy inference wrapper for the trained PPO actor."""

  def __init__(self, path: pathlib.Path | str = POLICY_NPZ_PATH) -> None:
    ckpt = np.load(str(path))
    self.obs_mean = ckpt['obs_mean'].astype(np.float32)
    self.obs_std = ckpt['obs_std'].astype(np.float32)
    self.w0 = ckpt['w0'].astype(np.float32)
    self.b0 = ckpt['b0'].astype(np.float32)
    self.w1 = ckpt['w1'].astype(np.float32)
    self.b1 = ckpt['b1'].astype(np.float32)
    self.w2 = ckpt['w2'].astype(np.float32)
    self.b2 = ckpt['b2'].astype(np.float32)

  def act(self, obs: np.ndarray) -> np.ndarray:
    x = np.clip((obs - self.obs_mean) / self.obs_std, -8.0, 8.0)
    h0 = np.tanh(x @ self.w0.T + self.b0)
    h1 = np.tanh(h0 @ self.w1.T + self.b1)
    raw = h1 @ self.w2.T + self.b2
    return np.clip(raw, -1.0, 1.0).astype(np.float64)


def _build_wipe_only_spec() -> mujoco.MjSpec:
  """Builds lightweight Panda + counter + sink + sponge + 8 crumbs MjSpec."""
  spec = mujoco.MjSpec()
  spec.modelname = 'crumb_wipe_env'
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0
  spec.default.geom.solref = [0.006, 1.0]

  # Minimal required materials referenced by _build_kitchen_architecture.
  for mat_name, rgba in (
      ('tile_floor', [0.65, 0.63, 0.60, 1.0]),
      ('counter_stone', [0.78, 0.74, 0.68, 1.0]),
      ('stainless', [0.76, 0.79, 0.82, 1.0]),
      ('chrome', [0.88, 0.90, 0.92, 1.0]),
      ('cabinet_wood', [0.22, 0.29, 0.35, 1.0]),
      ('backsplash', [0.90, 0.92, 0.94, 1.0]),
      ('trash_bin', [0.20, 0.22, 0.25, 1.0]),
      ('bamboo', [0.78, 0.62, 0.40, 1.0]),
  ):
    spec.add_material(name=mat_name, rgba=rgba)

  kitchen_scene._attach_panda_arm(spec)
  kitchen_scene._build_kitchen_architecture(spec)

  world = spec.worldbody
  sx, sy = kitchen_scene.SPONGE_HOME_XY
  shx, shy, shz = kitchen_scene.SPONGE_HALF_SIZE
  sponge = world.add_body(
      name='kitchen_sponge',
      pos=[sx, sy, kitchen_scene.COUNTER_Z + shz + 0.002],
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

  for ci in range(MAX_CRUMBS):
    cname = f'crumb_{ci}'
    crumb = world.add_body(
        name=cname,
        pos=[0.35, -0.15, kitchen_scene.COUNTER_Z + 0.010],
    )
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
  return spec


class CrumbWipeEnv:
  """10 Hz MuJoCo RL environment for adaptive crumb wiping with Panda + sponge."""

  def __init__(self, max_steps: int = 110) -> None:
    self.max_steps = max_steps
    spec = _build_wipe_only_spec()
    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)
    self._ik_data = mujoco.MjData(self.model)

    self._site_id = self.model.site(GRASP_SITE_NAME).id
    self._arm_qpos_adr = np.array(
        [self.model.joint(n).qposadr[0] for n in ARM_JOINT_NAMES], dtype=int
    )
    self._arm_dof_adr = np.array(
        [self.model.joint(n).dofadr[0] for n in ARM_JOINT_NAMES], dtype=int
    )
    self._q_min = np.array(
        [self.model.joint(n).range[0] for n in ARM_JOINT_NAMES], dtype=np.float64
    )
    self._q_max = np.array(
        [self.model.joint(n).range[1] for n in ARM_JOINT_NAMES], dtype=np.float64
    )
    self._arm_act_id = np.array(
        [self.model.actuator(n).id for n in ARM_ACTUATOR_NAMES], dtype=int
    )
    self._grip_act_id = self.model.actuator('panda_actuator8').id
    self._crumb_names = tuple(f'crumb_{i}' for i in range(MAX_CRUMBS))
    self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
    self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)

    self.active_crumbs = 6
    self.step_count = 0
    self.target_x = 0.35
    self.target_y = 0.02
    self.target_z = WIPE_Z
    self._prev_x = 0.35
    self._prev_y = 0.02
    self._prev_z = WIPE_Z
    self._target_q = HOME_Q.copy()
    self._prev_action = np.zeros(ACT_DIM, dtype=np.float64)
    self._prev_swept = 0
    self._prev_crumb_y = np.zeros(MAX_CRUMBS, dtype=np.float64)
    self._prev_d_behind = 0.0

  def _solve_ik(
      self, target_pos: np.ndarray, q_seed: np.ndarray, iters: int = 10
  ) -> np.ndarray:
    q = q_seed.copy()
    r_des = np.array(
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
    )
    eye6 = np.eye(6, dtype=np.float64)
    damping2 = 0.045**2
    for _ in range(iters):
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
      jjt = j @ j.T + damping2 * eye6
      dq_task = j.T @ np.linalg.solve(jjt, np.concatenate([err_p, err_r]))
      j_pinv = j.T @ np.linalg.inv(jjt)
      dq = dq_task + (np.eye(7) - j_pinv @ j) @ (0.12 * (HOME_Q - q))
      scale = min(1.0, 0.25 / max(float(np.linalg.norm(dq)), 1e-9))
      q = np.clip(q + scale * dq, self._q_min + 0.03, self._q_max - 0.03)
    return q

  def _crumb_positions(self) -> list[np.ndarray]:
    return [self.data.body(n).xpos.copy() for n in self._crumb_names[: self.active_crumbs]]

  def _nearest_behind_dist(self, sponge_pos: np.ndarray) -> float:
    unswept = [p for p in self._crumb_positions() if not is_crumb_swept(p)]
    if not unswept:
      return 0.0
    pts = np.asarray(unswept, dtype=np.float64)
    dists = np.hypot(pts[:, 0] - sponge_pos[0], pts[:, 1] - sponge_pos[1])
    nearest = pts[int(np.argmin(dists))]
    bx, by = nearest[0], min(0.06, nearest[1] + 0.045)
    return float(np.hypot(sponge_pos[0] - bx, sponge_pos[1] - by))

  def reset(
      self, seed: int | None = None, num_crumbs: int | None = None
  ) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(self.model, self.data)
    self.step_count = 0
    self._prev_action.fill(0.0)

    self.active_crumbs = (
        int(num_crumbs)
        if num_crumbs is not None
        else int(rng.choice([4, 6, 8]))
    )
    start_x = float(rng.uniform(0.30, 0.40))
    start_y = float(rng.uniform(-0.01, 0.04))
    self.target_x = start_x
    self.target_y = start_y
    self.target_z = WIPE_Z
    self._prev_x, self._prev_y, self._prev_z = start_x, start_y, WIPE_Z

    q_start = self._solve_ik(
        np.array([start_x, start_y, WIPE_Z]), HOME_Q, iters=24
    )
    self._target_q = q_start.copy()
    self.data.qpos[self._arm_qpos_adr] = q_start
    self.data.joint('panda_finger_joint1').qpos[0] = 0.023
    self.data.joint('panda_finger_joint2').qpos[0] = 0.023
    self.data.ctrl[self._arm_act_id] = q_start
    self.data.ctrl[self._grip_act_id] = 0.0

    # Place sponge centered inside the closed jaws.
    sp_adr = self.model.joint('kitchen_sponge_free').qposadr[0]
    self.data.qpos[sp_adr : sp_adr + 3] = [start_x, start_y, WIPE_Z]
    self.data.qpos[sp_adr + 3 : sp_adr + 7] = [1.0, 0.0, 0.0, 0.0]

    # Sample active crumbs in the spill patch; park inactive crumbs in the sink.
    pts: list[tuple[float, float]] = []
    for ci in range(self.active_crumbs):
      for _ in range(250):
        cx = float(rng.uniform(0.25, 0.44))
        cy = float(rng.uniform(-0.28, -0.02))
        if all((cx - ox) ** 2 + (cy - oy) ** 2 >= 0.030**2 for ox, oy in pts):
          pts.append((cx, cy))
          break
      else:
        pts.append((0.26 + 0.024 * ci, -0.26))
      c_adr = self.model.joint(f'crumb_{ci}_free').qposadr[0]
      self.data.qpos[c_adr : c_adr + 3] = [
          pts[-1][0],
          pts[-1][1],
          kitchen_scene.COUNTER_Z + 0.009,
      ]
      self.data.qpos[c_adr + 3 : c_adr + 7] = [1.0, 0.0, 0.0, 0.0]

    for ci in range(self.active_crumbs, MAX_CRUMBS):
      c_adr = self.model.joint(f'crumb_{ci}_free').qposadr[0]
      self.data.qpos[c_adr : c_adr + 3] = [
          0.33,
          -0.45,
          kitchen_scene.SINK_FLOOR_Z + 0.01,
      ]
      self.data.qpos[c_adr + 3 : c_adr + 7] = [1.0, 0.0, 0.0, 0.0]

    mujoco.mj_forward(self.model, self.data)
    for _ in range(25):
      mujoco.mj_step(self.model, self.data)

    c_pos = self._crumb_positions()
    self._prev_swept = sum(1 for p in c_pos if is_crumb_swept(p))
    self._prev_crumb_y = np.array([p[1] for p in c_pos], dtype=np.float64)
    sp_pos = self.data.body('kitchen_sponge').xpos.copy()
    self._prev_d_behind = self._nearest_behind_dist(sp_pos)
    sp_vel = self.data.body('kitchen_sponge').cvel[3:6].copy()
    return compute_wipe_obs(sp_pos, sp_vel, c_pos)

  def step(
      self, action: np.ndarray
  ) -> tuple[np.ndarray, float, bool, dict[str, float]]:
    self.step_count += 1
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    self._prev_x, self._prev_y, self._prev_z = (
        self.target_x,
        self.target_y,
        self.target_z,
    )
    self.target_x = float(np.clip(self.target_x + 0.045 * a[0], 0.22, 0.47))
    self.target_y = float(np.clip(self.target_y + 0.055 * a[1], -0.37, 0.08))
    self.target_z = (
        WIPE_Z if a[2] <= 0.0 else WIPE_Z + float(a[2]) * (LIFT_Z - WIPE_Z)
    )

    # 50 Hz IK interpolation over 5 ticks * 10 physics substeps = 0.10 s (10 Hz).
    for tick in range(1, 6):
      frac = tick / 5.0
      px = (1.0 - frac) * self._prev_x + frac * self.target_x
      py = (1.0 - frac) * self._prev_y + frac * self.target_y
      pz = (1.0 - frac) * self._prev_z + frac * self.target_z
      q_des = self._solve_ik(np.array([px, py, pz]), self._target_q, iters=8)
      max_dq = 2.6 * 0.02
      dq = np.clip(q_des - self._target_q, -max_dq, max_dq)
      self._target_q = np.clip(
          self._target_q + dq, self._q_min + 0.02, self._q_max - 0.02
      )
      self.data.ctrl[self._arm_act_id] = self._target_q
      self.data.ctrl[self._grip_act_id] = 0.0
      for _ in range(10):
        mujoco.mj_step(self.model, self.data)

    sp_pos = self.data.body('kitchen_sponge').xpos.copy()
    sp_vel = self.data.body('kitchen_sponge').cvel[3:6].copy()
    site_pos = self.data.site(GRASP_SITE_NAME).xpos
    c_pos = self._crumb_positions()
    cur_swept = sum(1 for p in c_pos if is_crumb_swept(p))
    cur_crumb_y = np.array([p[1] for p in c_pos], dtype=np.float64)

    # Dense progress + completion + smoothness reward.
    reward = 5.0 * float(cur_swept - self._prev_swept)
    for ci, p in enumerate(c_pos):
      if not is_crumb_swept(p):
        dy = self._prev_crumb_y[ci] - cur_crumb_y[ci]
        if dy > 0.0:
          reward += 18.0 * float(dy)
        else:
          reward += 8.0 * float(dy)

    d_behind = self._nearest_behind_dist(sp_pos)
    reward += 0.4 * (self._prev_d_behind - d_behind)
    reward -= 0.02 + 0.02 * float(np.sum((a - self._prev_action) ** 2))

    self._prev_swept = cur_swept
    self._prev_crumb_y = cur_crumb_y
    self._prev_d_behind = d_behind
    self._prev_action = a.copy()

    sponge_dropped = bool(
        sp_pos[2] < kitchen_scene.COUNTER_Z - 0.04
        or np.hypot(sp_pos[0] - site_pos[0], sp_pos[1] - site_pos[1]) > 0.08
    )
    all_swept = cur_swept == self.active_crumbs
    if all_swept:
      reward += 10.0
    if sponge_dropped:
      reward -= 5.0

    done = bool(all_swept or sponge_dropped or self.step_count >= self.max_steps)
    obs = compute_wipe_obs(sp_pos, sp_vel, c_pos)
    info = {
        'swept': float(cur_swept),
        'total': float(self.active_crumbs),
        'clearance': float(cur_swept / max(1, self.active_crumbs)),
        'dropped': float(sponge_dropped),
    }
    return obs, float(reward), done, info


# ---- Parallel Rollout Worker (top-level picklable for macOS spawn) ----
_WORKER_ENV: CrumbWipeEnv | None = None


def _get_worker_env() -> CrumbWipeEnv:
  global _WORKER_ENV
  if _WORKER_ENV is None:
    _WORKER_ENV = CrumbWipeEnv()
  return _WORKER_ENV


def _collect_worker_trajectories(args: tuple) -> dict[str, np.ndarray | list[float]]:
  (
      weights,
      obs_mean,
      obs_std,
      log_std,
      seeds,
      steps_per_worker,
      gamma,
      lam,
      deterministic,
  ) = args
  env = _get_worker_env()
  w0, b0, w1, b1, w2, b2, vw0, vb0, vw1, vb1, vw2, vb2 = weights

  def forward_policy(obs_vec: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.clip((obs_vec - obs_mean) / obs_std, -8.0, 8.0)
    h0 = np.tanh(x @ w0.T + b0)
    h1 = np.tanh(h0 @ w1.T + b1)
    mean = h1 @ w2.T + b2
    vh0 = np.tanh(x @ vw0.T + vb0)
    vh1 = np.tanh(vh0 @ vw1.T + vb1)
    val = float((vh1 @ vw2.T + vb2)[0])
    return mean, val

  obs_buf = np.zeros((steps_per_worker, OBS_DIM), dtype=np.float32)
  act_buf = np.zeros((steps_per_worker, ACT_DIM), dtype=np.float32)
  logp_buf = np.zeros(steps_per_worker, dtype=np.float32)
  val_buf = np.zeros(steps_per_worker, dtype=np.float32)
  rew_buf = np.zeros(steps_per_worker, dtype=np.float32)
  done_buf = np.zeros(steps_per_worker, dtype=np.float32)

  std = np.exp(log_std)
  rng = np.random.default_rng(int(seeds[0]))
  seed_idx = 0
  obs = env.reset(seed=int(seeds[seed_idx]))
  ep_ret = 0.0
  ep_returns: list[float] = []
  ep_clearances: list[float] = []

  for t in range(steps_per_worker):
    mean, val = forward_policy(obs)
    if deterministic:
      act = np.clip(mean, -1.0, 1.0)
      logp = 0.0
    else:
      noise = rng.normal(size=ACT_DIM).astype(np.float32)
      raw_act = mean + std * noise
      logp = float(
          -0.5
          * np.sum(
              ((raw_act - mean) / std) ** 2 + 2.0 * log_std + np.log(2.0 * np.pi)
          )
      )
      act = np.clip(raw_act, -1.0, 1.0)

    obs_buf[t] = obs
    act_buf[t] = raw_act if not deterministic else act
    logp_buf[t] = logp
    val_buf[t] = val

    next_obs, rew, done, info = env.step(act)
    rew_buf[t] = rew
    done_buf[t] = 1.0 if done else 0.0
    ep_ret += rew
    obs = next_obs

    if done:
      ep_returns.append(ep_ret)
      ep_clearances.append(info['clearance'])
      ep_ret = 0.0
      seed_idx += 1
      next_seed = int(seeds[seed_idx % len(seeds)])
      obs = env.reset(seed=next_seed)

  _, last_val = forward_policy(obs)
  adv_buf = np.zeros(steps_per_worker, dtype=np.float32)
  ret_buf = np.zeros(steps_per_worker, dtype=np.float32)
  gae = 0.0
  for t in reversed(range(steps_per_worker)):
    non_term = 1.0 - done_buf[t]
    next_v = last_val if t == steps_per_worker - 1 else val_buf[t + 1]
    delta = rew_buf[t] + gamma * next_v * non_term - val_buf[t]
    gae = delta + gamma * lam * non_term * gae
    adv_buf[t] = gae
  ret_buf = adv_buf + val_buf

  return {
      'obs': obs_buf,
      'act': act_buf,
      'logp': logp_buf,
      'adv': adv_buf,
      'ret': ret_buf,
      'ep_returns': ep_returns,
      'ep_clearances': ep_clearances,
  }


def eval_scripted_wiper(seeds: Sequence[int]) -> list[float]:
  """Evaluates the 4-lane scripted wipe pattern inside CrumbWipeEnv."""
  env = CrumbWipeEnv(max_steps=160)
  clearances: list[float] = []
  for seed in seeds:
    env.reset(seed=int(seed))
    for lx in kitchen_scene.SWEEP_X_LANES:
      waypoints = (
          (lx, kitchen_scene.SWEEP_Y_START, LIFT_Z),
          (lx, kitchen_scene.SWEEP_Y_START, WIPE_Z),
          (lx, kitchen_scene.SWEEP_Y_END, WIPE_Z),
          (lx, kitchen_scene.SWEEP_Y_END, LIFT_Z),
      )
      for wx, wy, wz in waypoints:
        for _ in range(18):
          dx = np.clip((wx - env.target_x) / 0.045, -1.0, 1.0)
          dy = np.clip((wy - env.target_y) / 0.055, -1.0, 1.0)
          dz = 0.0 if wz <= WIPE_Z + 0.002 else (wz - WIPE_Z) / (LIFT_Z - WIPE_Z)
          _, _, done, info = env.step(np.array([dx, dy, dz]))
          if done:
            break
          if (
              abs(env.target_x - wx) < 0.008
              and abs(env.target_y - wy) < 0.008
              and abs(env.target_z - wz) < 0.006
          ):
            break
    c_pos = env._crumb_positions()
    swept = sum(1 for p in c_pos if is_crumb_swept(p))
    clearances.append(float(swept / max(1, env.active_crumbs)))
  return clearances


def eval_rl_policy(
    policy: NumpyWiperPolicy, seeds: Sequence[int]
) -> list[float]:
  """Evaluates a trained NumpyWiperPolicy deterministically on given seeds."""
  env = CrumbWipeEnv(max_steps=120)
  clearances: list[float] = []
  for seed in seeds:
    obs = env.reset(seed=int(seed))
    info = {'clearance': 0.0}
    for _ in range(120):
      act = policy.act(obs)
      obs, _, done, info = env.step(act)
      if done:
        break
    clearances.append(float(info['clearance']))
  return clearances


def train_ppo(
    updates: int = 32,
    num_workers: int = 8,
    steps_per_worker: int = 640,
) -> dict[str, object]:
  """Trains a PyTorch PPO crumb-wiping policy and exports NumPy/PT checkpoints."""
  import torch
  import torch.nn as nn

  CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(42)
  np_rng = np.random.default_rng(42)

  def ortho_linear(in_dim: int, out_dim: int, std: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.zeros_(layer.bias)
    return layer

  class ActorCritic(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.actor = nn.Sequential(
          ortho_linear(OBS_DIM, 128, np.sqrt(2.0)),
          nn.Tanh(),
          ortho_linear(128, 128, np.sqrt(2.0)),
          nn.Tanh(),
          ortho_linear(128, ACT_DIM, 0.01),
      )
      self.critic = nn.Sequential(
          ortho_linear(OBS_DIM, 128, np.sqrt(2.0)),
          nn.Tanh(),
          ortho_linear(128, 128, np.sqrt(2.0)),
          nn.Tanh(),
          ortho_linear(128, 1, 1.0),
      )
      self.log_std = nn.Parameter(torch.full((ACT_DIM,), -0.6))

    def evaluate(
        self, obs: torch.Tensor, act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
      mean = self.actor(obs)
      std = torch.exp(self.log_std).expand_as(mean)
      dist = torch.distributions.Normal(mean, std)
      logp = dist.log_prob(act).sum(-1)
      entropy = dist.entropy().sum(-1)
      val = self.critic(obs).squeeze(-1)
      return logp, entropy, val

  model = ActorCritic()
  optimizer = torch.optim.Adam(model.parameters(), lr=3.5e-4, eps=1e-5)

  obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
  obs_m2 = np.ones(OBS_DIM, dtype=np.float32)
  obs_count = 1e-4

  gamma = 0.985
  lam = 0.95
  clip_eps = 0.2
  batch_size = num_workers * steps_per_worker
  minibatch = 256
  history: list[dict[str, float]] = []
  t0 = time.monotonic()

  ctx = multiprocessing.get_context('spawn')
  with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as pool:
    for upd in range(1, updates + 1):
      lr_frac = 1.0 - (upd - 1) / float(updates)
      for pg in optimizer.param_groups:
        pg['lr'] = 1.0e-4 + 2.5e-4 * lr_frac

      obs_std = np.sqrt(np.maximum(obs_m2 / obs_count, 1e-4)).astype(np.float32)
      weights = tuple(
          p.detach().cpu().numpy().astype(np.float32)
          for p in (
              model.actor[0].weight,
              model.actor[0].bias,
              model.actor[2].weight,
              model.actor[2].bias,
              model.actor[4].weight,
              model.actor[4].bias,
              model.critic[0].weight,
              model.critic[0].bias,
              model.critic[2].weight,
              model.critic[2].bias,
              model.critic[4].weight,
              model.critic[4].bias,
          )
      )
      log_std_np = np.clip(
          model.log_std.detach().cpu().numpy(), -1.8, -0.2
      ).astype(np.float32)

      tasks = []
      for wi in range(num_workers):
        worker_seeds = np_rng.integers(0, 100000, size=32).tolist()
        tasks.append((
            weights,
            obs_mean,
            obs_std,
            log_std_np,
            worker_seeds,
            steps_per_worker,
            gamma,
            lam,
            False,
        ))
      results = list(pool.map(_collect_worker_trajectories, tasks))

      obs_all = np.concatenate([r['obs'] for r in results], axis=0)
      act_all = np.concatenate([r['act'] for r in results], axis=0)
      logp_all = np.concatenate([r['logp'] for r in results], axis=0)
      adv_all = np.concatenate([r['adv'] for r in results], axis=0)
      ret_all = np.concatenate([r['ret'] for r in results], axis=0)

      # Update running observation mean/variance.
      b_mean = obs_all.mean(axis=0)
      b_var = obs_all.var(axis=0)
      b_count = float(obs_all.shape[0])
      delta = b_mean - obs_mean
      tot_count = obs_count + b_count
      obs_mean = (obs_mean + delta * (b_count / tot_count)).astype(np.float32)
      obs_m2 = (
          obs_m2
          + b_var * b_count
          + (delta**2) * (obs_count * b_count / tot_count)
      ).astype(np.float32)
      obs_count = tot_count
      obs_std = np.sqrt(np.maximum(obs_m2 / obs_count, 1e-4)).astype(np.float32)

      norm_obs = np.clip((obs_all - obs_mean) / obs_std, -8.0, 8.0)
      adv_norm = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)

      obs_t = torch.from_numpy(norm_obs)
      act_t = torch.from_numpy(act_all)
      old_logp_t = torch.from_numpy(logp_all)
      adv_t = torch.from_numpy(adv_norm)
      ret_t = torch.from_numpy(ret_all)

      for _ in range(4):
        perm = torch.randperm(batch_size)
        for start in range(0, batch_size, minibatch):
          idx = perm[start : start + minibatch]
          new_logp, entropy, vals = model.evaluate(obs_t[idx], act_t[idx])
          ratio = torch.exp(new_logp - old_logp_t[idx])
          pg1 = -adv_t[idx] * ratio
          pg2 = -adv_t[idx] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
          policy_loss = torch.max(pg1, pg2).mean()
          value_loss = 0.5 * ((vals - ret_t[idx]) ** 2).mean()
          loss = policy_loss + 0.5 * value_loss - 0.008 * entropy.mean()
          optimizer.zero_grad()
          loss.backward()
          nn.utils.clip_grad_norm_(model.parameters(), 0.5)
          optimizer.step()

      ep_rets = [x for r in results for x in r['ep_returns']]
      ep_clrs = [x for r in results for x in r['ep_clearances']]
      mean_ret = float(np.mean(ep_rets)) if ep_rets else 0.0
      mean_clr = float(np.mean(ep_clrs)) if ep_clrs else 0.0
      history.append({
          'update': float(upd),
          'steps': float(upd * batch_size),
          'mean_return': mean_ret,
          'mean_clearance': mean_clr,
      })
      if upd == 1 or upd % 5 == 0 or upd == updates:
        print(
            f'[PPO] upd {upd:2d}/{updates} | steps={upd * batch_size:6d} | '
            f'return={mean_ret:6.2f} | train_clear={mean_clr * 100:5.1f}% | '
            f'elapsed={time.monotonic() - t0:5.1f}s',
            flush=True,
        )

  # Save PyTorch & pure-NumPy checkpoints.
  torch.save(
      {
          'model_state_dict': model.state_dict(),
          'obs_mean': obs_mean,
          'obs_std': obs_std,
      },
      str(PPO_PT_PATH),
  )
  np.savez(
      str(POLICY_NPZ_PATH),
      obs_mean=obs_mean,
      obs_std=obs_std,
      w0=model.actor[0].weight.detach().cpu().numpy(),
      b0=model.actor[0].bias.detach().cpu().numpy(),
      w1=model.actor[2].weight.detach().cpu().numpy(),
      b1=model.actor[2].bias.detach().cpu().numpy(),
      w2=model.actor[4].weight.detach().cpu().numpy(),
      b2=model.actor[4].bias.detach().cpu().numpy(),
  )

  # Evaluate deterministically on 20 held-out seeds vs scripted 4-lane baseline.
  eval_seeds = list(range(100, 120))
  policy = NumpyWiperPolicy(POLICY_NPZ_PATH)
  rl_clearances = eval_rl_policy(policy, eval_seeds)
  scripted_clearances = eval_scripted_wiper(eval_seeds)

  summary = {
      'updates': updates,
      'total_env_steps': updates * batch_size,
      'wall_time_s': round(time.monotonic() - t0, 2),
      'eval_seeds': eval_seeds,
      'rl_mean_clearance': float(np.mean(rl_clearances)),
      'scripted_mean_clearance': float(np.mean(scripted_clearances)),
      'rl_per_seed': rl_clearances,
      'scripted_per_seed': scripted_clearances,
      'history': history,
  }
  with open(METRICS_JSON_PATH, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)

  print(
      f'\n[Eval 20 held-out seeds] RL PPO: {summary["rl_mean_clearance"] * 100:.1f}% '
      f'vs Scripted 4-lane: {summary["scripted_mean_clearance"] * 100:.1f}%'
  )
  return summary


def main() -> None:
  parser = argparse.ArgumentParser(description='RL Crumb Wiper Trainer & Eval')
  parser.add_argument('--train', action='store_true')
  parser.add_argument('--updates', type=int, default=32)
  parser.add_argument('--workers', type=int, default=8)
  args = parser.parse_args()
  if args.train:
    train_ppo(updates=args.updates, num_workers=args.workers)
  elif POLICY_NPZ_PATH.is_file():
    policy = NumpyWiperPolicy(POLICY_NPZ_PATH)
    clrs = eval_rl_policy(policy, list(range(100, 120)))
    print(f'RL PPO 20-seed clearance: {np.mean(clrs) * 100:.1f}%')
  else:
    print('No checkpoint found. Run with --train first.')


if __name__ == '__main__':
  main()
