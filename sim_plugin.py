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
"""Simulation-side Studio plugin for the Panda messy kitchen cleanup."""

from __future__ import annotations

import importlib
import os
import time

import kitchen_scene
import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np
import rl_wiper
import robot_controller
import vision_perception

SCENE_XML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'scene.xml'
)


def _set_panda_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
  """Positions Panda arm at HOME_Q with open fingers and matching controls."""
  for name, qval in zip(robot_controller.ARM_JOINT_NAMES, robot_controller.HOME_Q):
    data.joint(name).qpos[0] = float(qval)
  data.joint('panda_finger_joint1').qpos[0] = 0.04
  data.joint('panda_finger_joint2').qpos[0] = 0.04
  for name, qval in zip(
      robot_controller.ARM_ACTUATOR_NAMES, robot_controller.HOME_Q
  ):
    data.actuator(name).ctrl[0] = float(qval)
  data.actuator(robot_controller.GRIPPER_ACTUATOR_NAME).ctrl[0] = (
      robot_controller.GRIPPER_OPEN
  )
  mujoco.mj_forward(model, data)


class SimPlugin(plugin.SimPlugin):
  """Builds the messy kitchen MjSpec and runs the autonomous cleanup controller."""

  # Class-level defaults survive --hot_reload swaps cleanly.
  seed: int = 0
  mess_level: int = 2
  use_bin_lid: bool = True
  auto_clean: bool = True
  speed_scale: float = 1.0
  wipe_mode: str = 'rl'
  perception_mode: str = 'privileged'
  pip_mode: str = 'off'

  spec: mujoco.MjSpec | None = None
  model_ref: mujoco.MjModel | None = None
  scene_info: kitchen_scene.KitchenSceneInfo | None = None
  controller: robot_controller.KitchenCleaningController | None = None
  localizer: vision_perception.VisionLocalizer | None = None
  pip_renderer: mujoco.Renderer | None = None
  pip_disabled: bool = False
  pip_seq: int = 0
  last_pip_wall: float = 0.0
  reset_requested: bool = True
  home_requested: bool = False
  skip_requested: bool = False
  pending_mess_kind: str | None = None
  last_telemetry_wall: float = 0.0

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.spec, self.scene_info = kitchen_scene.build_kitchen_spec(
        seed=self.seed,
        mess_level=self.mess_level,
        use_bin_lid=self.use_bin_lid,
    )
    self.handle.set_model(
        self.spec,
        watch=[
            kitchen_scene.__file__,
            rl_wiper.__file__,
            robot_controller.__file__,
            vision_perception.__file__,
            str(kitchen_scene.PANDA_XML),
        ],
    )
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    self.model_ref = event.model
    if self.scene_info is None:
      _, self.scene_info = kitchen_scene.build_kitchen_spec(
          seed=self.seed,
          mess_level=self.mess_level,
          use_bin_lid=self.use_bin_lid,
      )
    if self.reset_requested:
      self.reset_requested = False
      mujoco.mj_resetData(event.model, event.data)
      _set_panda_home(event.model, event.data)
    if self.pip_renderer is not None:
      try:
        self.pip_renderer.close()
      except Exception:
        pass
      self.pip_renderer = None
    self.pip_disabled = False
    if self.localizer is not None:
      try:
        self.localizer.close()
      except Exception:
        pass
      self.localizer = None
    active_mode = self.perception_mode
    if active_mode == 'vision':
      try:
        self.localizer = vision_perception.VisionLocalizer(event.model)
      except Exception:
        self.localizer = None
        active_mode = 'privileged'
    self.controller = robot_controller.KitchenCleaningController(
        event.model,
        event.data,
        self.scene_info,
        perception_mode=active_mode,
        localizer=self.localizer,
    )
    self._publish_telemetry(event.model, event.data, force=True)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      importlib.reload(kitchen_scene)
      importlib.reload(rl_wiper)
      importlib.reload(vision_perception)
      importlib.reload(robot_controller)
      self.handle.reload()

  @messages.handler
  def on_scene_config(self, snapshot: user_messages.SceneConfig) -> None:
    self.seed = snapshot.seed
    self.mess_level = snapshot.mess_level
    self.use_bin_lid = snapshot.use_bin_lid
    self.reset_requested = True
    self.handle.reload()

  @messages.handler
  def on_controller_config(
      self, snapshot: user_messages.ControllerConfig
  ) -> None:
    mode_changed = snapshot.perception_mode != self.perception_mode
    self.auto_clean = snapshot.auto_clean
    self.speed_scale = snapshot.speed_scale
    self.wipe_mode = snapshot.wipe_mode
    self.perception_mode = snapshot.perception_mode
    self.pip_mode = snapshot.pip_mode
    if mode_changed:
      self.reset_requested = True
      self.handle.reload()

  @messages.handler
  def on_restart_clean(self, event: user_messages.RestartCleanEvent) -> None:
    del event
    self.reset_requested = True
    self.auto_clean = True
    self.handle.reload()

  @messages.handler
  def on_reset_robot(self, event: user_messages.ResetRobotEvent) -> None:
    del event
    self.home_requested = True

  @messages.handler
  def on_skip_item(self, event: user_messages.SkipItemEvent) -> None:
    del event
    self.skip_requested = True

  @messages.handler
  def on_inject_mess(self, event: user_messages.InjectMessEvent) -> None:
    self.pending_mess_kind = event.kind

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    with open(SCENE_XML, 'w', encoding='utf-8') as f:
      f.write(self.spec.to_xml())
    self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

  def _apply_mess_injection(
      self, model: mujoco.MjModel, data: mujoco.MjData, kind: str
  ) -> None:
    """Applies interactive sandbox perturbations on the sim thread."""
    if self.scene_info is None or self.controller is None:
      return
    rng = np.random.default_rng()
    cz = kitchen_scene.COUNTER_Z

    if kind == 'nudge_item' and self.scene_info.items:
      item = self.scene_info.items[int(rng.integers(0, len(self.scene_info.items)))]
      jnt = model.body(item.name).jntadr[0]
      if jnt >= 0 and model.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE:
        dof = model.jnt_dofadr[jnt]
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        data.qvel[dof] += 0.45 * np.cos(ang)
        data.qvel[dof + 1] += 0.45 * np.sin(ang)
        data.qvel[dof + 2] += 0.25
        self.controller.status_text = f'Nudged {item.name.replace("_", " ")}'

    elif kind == 'spill_crumbs' and self.scene_info.crumb_names:
      for name in self.scene_info.crumb_names:
        jnt = model.body(name).jntadr[0]
        if jnt >= 0 and model.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE:
          qadr = model.jnt_qposadr[jnt]
          dof = model.jnt_dofadr[jnt]
          cx = float(rng.uniform(0.25, 0.43))
          cy = float(rng.uniform(-0.14, 0.08))
          data.qpos[qadr : qadr + 7] = [cx, cy, cz + 0.008, 1.0, 0.0, 0.0, 0.0]
          data.qvel[dof : dof + 6] = 0.0
      self.controller._sponge_picked = False
      self.controller._vision_wipe_passes = 0
      self.controller.completed_at = None
      if self.controller.phase in ('DONE', 'RETURNING_HOME'):
        self.controller.phase = 'IDLE'
      self.controller.status_text = 'Spilled fresh crumbs on counter'

    elif kind == 'remess_item' and self.scene_info.items:
      candidates = [
          it
          for it in self.scene_info.items
          if robot_controller._is_item_done(it, data.body(it.name).xpos)
      ]
      if not candidates:
        candidates = list(self.scene_info.items)
      item = candidates[int(rng.integers(0, len(candidates)))]
      jnt = model.body(item.name).jntadr[0]
      if jnt >= 0 and model.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE:
        qadr = model.jnt_qposadr[jnt]
        dof = model.jnt_dofadr[jnt]
        rx = float(rng.uniform(0.24, 0.44))
        ry = float(rng.uniform(-0.18, 0.12))
        data.qpos[qadr : qadr + 7] = [rx, ry, cz + 0.055, 1.0, 0.0, 0.0, 0.0]
        data.qvel[dof : dof + 6] = 0.0
      self.controller._skipped.discard(item.name)
      self.controller._item_idx = 0
      self.controller._retries = 0
      self.controller._lid_open_attempts = 0
      self.controller._lid_closed_after_trash = False
      self.controller.completed_at = None
      if self.controller.perception_mode == 'vision':
        self.controller._vision_scanned = False
      if self.controller.phase in ('DONE', 'RETURNING_HOME'):
        self.controller.phase = 'IDLE'
      self.controller.status_text = f'Placed {item.name.replace("_", " ")} back on counter'

    mujoco.mj_forward(model, data)

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    if self.controller is None:
      return
    model = event.model if hasattr(event, 'model') else self.model_ref
    if self.pending_mess_kind is not None and model is not None:
      kind = self.pending_mess_kind
      self.pending_mess_kind = None
      self._apply_mess_injection(model, event.data, kind)
    if self.home_requested:
      self.home_requested = False
      self.controller.request_home(event.data)
    if self.skip_requested:
      self.skip_requested = False
      self.controller.skip_current(event.data)
    self.controller.step(
        event.data,
        auto_clean=self.auto_clean,
        speed_scale=self.speed_scale,
        wipe_mode=self.wipe_mode,
    )

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    model = event.model if hasattr(event, 'model') else self.model_ref
    self._publish_telemetry(model, event.data, force=False)
    if model is not None:
      self._publish_pip_frame(model, event.data)

  def _compute_contact_force_n(
      self, model: mujoco.MjModel | None, data: mujoco.MjData
  ) -> float:
    if model is None or data.ncon <= 0:
      return 0.0
    max_fn = 0.0
    buf = np.zeros(6, dtype=np.float64)
    for i in range(int(data.ncon)):
      mujoco.mj_contactForce(model, data, i, buf)
      fn = float(abs(buf[0]))
      if fn > max_fn and fn < 1e4:
        max_fn = fn
    return max_fn

  def _publish_pip_frame(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    if self.pip_mode == 'off' or self.pip_disabled:
      return
    now = time.monotonic()
    if (now - self.last_pip_wall) < 0.20:
      return
    self.last_pip_wall = now
    try:
      if self.pip_renderer is None:
        self.pip_renderer = mujoco.Renderer(model, height=180, width=240)
      cam_name = (
          'panda_wrist_camera' if self.pip_mode == 'wrist' else 'top_down'
      )
      self.pip_renderer.update_scene(data, camera=cam_name)
      img = self.pip_renderer.render()
      if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
      rgb = np.ascontiguousarray(img[:, :, :3]).tobytes()
      self.pip_seq += 1
      label = (
          'Wrist Camera (RGB)'
          if self.pip_mode == 'wrist'
          else 'Overhead RGB Scan'
      )
      self.handle.send_to_viewer(
          user_messages.CameraFrameSnapshot(
              width=240,
              height=180,
              rgb=rgb,
              label=label,
              seq=self.pip_seq,
          )
      )
    except Exception:
      self.pip_disabled = True

  def _publish_telemetry(
      self,
      model: mujoco.MjModel | None,
      data: mujoco.MjData,
      force: bool = False,
  ) -> None:
    if self.controller is None:
      return
    now = time.monotonic()
    if not force and (now - self.last_telemetry_wall) < 0.05:
      return
    self.last_telemetry_wall = now
    report = self.controller.evaluate_progress(data)
    ee_pos = data.site_xpos[self.controller._site_id]
    ee_err_mm = float(
        1000.0 * np.linalg.norm(self.controller._goal_pos - ee_pos)
    )
    contact_force_n = self._compute_contact_force_n(model, data)
    has_lid = bool(self.scene_info and self.scene_info.has_bin_lid)
    bin_lid_open = False
    if has_lid:
      try:
        bin_lid_open = float(data.joint('trash_bin_lid_hinge').qpos[0]) > 0.6
      except Exception:
        bin_lid_open = False
    self.handle.send_to_viewer(
        user_messages.CleaningTelemetry(
            seed=self.seed,
            mess_level=self.mess_level,
            sim_time=float(data.time),
            phase=self.controller.phase,
            target_item=self.controller.target_item,
            status_text=self.controller.status_text,
            trash_done=report.trash_done,
            trash_total=report.trash_total,
            dishes_done=report.dishes_done,
            dishes_total=report.dishes_total,
            pantry_done=report.pantry_done,
            pantry_total=report.pantry_total,
            crumbs_done=report.crumbs_done,
            crumbs_total=report.crumbs_total,
            progress=report.progress,
            completed_at=self.controller.completed_at,
            auto_clean=self.auto_clean,
            wipe_mode=self.wipe_mode,
            perception_mode=self.controller.perception_mode,
            vision_mean_err_mm=self.controller.vision_mean_err_mm,
            contact_force_n=contact_force_n,
            ee_err_mm=ee_err_mm,
            bin_lid_open=bin_lid_open,
            has_bin_lid=has_lid,
        )
    )
