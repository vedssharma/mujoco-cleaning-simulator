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
"""Viewer-side Dear ImGui Studio plugin for the Panda kitchen cleanup."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio import ux
from mujoco.studio.app import plugins as app_plugins
from mujoco.studio.implot import implot

imgui = app_plugins.imgui

WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent
MESS_LABELS = ['Light (5 items)', 'Moderate (8 items)', 'Full Mess (10 items)']
WIPE_MODE_LABELS = ['RL (PPO)', 'Scripted Lanes']
WIPE_MODE_KEYS = ('rl', 'scripted')
PERCEPTION_LABELS = ['Privileged (Sim State)', 'Vision-Only (RGB)']
PERCEPTION_KEYS = ('privileged', 'vision')
CAMERA_LABELS = [
    'Free Orbit',
    'Kitchen Overview',
    'Overhead RGB',
    'Sink Close-Up',
    'Wrist Camera',
]
CAMERA_NAMES = (None, 'overview', 'top_down', 'sink_view', 'panda_wrist_camera')
PIP_LABELS = ['Off', 'Wrist Camera', 'Overhead RGB']
PIP_KEYS = ('off', 'wrist', 'overhead')
DEMO_PRESETS = (
    ('Quick Demo (Light)', 0, 0, 0, 0, True),
    ('Full Mess + RL', 1, 2, 0, 0, True),
    ('Vision-Only RGB', 0, 1, 0, 1, True),
    ('Scripted vs RL', 0, 1, 1, 0, True),
)
MAX_HISTORY = 200


def _is_public_demo() -> bool:
  return os.environ.get('PUBLIC_DEMO', '').strip().lower() in (
      '1',
      'true',
      'yes',
  )


def _short_path(path: pathlib.Path) -> str:
  home = pathlib.Path.home()
  return (
      '~/' + str(path.relative_to(home))
      if path.is_relative_to(home)
      else str(path)
  )


class ViewerPlugin(plugin.ViewerPlugin):
  """Kitchen Cleanup Studio Panel: scene generator, controller & telemetry."""

  seed: int = 0
  mess_idx: int = 1  # 0=Light, 1=Moderate, 2=Full Mess
  use_bin_lid: bool = True
  auto_clean: bool = True
  speed_scale: float = 1.0
  wipe_mode_idx: int = 0  # 0=rl, 1=scripted
  perception_idx: int = 0  # 0=privileged, 1=vision
  camera_idx: int = 0
  pending_camera_idx: int | None = None
  pip_idx: int = 0  # 0=off, 1=wrist, 2=overhead
  telemetry: user_messages.CleaningTelemetry = user_messages.CleaningTelemetry()
  window_open: bool = True

  model: mujoco.MjModel | None = None
  pip_frame: user_messages.CameraFrameSnapshot | None = None
  pip_tex_id: int = 0
  pip_uploaded_seq: int = -1
  hist_t: list[float] | None = None
  hist_force: list[float] | None = None
  hist_err: list[float] | None = None
  bench_cache: dict[str, Any] | None = None

  def _ensure_buffers(self) -> None:
    if self.hist_t is None:
      self.hist_t = []
    if self.hist_force is None:
      self.hist_force = []
    if self.hist_err is None:
      self.hist_err = []
    if self.bench_cache is None:
      self.bench_cache = self._load_benchmarks()

  def _load_benchmarks(self) -> dict[str, Any]:
    cache: dict[str, Any] = {}
    rl_path = WORKSPACE_DIR / 'checkpoints' / 'rl_wiper_metrics.json'
    rsi_path = WORKSPACE_DIR / 'checkpoints' / 'rsi_history.json'
    if rl_path.is_file():
      try:
        cache['rl'] = json.loads(rl_path.read_text(encoding='utf-8'))
      except Exception:
        pass
    if rsi_path.is_file():
      try:
        cache['rsi'] = json.loads(rsi_path.read_text(encoding='utf-8'))
      except Exception:
        pass
    return cache

  @messages.handler
  def on_model(self, event: messages.ModelEvent) -> None:
    self.model = event.model
    self._ensure_buffers()
    self.hist_t.clear()
    self.hist_force.clear()
    self.hist_err.clear()
    if self.camera_idx > 0:
      self.pending_camera_idx = self.camera_idx

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.CleaningTelemetry) -> None:
    self.telemetry = snapshot
    self._ensure_buffers()
    if self.hist_t and snapshot.sim_time + 1e-6 < self.hist_t[-1]:
      self.hist_t.clear()
      self.hist_force.clear()
      self.hist_err.clear()
    if not self.hist_t or (snapshot.sim_time - self.hist_t[-1]) >= 0.04:
      self.hist_t.append(float(snapshot.sim_time))
      self.hist_force.append(float(snapshot.contact_force_n))
      self.hist_err.append(float(snapshot.ee_err_mm))
      if len(self.hist_t) > MAX_HISTORY:
        del self.hist_t[0]
        del self.hist_force[0]
        del self.hist_err[0]

  @messages.handler
  def on_camera_frame(
      self, snapshot: user_messages.CameraFrameSnapshot
  ) -> None:
    self.pip_frame = snapshot

  @messages.handler
  def on_update(self, event: messages.UpdateEvent) -> None:
    del event
    if self.pending_camera_idx is not None and self.model is not None:
      idx = self.pending_camera_idx
      self.pending_camera_idx = None
      try:
        cam_name = CAMERA_NAMES[idx]
        if cam_name is None:
          ux.set_camera(self.model, self.viewer.camera, ux.TUMBLE_CAMERA_IDX)
        else:
          cam_id = mujoco.mj_name2id(
              self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name
          )
          if cam_id >= 0:
            ux.set_camera(self.model, self.viewer.camera, cam_id)
      except Exception:
        pass

    if (
        self.pip_idx > 0
        and self.pip_frame is not None
        and self.pip_frame.rgb
        and self.pip_frame.seq != self.pip_uploaded_seq
    ):
      try:
        self.pip_tex_id = self.viewer.upload_image(
            self.pip_tex_id,
            self.pip_frame.rgb,
            self.pip_frame.width,
            self.pip_frame.height,
            3,
        )
        self.pip_uploaded_seq = self.pip_frame.seq
      except Exception:
        pass

  def _send_scene_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.SceneConfig(
            seed=self.seed,
            mess_level=self.mess_idx + 1,
            use_bin_lid=self.use_bin_lid,
        )
    )

  def _send_controller_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.ControllerConfig(
            auto_clean=self.auto_clean,
            speed_scale=self.speed_scale,
            wipe_mode=WIPE_MODE_KEYS[self.wipe_mode_idx],
            perception_mode=PERCEPTION_KEYS[self.perception_idx],
            pip_mode=PIP_KEYS[self.pip_idx],
        )
    )

  def _build_demo_presets_gui(self) -> None:
    if not imgui.CollapsingHeader(
        'Demo Presets###DemoPresetsHeader',
        int(imgui.TreeNodeFlags.DefaultOpen),
    ):
      return
    table_flags = (
        int(imgui.TableFlags.SizingStretchSame)
        | int(imgui.TableFlags.NoPadOuterX)
    )
    if imgui.BeginTable('##presets_table', 2, table_flags):
      try:
        for i, (label, p_seed, p_mess, p_wipe, p_perc, p_lid) in enumerate(
            DEMO_PRESETS
        ):
          if i % 2 == 0:
            imgui.TableNextRow()
          imgui.TableNextColumn()
          if imgui.Button(f'{label}###PresetBtn{i}', imgui.Vec2(-1.0, 0.0)):
            self.seed = p_seed
            self.mess_idx = p_mess
            self.wipe_mode_idx = p_wipe
            self.perception_idx = p_perc
            self.use_bin_lid = p_lid
            self.auto_clean = True
            self._send_scene_config()
            self._send_controller_config()
      finally:
        imgui.EndTable()

  def _build_scene_controls_gui(self) -> None:
    imgui.TextUnformatted('Scene & Camera Setup')
    table_flags = (
        int(imgui.TableFlags.SizingStretchProp)
        | int(imgui.TableFlags.NoPadOuterX)
    )
    if imgui.BeginTable('##scene_setup_table', 2, table_flags):
      try:
        imgui.TableSetupColumn('Label', int(imgui.TableColumnFlags.WidthFixed))
        imgui.TableSetupColumn(
            'Control', int(imgui.TableColumnFlags.WidthStretch)
        )

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Seed:')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        seed_changed, next_seed = imgui.InputInt('##seed', self.seed)
        if seed_changed:
          self.seed = max(0, next_seed)
          self._send_scene_config()

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Mess Level:')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        mess_changed, next_idx = imgui.Combo(
            '##mess_level', self.mess_idx, MESS_LABELS
        )
        if mess_changed:
          self.mess_idx = next_idx
          self._send_scene_config()

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Hinged Bin Lid:')
        imgui.TableNextColumn()
        lid_changed, next_lid = imgui.Checkbox('##use_bin_lid', self.use_bin_lid)
        if lid_changed:
          self.use_bin_lid = next_lid
          self._send_scene_config()

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Camera View:')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        cam_changed, next_cam = imgui.Combo(
            '##camera_view', self.camera_idx, CAMERA_LABELS
        )
        if cam_changed:
          self.camera_idx = next_cam
          self.pending_camera_idx = next_cam

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Camera PiP:')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        pip_changed, next_pip = imgui.Combo(
            '##camera_pip', self.pip_idx, PIP_LABELS
        )
        if pip_changed:
          self.pip_idx = next_pip
          if next_pip == 0:
            self.pip_frame = None
          self._send_controller_config()
      finally:
        imgui.EndTable()

    if imgui.Button('New Random Mess###NewRandomMessBtn'):
      self.seed += 1
      self._send_scene_config()
    imgui.SameLine()
    if imgui.Button('Rebuild Kitchen###RebuildKitchenBtn'):
      self._send_scene_config()

  def _build_sandbox_gui(self) -> None:
    imgui.TextUnformatted('Interactive Sandbox (Mess It Up!)')
    table_flags = (
        int(imgui.TableFlags.SizingStretchSame)
        | int(imgui.TableFlags.NoPadOuterX)
    )
    if imgui.BeginTable('##sandbox_table', 3, table_flags):
      try:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        if imgui.Button('Nudge Item###NudgeItemBtn', imgui.Vec2(-1.0, 0.0)):
          self.viewer.send_to_sim(
              user_messages.InjectMessEvent(kind='nudge_item')
          )
        imgui.TableNextColumn()
        if imgui.Button('Spill Crumbs###SpillCrumbsBtn', imgui.Vec2(-1.0, 0.0)):
          self.viewer.send_to_sim(
              user_messages.InjectMessEvent(kind='spill_crumbs')
          )
        imgui.TableNextColumn()
        if imgui.Button('Re-Mess Item###RemessItemBtn', imgui.Vec2(-1.0, 0.0)):
          self.viewer.send_to_sim(
              user_messages.InjectMessEvent(kind='remess_item')
          )
      finally:
        imgui.EndTable()

  def _build_robot_controls_gui(self) -> None:
    imgui.TextUnformatted('Robot Controller')
    table_flags = (
        int(imgui.TableFlags.SizingStretchProp)
        | int(imgui.TableFlags.NoPadOuterX)
    )
    if imgui.BeginTable('##robot_control_table', 2, table_flags):
      try:
        imgui.TableSetupColumn('Label', int(imgui.TableColumnFlags.WidthFixed))
        imgui.TableSetupColumn('Control', int(imgui.TableColumnFlags.WidthStretch))

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Auto-Clean:')
        imgui.TableNextColumn()
        auto_changed, next_auto = imgui.Checkbox('##auto_clean', self.auto_clean)
        if auto_changed:
          self.auto_clean = next_auto
          self._send_controller_config()

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Speed:')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        spd_changed, next_spd = imgui.SliderFloat(
            '##speed', self.speed_scale, 0.5, 2.0, '%.2fx'
        )
        if spd_changed:
          self.speed_scale = next_spd
          self._send_controller_config()

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Wipe Policy:')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        wipe_changed, next_wipe = imgui.Combo(
            '##wipe_mode', self.wipe_mode_idx, WIPE_MODE_LABELS
        )
        if wipe_changed:
          self.wipe_mode_idx = next_wipe
          self._send_controller_config()

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted('Perception:')
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        perc_changed, next_perc = imgui.Combo(
            '##perception_mode', self.perception_idx, PERCEPTION_LABELS
        )
        if perc_changed:
          self.perception_idx = next_perc
          self._send_controller_config()
      finally:
        imgui.EndTable()

    if imgui.Button('Restart Cleaning###RestartCleaningBtn'):
      self.auto_clean = True
      self.viewer.send_to_sim(user_messages.RestartCleanEvent())
    imgui.SameLine()
    if imgui.Button('Reset Arm###ResetArmBtn'):
      self.viewer.send_to_sim(user_messages.ResetRobotEvent())
    imgui.SameLine()
    if imgui.Button('Skip Item###SkipItemBtn'):
      self.viewer.send_to_sim(user_messages.SkipItemEvent())

  def _build_progress_gui(self) -> None:
    t = self.telemetry
    imgui.TextUnformatted('Cleaning Progress')
    pct = int(round(100.0 * t.progress))
    imgui.ProgressBar(t.progress, imgui.Vec2(-1.0, 0.0), f'{pct}% Cleaned')
    imgui.TextUnformatted(f'Phase: {t.phase}')
    if t.target_item:
      imgui.TextUnformatted(f'Target: {t.target_item}')
    imgui.TextUnformatted(f'Status: {t.status_text}')

    table_flags = (
        int(imgui.TableFlags.BordersInnerH)
        | int(imgui.TableFlags.SizingStretchProp)
        | int(imgui.TableFlags.NoPadOuterX)
    )
    if imgui.BeginTable('##progress_table', 2, table_flags):
      try:
        imgui.TableSetupColumn('Metric', int(imgui.TableColumnFlags.WidthStretch))
        imgui.TableSetupColumn('Value', int(imgui.TableColumnFlags.WidthFixed))

        rows = [
            ('Trash Binned', f'{t.trash_done} / {t.trash_total}'),
            ('Dishes in Sink', f'{t.dishes_done} / {t.dishes_total}'),
            ('Pantry Organized', f'{t.pantry_done} / {t.pantry_total}'),
            ('Crumbs Swept', f'{t.crumbs_done} / {t.crumbs_total}'),
            ('Contact Force', f'{t.contact_force_n:.1f} N'),
            ('EE Tracking Err', f'{t.ee_err_mm:.1f} mm'),
            (
                'Elapsed Time',
                f'{t.completed_at:.1f} s (done)'
                if t.completed_at is not None
                else f'{t.sim_time:.1f} s',
            ),
        ]
        if t.has_bin_lid:
          rows.append(('Bin Lid', 'Open' if t.bin_lid_open else 'Closed'))
        if t.perception_mode == 'vision':
          rows.append(('Vision Err', f'{t.vision_mean_err_mm:.1f} mm'))
        for label, val in rows:
          imgui.TableNextRow()
          imgui.TableNextColumn()
          imgui.TextUnformatted(label)
          imgui.TableNextColumn()
          imgui.TextUnformatted(val)
      finally:
        imgui.EndTable()

  def _build_pip_gui(self) -> None:
    if self.pip_idx <= 0:
      return
    imgui.Separator()
    if self.pip_tex_id > 0 and self.pip_frame is not None:
      imgui.TextUnformatted(f'PiP: {self.pip_frame.label}')
      imgui.Image(self.pip_tex_id, imgui.Vec2(240.0, 180.0))
    else:
      imgui.TextUnformatted('PiP: Waiting for camera frame...')

  def _build_telemetry_plots_gui(self) -> None:
    if not imgui.CollapsingHeader('Live Telemetry###TelemetryHeader'):
      return
    self._ensure_buffers()
    xs = self.hist_t or []
    yf = self.hist_force or []
    ye = self.hist_err or []
    if len(xs) < 2:
      imgui.TextUnformatted('Collecting force & tracking samples...')
      return
    t_min = xs[0]
    t_max = max(xs[-1], t_min + 1.0)
    y_max = max(25.0, max(yf) * 1.15, max(ye) * 1.15)
    if implot.BeginPlot('##force_err_plot', imgui.Vec2(-1.0, 145.0)):
      try:
        implot.SetupAxes('Sim Time (s)', 'Force (N) / Err (mm)')
        implot.SetupAxesLimits(
            t_min, t_max, 0.0, y_max, int(implot.Cond.Always)
        )
        implot.PlotLine('Contact (N)', xs, yf)
        implot.PlotLine('EE Err (mm)', xs, ye)
      finally:
        implot.EndPlot()

  def _build_benchmarks_gui(self) -> None:
    if not imgui.CollapsingHeader('RL & RSI Benchmarks###BenchmarksHeader'):
      return
    self._ensure_buffers()
    cache = self.bench_cache or {}
    rl = cache.get('rl', {})
    rsi = cache.get('rsi', {})
    cmp_val = rsi.get('final_val_comparison', {})

    rows: list[tuple[str, str]] = []
    if rl:
      rl_pct = 100.0 * float(rl.get('rl_mean_clearance', 0.0))
      sc_pct = 100.0 * float(rl.get('scripted_mean_clearance', 0.0))
      rows.append(('RL PPO Wipe', f'{rl_pct:.1f}% vs {sc_pct:.1f}% scripted'))
      rows.append(
          (
              'PPO Training',
              f"{rl.get('updates', 0)} updates / {rl.get('total_env_steps', 0):,} steps",
          )
      )
    if cmp_val:
      b_s = float(cmp_val.get('baseline_mean_score', 0.0))
      c_s = float(cmp_val.get('candidate_mean_score', 0.0))
      b_sr = 100.0 * float(cmp_val.get('baseline_success_rate', 0.0))
      c_sr = 100.0 * float(cmp_val.get('candidate_success_rate', 0.0))
      rows.append(('RSI Gauntlet Score', f'{b_s:.3f} -> {c_s:.3f}'))
      rows.append(('Full Clean SR', f'{b_sr:.1f}% -> {c_sr:.1f}%'))
      rows.append(
          (
              'CRN W/L/T',
              f"{cmp_val.get('wins', 0)}/{cmp_val.get('losses', 0)}/{cmp_val.get('ties', 0)} (p={float(cmp_val.get('p_value', 1.0)):.3f})",
          )
      )
    if not rows:
      imgui.TextUnformatted('No checkpoint metrics found.')
      return

    table_flags = (
        int(imgui.TableFlags.BordersInnerH)
        | int(imgui.TableFlags.SizingStretchProp)
        | int(imgui.TableFlags.NoPadOuterX)
    )
    if imgui.BeginTable('##bench_table', 2, table_flags):
      try:
        imgui.TableSetupColumn('Benchmark', int(imgui.TableColumnFlags.WidthStretch))
        imgui.TableSetupColumn('Result', int(imgui.TableColumnFlags.WidthFixed))
        for label, val in rows:
          imgui.TableNextRow()
          imgui.TableNextColumn()
          imgui.TextUnformatted(label)
          imgui.TableNextColumn()
          imgui.TextUnformatted(val)
      finally:
        imgui.EndTable()

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.window_open:
      return
    expanded, self.window_open = imgui.Begin(
        'Kitchen Cleanup###KitchenCleanupWindow', self.window_open
    )
    try:
      if not expanded:
        return
      public_mode = _is_public_demo()
      if not public_mode:
        imgui.TextUnformatted(f'Workspace: {_short_path(WORKSPACE_DIR)}')
        imgui.SetItemTooltip(
            'Edit kitchen_scene.py, robot_controller.py,\n'
            'or plugins to hot-reload live.'
        )
      champ_path = WORKSPACE_DIR / 'checkpoints' / 'champion_params.json'
      imgui.TextUnformatted(
          'Params: RSI Champion (T0-T3)'
          if champ_path.is_file()
          else 'Params: Default'
      )
      imgui.Separator()
      self._build_demo_presets_gui()
      imgui.Separator()
      self._build_scene_controls_gui()
      imgui.Separator()
      self._build_sandbox_gui()
      imgui.Separator()
      self._build_robot_controls_gui()
      imgui.Separator()
      self._build_progress_gui()
      self._build_pip_gui()
      imgui.Separator()
      self._build_telemetry_plots_gui()
      self._build_benchmarks_gui()
      if not public_mode:
        imgui.Separator()
        if imgui.Button('Bake to scene.xml###BakeSceneBtn'):
          self.viewer.send_to_sim(user_messages.BakeEvent())
        imgui.SetItemTooltip(
            'Export the current Python scene to scene.xml.\n'
            'Live UI scene controls stop rebuilding once baked.'
        )
    finally:
      imgui.End()
