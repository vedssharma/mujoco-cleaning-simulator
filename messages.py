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
"""Shared message definitions between sim_plugin.py and viewer_plugin.py."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfig(messages.Snapshot):
  """UI -> sim: kitchen layout seed and mess level."""

  seed: int = 0
  mess_level: int = 2  # 1 = Light, 2 = Moderate, 3 = Full Mess
  use_bin_lid: bool = True


@dataclasses.dataclass(frozen=True)
class ControllerConfig(messages.Snapshot):
  """UI -> sim: autonomous cleaning controller settings."""

  auto_clean: bool = True
  speed_scale: float = 1.0
  wipe_mode: str = 'rl'  # 'rl' or 'scripted'
  perception_mode: str = 'privileged'  # 'privileged' or 'vision'
  pip_mode: str = 'off'  # 'off', 'wrist', or 'overhead'


@dataclasses.dataclass(frozen=True)
class RestartCleanEvent(messages.Event):
  """UI -> sim: reset scene to initial messy state and restart cleaning."""


@dataclasses.dataclass(frozen=True)
class ResetRobotEvent(messages.Event):
  """UI -> sim: return robot arm to home pose without resetting objects."""


@dataclasses.dataclass(frozen=True)
class SkipItemEvent(messages.Event):
  """UI -> sim: skip the currently targeted messy item."""


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: write the current scene to scene.xml and show that file."""


@dataclasses.dataclass(frozen=True)
class InjectMessEvent(messages.Event):
  """UI -> sim: inject a sandbox mess event (nudge_item, spill_crumbs, remess_item)."""

  kind: str = 'nudge_item'


@dataclasses.dataclass(frozen=True)
class CameraFrameSnapshot(messages.Snapshot):
  """sim -> UI: live downscaled RGB frame for PiP preview."""

  width: int = 0
  height: int = 0
  rgb: bytes = b''
  label: str = ''
  seq: int = 0


@dataclasses.dataclass(frozen=True)
class CleaningTelemetry(messages.Snapshot):
  """sim -> UI: latest-wins summary of kitchen cleaning progress."""

  seed: int = 0
  mess_level: int = 2
  sim_time: float = 0.0
  phase: str = 'IDLE'
  target_item: str = ''
  status_text: str = 'Ready'
  trash_done: int = 0
  trash_total: int = 0
  dishes_done: int = 0
  dishes_total: int = 0
  pantry_done: int = 0
  pantry_total: int = 0
  crumbs_done: int = 0
  crumbs_total: int = 0
  progress: float = 0.0
  completed_at: float | None = None
  auto_clean: bool = True
  wipe_mode: str = 'rl'
  perception_mode: str = 'privileged'
  vision_mean_err_mm: float = 0.0
  contact_force_n: float = 0.0
  ee_err_mm: float = 0.0
  bin_lid_open: bool = False
  has_bin_lid: bool = True
