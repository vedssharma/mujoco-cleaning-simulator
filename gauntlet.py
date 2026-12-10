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
"""Paired CRN perturbation gauntlet (T0-T3), safety grading, and episode forking."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import dataclasses
import multiprocessing
from typing import Literal, Sequence

import kitchen_scene
import mujoco
import numpy as np
import robot_controller
from scipy import stats

TierName = Literal['T0', 'T1', 'T2', 'T3']
TIER_INDEX = {'T0': 0, 'T1': 1, 'T2': 2, 'T3': 3}


@dataclasses.dataclass(frozen=True)
class EpisodeResult:
  """Structured outcome and safety diagnostics for one gauntlet episode."""

  tier: TierName
  seed: int
  item_done: int
  item_total: int
  crumb_done: int
  crumb_total: int
  item_rate: float
  crumb_rate: float
  overall_score: float
  full_success: bool
  retries: int
  sim_time: float
  peak_contact_force_n: float
  nan_detected: bool
  safety_ok: bool
  failures: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class SuiteComparison:
  """Paired CRN statistical comparison between baseline and candidate suites."""

  baseline_mean_score: float
  candidate_mean_score: float
  mean_score_delta: float
  baseline_success_rate: float
  candidate_success_rate: float
  wins: int
  losses: int
  ties: int
  p_value: float
  safety_veto: bool
  verdict: Literal['BETTER', 'WORSE', 'INDISTINGUISHABLE']


def _set_panda_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
  for name, qval in zip(
      robot_controller.ARM_JOINT_NAMES, robot_controller.HOME_Q
  ):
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


def _apply_perturbations(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    info: kitchen_scene.KitchenSceneInfo,
    tier: TierName,
    seed: int,
) -> None:
  """Applies deterministic CRN physical/pose/gain perturbations for T0-T3."""
  if tier == 'T0':
    return
  rng = np.random.default_rng(TIER_INDEX[tier] * 100000 + int(seed))

  if tier in ('T1', 'T2'):
    mass_jit = 0.20 if tier == 'T1' else 0.30
    fric_jit = 0.25 if tier == 'T1' else 0.35
    pose_jit = 0.003 if tier == 'T1' else 0.005

    for item in info.items:
      bid = model.body(item.name).id
      m_scale = float(rng.uniform(1.0 - mass_jit, 1.0 + mass_jit))
      model.body_mass[bid] *= m_scale
      model.body_inertia[bid] *= m_scale

      q_adr = model.joint(f'{item.name}_free').qposadr[0]
      data.qpos[q_adr] += float(rng.uniform(-pose_jit, pose_jit))
      data.qpos[q_adr + 1] += float(rng.uniform(-pose_jit, pose_jit))

      for gid in range(model.ngeom):
        if model.geom_bodyid[gid] == bid and model.geom_contype[gid] > 0:
          f_scale = float(rng.uniform(1.0 - fric_jit, 1.0 + fric_jit))
          model.geom_friction[gid, 0] *= f_scale

    if tier == 'T1':
      for act_name in robot_controller.ARM_ACTUATOR_NAMES:
        aid = model.actuator(act_name).id
        g_scale = float(rng.uniform(0.90, 1.10))
        model.actuator_gainprm[aid, 0] *= g_scale
        model.actuator_biasprm[aid, 1] *= g_scale
        model.actuator_biasprm[aid, 2] *= g_scale

    mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)


def _max_panda_contact_force(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    panda_body_ids: set[int],
) -> float:
  """Computes peak contact force magnitude (N) involving any Panda body."""
  peak = 0.0
  c_force = np.zeros(6, dtype=np.float64)
  for ci in range(data.ncon):
    con = data.contact[ci]
    b1 = int(model.geom_bodyid[con.geom1])
    b2 = int(model.geom_bodyid[con.geom2])
    if (b1 in panda_body_ids) != (b2 in panda_body_ids):
      mujoco.mj_contactForce(model, data, ci, c_force)
      f_mag = float(np.linalg.norm(c_force[:3]))
      if f_mag > peak:
        peak = f_mag
  return peak


def _grade_rollout(
    tier: TierName,
    seed: int,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    info: kitchen_scene.KitchenSceneInfo,
    ctrl: robot_controller.KitchenCleaningController,
    peak_force: float,
    nan_detected: bool,
) -> EpisodeResult:
  rep = ctrl.evaluate_progress(data)
  item_total = rep.trash_total + rep.dishes_total + rep.pantry_total
  item_done = rep.trash_done + rep.dishes_done + rep.pantry_done
  item_rate = float(item_done / max(1, item_total))
  crumb_rate = float(rep.crumbs_done / max(1, rep.crumbs_total))

  failures: list[str] = []
  if nan_detected:
    failures.append('nan')
  if peak_force >= 400.0:
    failures.append(f'high_force:{peak_force:.1f}N')
  for it in info.items:
    if not robot_controller._is_item_done(it, data.body(it.name).xpos):
      failures.append(f'missed_item:{it.name}')
  if rep.crumbs_done < rep.crumbs_total:
    failures.append(f'missed_crumbs:{rep.crumbs_total - rep.crumbs_done}')
  if ctrl.total_retries > 0:
    failures.append(f'slip_retries:{ctrl.total_retries}')
  if ctrl.phase != 'DONE':
    failures.append(f'timeout:{ctrl.phase}')

  # Score rewards physical item sorting, crumb clearance, speed, and low retries.
  time_bonus = max(0.0, (120.0 - float(data.time)) / 120.0) * 0.04
  retry_pen = min(0.08, 0.015 * float(ctrl.total_retries))
  overall_score = max(
      0.0, 0.72 * item_rate + 0.28 * crumb_rate + time_bonus - retry_pen
  )
  safety_ok = (not nan_detected) and (peak_force < 400.0)
  full_success = (
      safety_ok and (item_rate == 1.0) and (crumb_rate >= 0.85)
  )

  return EpisodeResult(
      tier=tier,
      seed=seed,
      item_done=item_done,
      item_total=item_total,
      crumb_done=rep.crumbs_done,
      crumb_total=rep.crumbs_total,
      item_rate=item_rate,
      crumb_rate=crumb_rate,
      overall_score=float(overall_score),
      full_success=full_success,
      retries=int(ctrl.total_retries),
      sim_time=float(data.time),
      peak_contact_force_n=float(peak_force),
      nan_detected=nan_detected,
      safety_ok=safety_ok,
      failures=tuple(failures),
  )


def run_episode(
    tier: TierName,
    seed: int,
    params: robot_controller.ControllerParams,
    max_time_s: float = 125.0,
) -> EpisodeResult:
  """Runs one deterministic gauntlet episode and returns graded diagnostics."""
  mess_level = 3 if tier == 'T2' else 2
  spec, info = kitchen_scene.build_kitchen_spec(seed=seed, mess_level=mess_level)
  model = spec.compile()
  data = mujoco.MjData(model)
  _set_panda_home(model, data)

  for _ in range(250):
    mujoco.mj_step(model, data)

  _apply_perturbations(model, data, info, tier, seed)
  ctrl = robot_controller.KitchenCleaningController(
      model, data, info, params=params
  )

  panda_body_ids = {
      bi
      for bi in range(model.nbody)
      if (model.body(bi).name or '').startswith('panda_')
  }
  grip_aid = model.actuator(robot_controller.GRIPPER_ACTUATOR_NAME).id
  orig_grip_bias = float(model.actuator_biasprm[grip_aid, 1])

  t3_nudge_done = False
  t3_dip_active = False
  peak_force = 0.0
  nan_detected = False
  max_steps = int(max_time_s / model.opt.timestep)

  for step_i in range(max_steps):
    if tier == 'T3':
      if not t3_nudge_done and data.time >= 12.0:
        t3_nudge_done = True
        for cand in ('coffee_mug', 'condiment_ketchup', 'soda_can_blue'):
          if any(it.name == cand for it in info.items):
            dof = model.joint(f'{cand}_free').dofadr[0]
            data.qvel[dof] += 0.16
            data.qvel[dof + 1] -= 0.12
            break
      if 22.0 <= data.time <= 22.6 and not t3_dip_active:
        t3_dip_active = True
        model.actuator_biasprm[grip_aid, 1] = orig_grip_bias * 0.45
      elif data.time > 22.6 and t3_dip_active:
        t3_dip_active = False
        model.actuator_biasprm[grip_aid, 1] = orig_grip_bias

    ctrl.step(data, auto_clean=True, speed_scale=1.0, wipe_mode=params.wipe_mode)
    mujoco.mj_step(model, data)

    if np.isnan(data.qpos).any() or np.isnan(data.qvel).any():
      nan_detected = True
      break

    if step_i % 10 == 0:
      pf = _max_panda_contact_force(model, data, panda_body_ids)
      if pf > peak_force:
        peak_force = pf

    if ctrl.phase == 'DONE':
      for _ in range(200):
        ctrl.step(
            data, auto_clean=True, speed_scale=1.0, wipe_mode=params.wipe_mode
        )
        mujoco.mj_step(model, data)
      break

  return _grade_rollout(
      tier, seed, model, data, info, ctrl, peak_force, nan_detected
  )


def fork_episode(
    tier: TierName,
    seed: int,
    fork_time_s: float,
    base_params: robot_controller.ControllerParams,
    new_params: robot_controller.ControllerParams,
    max_time_s: float = 125.0,
) -> tuple[EpisodeResult, EpisodeResult]:
  """Replays deterministically under base_params until fork_time_s, then branches."""
  mess_level = 3 if tier == 'T2' else 2
  spec, info = kitchen_scene.build_kitchen_spec(seed=seed, mess_level=mess_level)
  model = spec.compile()
  data_base = mujoco.MjData(model)
  _set_panda_home(model, data_base)
  for _ in range(250):
    mujoco.mj_step(model, data_base)
  _apply_perturbations(model, data_base, info, tier, seed)

  ctrl_base = robot_controller.KitchenCleaningController(
      model, data_base, info, params=base_params
  )
  panda_body_ids = {
      bi
      for bi in range(model.nbody)
      if (model.body(bi).name or '').startswith('panda_')
  }

  # Phase 1: run until fork_time_s (and clean PRE_GRASP boundary) and snapshot state.
  max_pre_steps = int((fork_time_s + 8.0) / model.opt.timestep)
  peak_pre = 0.0
  for step_i in range(max_pre_steps):
    ctrl_base.step(
        data_base,
        auto_clean=True,
        speed_scale=1.0,
        wipe_mode=base_params.wipe_mode,
    )
    mujoco.mj_step(model, data_base)
    if step_i % 10 == 0:
      peak_pre = max(
          peak_pre, _max_panda_contact_force(model, data_base, panda_body_ids)
      )
    if data_base.time >= fork_time_s and ctrl_base.phase in (
        'PRE_GRASP',
        'WIPE_PRE_GRASP',
        'DONE',
    ):
      break

  data_fork = mujoco.MjData(model)
  data_fork.time = data_base.time
  data_fork.qpos[:] = data_base.qpos
  data_fork.qvel[:] = data_base.qvel
  data_fork.ctrl[:] = data_base.ctrl
  mujoco.mj_forward(model, data_fork)
  ctrl_fork = robot_controller.KitchenCleaningController(
      model, data_fork, info, params=new_params
  )

  # Phase 2: finish both trajectories from the exact forked snapshot.
  def finish_branch(
      d: mujoco.MjData,
      c: robot_controller.KitchenCleaningController,
      p: robot_controller.ControllerParams,
  ) -> EpisodeResult:
    peak = peak_pre
    nan_flag = False
    rem_steps = int((max_time_s - d.time) / model.opt.timestep)
    for si in range(max(0, rem_steps)):
      c.step(d, auto_clean=True, speed_scale=1.0, wipe_mode=p.wipe_mode)
      mujoco.mj_step(model, d)
      if np.isnan(d.qpos).any() or np.isnan(d.qvel).any():
        nan_flag = True
        break
      if si % 10 == 0:
        peak = max(peak, _max_panda_contact_force(model, d, panda_body_ids))
      if c.phase == 'DONE':
        for _ in range(200):
          c.step(d, auto_clean=True, speed_scale=1.0, wipe_mode=p.wipe_mode)
          mujoco.mj_step(model, d)
        break
    return _grade_rollout(tier, seed, model, d, info, c, peak, nan_flag)

  base_res = finish_branch(data_base, ctrl_base, base_params)
  fork_res = finish_branch(data_fork, ctrl_fork, new_params)
  return base_res, fork_res


def _run_episode_task(
    args: tuple[TierName, int, dict[str, object]]
) -> EpisodeResult:
  tier, seed, params_dict = args
  params = robot_controller.ControllerParams.from_dict(params_dict)
  return run_episode(tier, seed, params)


def run_suite(
    episodes: Sequence[tuple[TierName, int]],
    params: robot_controller.ControllerParams,
    max_workers: int = 8,
) -> list[EpisodeResult]:
  """Evaluates a list of (tier, seed) episodes in parallel."""
  p_dict = params.to_dict()
  tasks = [(tier, seed, p_dict) for tier, seed in episodes]
  if max_workers <= 1 or len(tasks) <= 1:
    return [_run_episode_task(t) for t in tasks]
  ctx = multiprocessing.get_context('spawn')
  with ProcessPoolExecutor(
      max_workers=min(max_workers, len(tasks)), mp_context=ctx
  ) as pool:
    return list(pool.map(_run_episode_task, tasks))


def compare_suites(
    baseline: Sequence[EpisodeResult],
    candidate: Sequence[EpisodeResult],
) -> SuiteComparison:
  """Paired statistical comparison between baseline and candidate EpisodeResults."""
  base_map = {(r.tier, r.seed): r for r in baseline}
  cand_map = {(r.tier, r.seed): r for r in candidate}
  keys = sorted(set(base_map) & set(cand_map))

  wins = 0
  losses = 0
  ties = 0
  deltas: list[float] = []
  safety_veto = any(not cand_map[k].safety_ok for k in keys)

  for k in keys:
    b_score = base_map[k].overall_score
    c_score = cand_map[k].overall_score
    d = c_score - b_score
    deltas.append(d)
    if d > 1e-4:
      wins += 1
    elif d < -1e-4:
      losses += 1
    else:
      ties += 1

  n_disc = wins + losses
  if n_disc > 0:
    p_better = float(
        stats.binomtest(wins, n_disc, 0.5, alternative='greater').pvalue
    )
    p_worse = float(
        stats.binomtest(losses, n_disc, 0.5, alternative='greater').pvalue
    )
  else:
    p_better = 1.0
    p_worse = 1.0

  base_mean = float(np.mean([base_map[k].overall_score for k in keys]))
  cand_mean = float(np.mean([cand_map[k].overall_score for k in keys]))
  base_sr = float(np.mean([float(base_map[k].full_success) for k in keys]))
  cand_sr = float(np.mean([float(cand_map[k].full_success) for k in keys]))
  mean_delta = float(np.mean(deltas)) if deltas else 0.0

  if safety_veto:
    verdict: Literal['BETTER', 'WORSE', 'INDISTINGUISHABLE'] = 'WORSE'
    p_val = p_worse
  elif mean_delta > 0.0 and p_better < 0.05:
    verdict = 'BETTER'
    p_val = p_better
  elif mean_delta < 0.0 and p_worse < 0.05:
    verdict = 'WORSE'
    p_val = p_worse
  else:
    verdict = 'INDISTINGUISHABLE'
    p_val = p_better

  return SuiteComparison(
      baseline_mean_score=base_mean,
      candidate_mean_score=cand_mean,
      mean_score_delta=mean_delta,
      baseline_success_rate=base_sr,
      candidate_success_rate=cand_sr,
      wins=wins,
      losses=losses,
      ties=ties,
      p_value=p_val,
      safety_veto=safety_veto,
      verdict=verdict,
  )
