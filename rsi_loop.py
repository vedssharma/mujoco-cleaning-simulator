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
"""Automated Recursive Self-Improvement (RSI) hill-climbing loop over T0-T3."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from typing import Sequence

import gauntlet
import numpy as np
import robot_controller

CHECKPOINT_DIR = pathlib.Path(__file__).resolve().parent / 'checkpoints'
RSI_HISTORY_PATH = CHECKPOINT_DIR / 'rsi_history.json'

TRAIN_SUITE: tuple[tuple[gauntlet.TierName, int], ...] = (
    ('T0', 0),
    ('T0', 1),
    ('T1', 0),
    ('T1', 1),
    ('T2', 0),
    ('T2', 1),
    ('T3', 0),
    ('T3', 1),
)

VAL_SUITE: tuple[tuple[gauntlet.TierName, int], ...] = (
    ('T0', 10),
    ('T0', 11),
    ('T1', 10),
    ('T1', 11),
    ('T2', 10),
    ('T2', 11),
    ('T3', 10),
    ('T3', 11),
)


def diagnose_failures(results: Sequence[gauntlet.EpisodeResult]) -> dict[str, int]:
  """Aggregates failure counts across a gauntlet suite to guide mutations."""
  counts = {
      'slip_retries': 0,
      'missed_crumbs': 0,
      'missed_items': 0,
      'timeouts': 0,
      'high_force': 0,
      'slow_episodes': 0,
  }
  for r in results:
    counts['slip_retries'] += r.retries
    counts['missed_crumbs'] += max(0, r.crumb_total - r.crumb_done)
    counts['missed_items'] += max(0, r.item_total - r.item_done)
    if r.sim_time > 90.0:
      counts['slow_episodes'] += 1
    for tag in r.failures:
      if tag.startswith('timeout:'):
        counts['timeouts'] += 1
      elif tag.startswith('high_force:'):
        counts['high_force'] += 1
  return counts


def propose_mutations(
    champion: robot_controller.ControllerParams,
    diag: dict[str, int],
    gen: int,
) -> list[tuple[str, robot_controller.ControllerParams]]:
  """Generates 3 targeted parameter mutations guided by failure diagnostics."""
  candidates: list[tuple[str, robot_controller.ControllerParams]] = []

  if diag['missed_crumbs'] > 0:
    if champion.wipe_mode != 'rl':
      candidates.append((
          'switch_to_rl_wiper',
          dataclasses.replace(champion, wipe_mode='rl', wipe_timeout_s=14.0),
      ))
    else:
      candidates.append((
          'extend_rl_wipe_timeout',
          dataclasses.replace(
              champion,
              wipe_timeout_s=min(20.0, champion.wipe_timeout_s + 4.0),
          ),
      ))

  if diag['slip_retries'] > 0 or diag['missed_items'] > 0:
    candidates.append((
        'tighten_grasp_and_descent',
        dataclasses.replace(
            champion,
            grasp_hold_s=min(0.62, champion.grasp_hold_s + 0.06),
            descend_speed=max(0.18, champion.descend_speed - 0.02),
            pos_tol=max(0.007, champion.pos_tol - 0.001),
            retry_limit=min(3, champion.retry_limit + 1),
        ),
    ))

  # Cycle-time & IK smoothness candidates (ensure always 3 candidates).
  if gen == 1:
    candidates.append((
        'faster_transit_crisp_grasp',
        dataclasses.replace(
            champion,
            approach_speed=min(0.42, champion.approach_speed + 0.06),
            transit_speed=min(0.55, champion.transit_speed + 0.08),
            max_joint_speed=min(2.7, champion.max_joint_speed + 0.3),
            release_hold_s=max(0.25, champion.release_hold_s - 0.06),
        ),
    ))
  elif gen == 2:
    candidates.append((
        'damped_precision_ik',
        dataclasses.replace(
            champion,
            ik_damping=max(0.038, champion.ik_damping - 0.008),
            pos_tol=max(0.007, champion.pos_tol - 0.001),
            hover_clearance=min(0.16, champion.hover_clearance + 0.015),
        ),
    ))
  else:
    candidates.append((
        'balanced_fast_and_steady',
        dataclasses.replace(
            champion,
            approach_speed=min(0.44, champion.approach_speed + 0.05),
            transit_speed=min(0.56, champion.transit_speed + 0.06),
            max_joint_speed=min(2.8, champion.max_joint_speed + 0.25),
            wipe_timeout_s=min(20.0, champion.wipe_timeout_s + 2.0),
        ),
    ))

  # Pad to 3 distinct mutations if fewer diagnostics fired.
  fallback_pool = [
      (
          'boost_joint_bandwidth',
          dataclasses.replace(
              champion,
              max_joint_speed=min(2.8, champion.max_joint_speed + 0.35),
              transit_speed=min(0.56, champion.transit_speed + 0.08),
          ),
      ),
      (
          'longer_wipe_budget',
          dataclasses.replace(
              champion,
              wipe_timeout_s=min(22.0, champion.wipe_timeout_s + 4.0),
              pos_tol=max(0.006, champion.pos_tol - 0.001),
          ),
      ),
      (
          'lower_hover_faster_cycle',
          dataclasses.replace(
              champion,
              hover_clearance=max(0.12, champion.hover_clearance - 0.015),
              release_hold_s=max(0.24, champion.release_hold_s - 0.05),
          ),
      ),
  ]
  seen = {name for name, _ in candidates}
  for name, cand in fallback_pool:
    if len(candidates) >= 3:
      break
    if name not in seen and cand != champion:
      candidates.append((name, cand))
      seen.add(name)

  return candidates[:3]


def run_rsi_loop(generations: int = 3, max_workers: int = 8) -> dict[str, object]:
  """Executes multi-generation paired CRN self-improvement across T0-T3."""
  CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
  t0 = time.monotonic()

  # Start from pre-RL baseline so RSI discovers RL wiper + controller tuning.
  baseline = robot_controller.ControllerParams(
      approach_speed=0.28,
      descend_speed=0.22,
      transit_speed=0.38,
      hover_clearance=0.14,
      grasp_hold_s=0.44,
      release_hold_s=0.36,
      ik_damping=0.050,
      pos_tol=0.009,
      max_joint_speed=2.1,
      wipe_mode='scripted',
      wipe_timeout_s=12.0,
      retry_limit=2,
  )
  champion = baseline

  print('=== Evaluating Initial Baseline on Train & Held-Out Val Suites ===', flush=True)
  base_train = gauntlet.run_suite(TRAIN_SUITE, baseline, max_workers=max_workers)
  base_val = gauntlet.run_suite(VAL_SUITE, baseline, max_workers=max_workers)
  champ_train = base_train
  champ_val = base_val

  base_train_score = float(np.mean([r.overall_score for r in base_train]))
  base_val_score = float(np.mean([r.overall_score for r in base_val]))
  print(
      f'[Gen 0 Baseline] train_score={base_train_score:.4f} '
      f'(sr={np.mean([r.full_success for r in base_train])*100:.1f}%) | '
      f'val_score={base_val_score:.4f} '
      f'(sr={np.mean([r.full_success for r in base_val])*100:.1f}%)',
      flush=True,
  )

  history: list[dict[str, object]] = []

  for gen in range(1, generations + 1):
    diag = diagnose_failures(champ_train)
    mutations = propose_mutations(champion, diag, gen)
    print(f'\n--- Generation {gen}/{generations} | diag={diag} ---', flush=True)

    best_name = ''
    best_params = champion
    best_train_res = champ_train
    best_cmp: gauntlet.SuiteComparison | None = None

    for mut_name, mut_params in mutations:
      cand_train = gauntlet.run_suite(
          TRAIN_SUITE, mut_params, max_workers=max_workers
      )
      cmp_train = gauntlet.compare_suites(champ_train, cand_train)
      print(
          f'  Candidate {mut_name:28s}: train_score={cmp_train.candidate_mean_score:.4f} '
          f'(delta={cmp_train.mean_score_delta:+.4f}, W/L/T={cmp_train.wins}/{cmp_train.losses}/{cmp_train.ties}, '
          f'safety_veto={cmp_train.safety_veto})',
          flush=True,
      )
      if (
          not cmp_train.safety_veto
          and cmp_train.mean_score_delta > 1e-4
          and (
              best_cmp is None
              or cmp_train.mean_score_delta > best_cmp.mean_score_delta
          )
      ):
        best_name = mut_name
        best_params = mut_params
        best_train_res = cand_train
        best_cmp = cmp_train

    promoted = False
    val_cmp_dict: dict[str, object] | None = None
    if best_cmp is not None:
      cand_val = gauntlet.run_suite(
          VAL_SUITE, best_params, max_workers=max_workers
      )
      val_cmp = gauntlet.compare_suites(champ_val, cand_val)
      val_cmp_dict = dataclasses.asdict(val_cmp)
      if not val_cmp.safety_veto and val_cmp.mean_score_delta >= -0.005:
        promoted = True
        champion = best_params
        champ_train = best_train_res
        champ_val = cand_val
        print(
            f'  => PROMOTED {best_name} | val_score={val_cmp.candidate_mean_score:.4f} '
            f'(val_delta={val_cmp.mean_score_delta:+.4f}, val_sr={val_cmp.candidate_success_rate*100:.1f}%)',
            flush=True,
        )
      else:
        print(
            f'  => REJECTED {best_name} on held-out val '
            f'(val_delta={val_cmp.mean_score_delta:+.4f}, safety_veto={val_cmp.safety_veto})',
            flush=True,
        )
    else:
      print('  => No candidate improved over champion on train suite.', flush=True)

    history.append({
        'generation': gen,
        'diagnostics': diag,
        'promoted': promoted,
        'promoted_mutation': best_name if promoted else None,
        'train_score': float(np.mean([r.overall_score for r in champ_train])),
        'val_score': float(np.mean([r.overall_score for r in champ_val])),
        'val_comparison': val_cmp_dict,
    })

  # Final paired comparison on held-out validation suite: Initial Baseline vs Final Champion.
  final_val_cmp = gauntlet.compare_suites(base_val, champ_val)
  champion.save(robot_controller.CHAMPION_PARAMS_PATH)

  # Deterministic episode forking verification on T1 seed 10 at t=12.0s.
  fork_base, fork_champ = gauntlet.fork_episode(
      'T1', 10, 12.0, baseline, champion
  )

  summary = {
      'wall_time_s': round(time.monotonic() - t0, 2),
      'baseline_params': baseline.to_dict(),
      'champion_params': champion.to_dict(),
      'final_val_comparison': dataclasses.asdict(final_val_cmp),
      'fork_check_t1_seed10': {
          'base_score': fork_base.overall_score,
          'fork_champ_score': fork_champ.overall_score,
          'base_crumbs': f'{fork_base.crumb_done}/{fork_base.crumb_total}',
          'fork_crumbs': f'{fork_champ.crumb_done}/{fork_champ.crumb_total}',
      },
      'generations': history,
  }
  with open(RSI_HISTORY_PATH, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)

  print('\n=== RSI Complete (Held-Out Validation Suite vs Initial Baseline) ===')
  print(
      f'Baseline: score={final_val_cmp.baseline_mean_score:.4f}, '
      f'full_success={final_val_cmp.baseline_success_rate*100:.1f}%'
  )
  print(
      f'Champion: score={final_val_cmp.candidate_mean_score:.4f}, '
      f'full_success={final_val_cmp.candidate_success_rate*100:.1f}%'
  )
  print(
      f'Paired Delta: {final_val_cmp.mean_score_delta:+.4f} | '
      f'W/L/T={final_val_cmp.wins}/{final_val_cmp.losses}/{final_val_cmp.ties} | '
      f'p={final_val_cmp.p_value:.4f} | verdict={final_val_cmp.verdict}'
  )
  print(
      f'Episode Fork (T1 seed=10 @ 12s): base={fork_base.overall_score:.4f} '
      f'({fork_base.crumb_done}/{fork_base.crumb_total} crumbs) -> '
      f'champion={fork_champ.overall_score:.4f} '
      f'({fork_champ.crumb_done}/{fork_champ.crumb_total} crumbs)'
  )
  return summary


if __name__ == '__main__':
  run_rsi_loop(generations=3, max_workers=8)
