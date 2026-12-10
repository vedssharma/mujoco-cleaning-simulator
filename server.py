"""Production WebViewer entrypoint for Panda Kitchen Cleanup simulation."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys


ROOT_DIR = pathlib.Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))


def _run_self_check(seed: int, mess: int) -> int:
  """Verifies imports, scene compilation, checkpoints, and 5-step rollout."""
  import kitchen_scene
  import messages as user_messages
  import mujoco
  import rl_wiper
  import robot_controller
  import sim_plugin
  import viewer_plugin

  spec, info = kitchen_scene.build_kitchen_spec(
      seed=seed, mess_level=mess, use_bin_lid=True
  )
  model = spec.compile()
  data = mujoco.MjData(model)
  sim_plugin._set_panda_home(model, data)

  params = robot_controller.ControllerParams.load()
  assert rl_wiper.POLICY_NPZ_PATH.is_file(), 'Missing RL policy checkpoint'
  ctrl = robot_controller.KitchenCleaningController(model, data, info, params=params)
  for _ in range(5):
    ctrl.step(data, auto_clean=True, speed_scale=1.0, wipe_mode='rl')
    mujoco.mj_step(model, data)

  # Instantiate plugins to catch any signature/schema mismatches.
  sp = sim_plugin.SimPlugin()
  sp.seed = seed
  sp.mess_level = mess
  vp = viewer_plugin.ViewerPlugin()
  vp.seed = seed
  vp.mess_idx = max(0, min(2, mess - 1))
  assert hasattr(user_messages, 'InjectMessEvent')
  assert hasattr(user_messages, 'CameraFrameSnapshot')
  assert sp.seed == seed and vp.seed == seed
  print(
      f'OK: compiled model nq={model.nq} nv={model.nv}, '
      f'items={len(info.items)}, crumbs={len(info.crumb_names)}, '
      f'has_bin_lid={info.has_bin_lid}, phase={ctrl.phase}'
  )
  return 0


def main() -> int:
  parser = argparse.ArgumentParser(
      description='Launch the Panda Kitchen Cleanup MuJoCo Studio web server.'
  )
  parser.add_argument(
      '--host',
      default=os.environ.get('HOST', '::'),
      help='Display host label (WebViewer binds all interfaces "::" on --port).',
  )
  parser.add_argument(
      '--port',
      type=int,
      default=int(os.environ.get('PORT', '8080')),
      help='HTTP/WebSocket port for MuJoCo Studio WebViewer (default: 8080).',
  )
  parser.add_argument(
      '--public',
      action='store_true',
      help='Enable PUBLIC_DEMO=1 UI gating (hides workspace paths & bake button).',
  )
  parser.add_argument(
      '--seed', type=int, default=0, help='Initial kitchen scene seed.'
  )
  parser.add_argument(
      '--mess',
      type=int,
      default=2,
      choices=(1, 2, 3),
      help='Initial mess level: 1=Light, 2=Moderate, 3=Full Mess.',
  )
  parser.add_argument(
      '--check',
      action='store_true',
      help='Run a headless startup and physics smoke check, then exit.',
  )
  args = parser.parse_args()

  if args.public:
    os.environ['PUBLIC_DEMO'] = '1'

  if args.check:
    return _run_self_check(args.seed, args.mess)

  from mujoco.studio import app as studio_app
  from mujoco.studio import launch_web
  from mujoco.studio import viewer_protocol
  import sim_plugin
  import viewer_plugin

  sp = sim_plugin.SimPlugin()
  sp.seed = args.seed
  sp.mess_level = args.mess
  vp = viewer_plugin.ViewerPlugin()
  vp.seed = args.seed
  vp.mess_idx = max(0, min(2, args.mess - 1))
  cfg = viewer_protocol.ViewerConfig(
      title='Panda Kitchen Cleanup',
      gfx='web',
      http_port=args.port,
      open_browser=False,
  )
  print(
      f'Starting Panda Kitchen Cleanup on {args.host}:{args.port} '
      f'(PUBLIC_DEMO={os.environ.get("PUBLIC_DEMO", "0")})'
  )
  launch_web.run(
      cfg,
      plugins=[studio_app.App(), *studio_app.SIM_PLUGINS, sp, vp],
  )
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
