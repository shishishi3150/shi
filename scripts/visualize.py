"""Play an actor-only policy using the same local-history environment as training."""

import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
import argparse
import time
from pathlib import Path
import torch
from matd3.checkpoint import load_policy
from scripts.train import make_env
from usv_env.rendering import Renderer
from usv_env.config import PRESETS, ROOT, TEAM_PRESETS, assemble, assemble_team


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--preview", action="store_true", help="preview the current 55 m task with zero blue actuator commands")
    p.add_argument("--speed", type=float, default=None, help="playback speed relative to simulation time (e.g. 1 or 2)")
    p.add_argument("--start-paused", action="store_true", help="wait for Space before starting each episode")
    p.add_argument("--hold-end", action="store_true", help="keep the last frame until Space; Esc closes the window")
    p.add_argument("--runs-root", default=None)
    p.add_argument("--max-steps",type=int,default=None,help="optional external playback limit")
    p.add_argument("--legacy", action="store_true", help="play back a historical v4 policy")
    p.add_argument("--experiment", default="Full", metavar="GROUP", help="official groups: " + ", ".join(TEAM_PRESETS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--best", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args(argv)
    groups = PRESETS if args.legacy else TEAM_PRESETS
    if args.experiment not in groups:
        p.error("choose an experiment from " + ", ".join(groups))
    if args.episodes < 1:
        p.error("episodes must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        p.error("max-steps must be positive")
    if args.preview and (args.checkpoint or args.best):
        p.error("preview cannot be combined with checkpoint/best")
    if args.speed is not None and (not 0. < args.speed < float('inf')):
        p.error("speed must be finite and positive")
    if args.headless and (args.start_paused or args.hold_end):
        p.error("pause/hold requires a visible window")
    return args


def _wait_for_space(renderer):
    pygame = renderer.pygame
    while True:
        event = pygame.event.wait(100)
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            return False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            return True


def _run_episode(env, agent, *, seed: int, renderer: Renderer | None, max_steps=None,
                 speed=None, start_paused=False, hold_end=False):
    obs, _ = env.reset(seed=seed)
    if hasattr(agent, "reset"):
        agent.reset()
    done = False
    info = None
    if renderer is not None:
        renderer.reset_trails()
        renderer.render(env.render_frame())
        if start_paused and not _wait_for_space(renderer):
            return info, True
    started = time.perf_counter()
    playback_steps = 0
    while not done:
        if max_steps is not None and env.step_count>=max_steps: break
        if renderer is not None and not renderer.pump_events():
            return info, True
        obs, _, _, done, info = env.step(agent.act(obs, explore=False))
        playback_steps += 1
        if renderer is not None:
            renderer.render(env.render_frame())
            if speed is not None:
                remaining = started + playback_steps * env.dt / speed - time.perf_counter()
                while remaining > 0.:
                    if not renderer.pump_events():
                        return info, True
                    time.sleep(min(.02, remaining))
                    remaining = started + playback_steps * env.dt / speed - time.perf_counter()
    if renderer is not None and hold_end and not _wait_for_space(renderer):
        return info, True
    return info, False


def _checkpoint_path(config: dict, args: argparse.Namespace) -> Path:
    root = Path(getattr(args,"runs_root",None) or config["outputs"]["root"])
    if not root.is_absolute():
        root = ROOT / root
    checkpoint = Path(args.checkpoint) if args.checkpoint else (
        root
        / args.experiment
        / f"seed{args.seed}"
        / ("best.pt" if args.best else "latest.pt")
    )
    return checkpoint if checkpoint.is_absolute() else ROOT / checkpoint


class _NominalPreview:
    """Zero blue actuator commands solely for inspecting the current scene."""
    def __init__(self, env):
        import numpy as np
        self.actions = np.zeros_like(env.agent_action_limits)

    def act(self, obs, explore=False):
        return self.actions.copy()


def main(argv=None):
    args = parse_args(argv)
    path = None
    assembly = assemble if args.legacy else assemble_team
    if args.preview:
        cfg = assembly(experiment=args.experiment, seed=args.seed)
    else:
        path = _checkpoint_path(assembly(), args)
        try:
            agent, _ = load_policy(path, args.device, legacy=args.legacy)
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(f"{exc}\nUse --preview to inspect the current scene without a trained model.") from exc
        cfg = agent.runtime_config
    torch.set_num_threads(cfg["training"]["torch_num_threads"])
    env = make_env(cfg, args.seed)
    if args.preview:
        agent = _NominalPreview(env)
    speed = args.speed
    visual = dict(cfg["visual"])
    if speed is not None:
        visual["fps"] = 0
    renderer = None if args.headless else Renderer(env.world_size, friendly_trails=not args.preview, **visual)
    mode = "UNTRAINED_PREVIEW" if args.preview else "CHECKPOINT_POLICY"
    print(f"mode={mode}, experiment={cfg['revision']['experiment']}, mask={cfg['revision']['mask']}, checkpoint={path}, scene={cfg['env']['world_size']} metres, "
          f"policy_step={getattr(agent, 'global_env_steps', 'none')}")
    try:
        for episode in range(args.episodes):
            info, stopped = _run_episode(env, agent, seed=args.seed+episode, renderer=renderer,
                max_steps=args.max_steps, speed=speed, start_paused=args.start_paused,
                hold_end=args.hold_end)
            if info is not None:
                print(f"episode={episode+1} steps={info.step} success={info.success} "
                      f"first_formation_s={info.first_formation_time_s} reason={info.terminal_reason or 'preview_limit'}")
            if stopped:
                break
    finally:
        env.close()
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    main()
