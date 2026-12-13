"""mjlab train entry point for the v2 benchmark tasks P3v2-<Task>-<robot> (p3_v2.py); registers only the requested task.

  python train_v2.py P3v2-<Task>-<robot> --env.scene.num-envs 4096 --agent.max-iterations N --agent.logger tensorboard \
      [--agent.resume True --agent.load-run <run dir> --agent.load-checkpoint model_X.pt] --log-root <dir>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_tasks  # noqa: E402,F401
import p3_v2  # noqa: E402

tid = next(x for x in sys.argv[1:] if x.startswith("P3v2-"))
p3_v2.register(tid)
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
