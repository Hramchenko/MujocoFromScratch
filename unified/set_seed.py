# reproducibility.py
import os, random
import numpy as np
import torch

def set_seed(seed: int, env=None):
    # 1) OS & Python
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    # 2) NumPy
    np.random.seed(seed)

    # 3) PyTorch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Make CuDNN & ops deterministic (may slow things down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Enforce deterministic algorithms where possible (PyTorch ≥1.8)
    torch.use_deterministic_algorithms(True, warn_only=True)

    # 4) (Optional) control library threads for bit-for-bit repeatability
    # os.environ.setdefault("OMP_NUM_THREADS", "1")
    # os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    os.environ["OMP_NUM_THREADS"] = "8"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"
    # Если есть Intel OpenMP + MKL:
    os.environ["KMP_DETERMINISTIC_REDUCTION"] = "1"
    os.environ["MKL_CBWR"] = "STRICT"


    # 5) Gymnasium / MuJoCo env seeding (if you pass the env here)
    if env is not None:
        try:
            # Gymnasium API
            env.reset(seed=seed)
            if hasattr(env, "action_space") and hasattr(env.action_space, "seed"):
                env.action_space.seed(seed)
            if hasattr(env, "observation_space") and hasattr(env.observation_space, "seed"):
                env.observation_space.seed(seed)
        except TypeError:
            # Older Gym API
            if hasattr(env, "seed"):
                env.seed(seed)
