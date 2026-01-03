import os
import numpy as np
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, sync_envs_normalization
from stable_baselines3.common.monitor import Monitor

from simple_gpt_env import TouchCubeEnv
from simple_gpt_env_v2 import TouchCubeEnvV2
from simple_gpt_env_v3 import TouchCubeEnvV3
from simple_gpt_env_v4 import TouchCubeEnvV4
from simple_gpt_env_v5 import TouchCubeEnvV5
from soft_gating_env import TouchCubeSoftEnv
from soft_gating_env_v2 import TouchCubeSoftEnvV2

from video_callback import TimedTrajectoryVideoCallback
from mujoco_debugging.trajectory_logger import TrajectoryLoggerCallback

#ENV_TYPE = "simple"
#ENV_TYPE = "simple_v2"
#ENV_TYPE = "simple_v3"
ENV_TYPE = "simple_v5"
#ENV_TYPE = "soft_gating"
#ENV_TYPE = "soft_gating_v2"

#GRADIENT_STEPS_MODE = "classic"
GRADIENT_STEPS_MODE = "adaptive"

experiment_spec = "_cont"
pretrained = "/home/user/ML/Robotics/MujocoFromScratch/checkpoints/simple_gpt_vis/simple_v5"

# ---------- env factory ----------
def make_env(xml_path: str, seed: int = 0):
    def _thunk():
        params = dict(
            xml_path=xml_path,
            frame_skip=10,
            max_steps=300,            
        )
        if ENV_TYPE == "simple":
            env = TouchCubeEnv(**params)
        elif ENV_TYPE == "simple_v2":
            env = TouchCubeEnvV2(use_delta_control=True, max_ctrl_delta=np.array([0.12, 0.12, 0.12, 0.08], dtype=np.float32), hold_steps=(1, 6, 6, 3, 8, 8), **params)
        elif ENV_TYPE == "simple_v3":
            env = TouchCubeEnvV3(use_delta_control=True,
    max_ctrl_delta=np.array([0.12, 0.12, 0.12, 0.08], dtype=np.float32), hold_steps=(1, 3, 3, 2, 4, 4), drag_penalty_scale=0.08, **params)
        elif ENV_TYPE == "simple_v4":
            params["xml_path"] = "/home/user/ML/Robotics/MujocoFromScratch/simple_gpt/model_wpads.xml"
            env = TouchCubeEnvV4(**params)
        elif ENV_TYPE == "simple_v5":
            params["xml_path"] = "/home/user/ML/Robotics/MujocoFromScratch/simple_gpt/model_wpads.xml"
            env = TouchCubeEnvV5(
                grasp_pressure_on_kpa=12.0,
                grasp_pressure_off_kpa=7.0,
                grasp_depth_on=0.0015,
                grasp_depth_off=0.0008,
                transport_bottom_min_frac=0.10,
                transport_bottom_max_frac=0.30, **params)
        elif ENV_TYPE == "soft_gating":
            env = TouchCubeSoftEnv(**params)
        elif ENV_TYPE == "soft_gating_v2":
            env = TouchCubeSoftEnvV2(**params)            
        else:
            raise Exception()
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _thunk


if __name__ == "__main__":
    xml_path = "/home/user/ML/Robotics/MujocoFromScratch/unified/model.xml"  # положи рядом

    # ---- TRAIN ENV ----
    n_envs = 8
    train_env = DummyVecEnv([make_env(xml_path, seed=i) for i in range(n_envs)])
    if pretrained == "":
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    else:
        train_env = VecNormalize.load(f"{pretrained}/vecnormalize.pkl", train_env)
        train_env.training = True
        train_env.norm_reward = False
        train_env.clip_obs = 10.0

    # ---- EVAL ENV (1 env) for видео ----
    eval_env = DummyVecEnv([make_env(xml_path, seed=12345)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    save_dir = f"checkpoints/simple_gpt_vis/{ENV_TYPE}{experiment_spec}/"

    os.makedirs(save_dir, exist_ok=True)

    # callback: 1 trajectory every ~10 minutes
    video_cb = TimedTrajectoryVideoCallback(
        eval_env=eval_env,
        video_dir=f"checkpoints/simple_gpt_vis/{ENV_TYPE}/videos",
        interval_sec=300,  # 5 min
        width=640,
        height=480,
        fps=30,
        deterministic=True,
        verbose=1,
    )
    trajectory_logger_cb = TrajectoryLoggerCallback(os.path.join(save_dir, "trajectories"), store_every=1)

    gamma=0.99
    if ENV_TYPE == "soft_gating_v2":
        gamma = 0.99 # Важно совпадение с gamma средой

    if GRADIENT_STEPS_MODE == "classic":
        gradient_steps = 1
    elif GRADIENT_STEPS_MODE == "adaptive":
        gradient_steps = -1
    else:
        raise Exception()

    if pretrained != "":
        print(f"Loading pretrained model from {pretrained}")
        model = TQC.load(f"{pretrained}/tqc_touch_cube", env=train_env)
    else:
        model = TQC(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            batch_size=256,
            tau=0.005,
            gamma=gamma,
            train_freq=1,
            gradient_steps=gradient_steps,
            ent_coef="auto",
            policy_kwargs=dict(net_arch=[256, 256]),
            verbose=1,
        )

    model.learn(total_timesteps=2_000_000, callback=[video_cb, trajectory_logger_cb])


    model.save(f"{save_dir}/tqc_touch_cube")
    train_env.save(f"{save_dir}/vecnormalize.pkl")
