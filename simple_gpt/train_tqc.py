import os
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, sync_envs_normalization
from stable_baselines3.common.monitor import Monitor

from simple_gpt_env import TouchCubeEnv
from soft_gating_env import TouchCubeSoftEnv

from video_callback import TimedTrajectoryVideoCallback

#ENV_TYPE = "simple"
ENV_TYPE = "soft_gating"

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
        elif ENV_TYPE == "soft_gating":
            env = TouchCubeSoftEnv(**params)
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
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # ---- EVAL ENV (1 env) for видео ----
    eval_env = DummyVecEnv([make_env(xml_path, seed=12345)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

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

    model = TQC(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
    )

    model.learn(total_timesteps=2_000_000, callback=video_cb)

    os.makedirs(f"checkpoints/simple_gpt_vis/{ENV_TYPE}/", exist_ok=True)
    model.save(f"checkpoints/simple_gpt_vis/{ENV_TYPE}/tqc_touch_cube")
    train_env.save(f"checkpoints/simple_gpt_vis/{ENV_TYPE}/vecnormalize.pkl")
