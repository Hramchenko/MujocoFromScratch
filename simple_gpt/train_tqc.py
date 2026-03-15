import os
import numpy as np
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, sync_envs_normalization
from stable_baselines3 import HerReplayBuffer
from stable_baselines3.common.monitor import Monitor

from pick_and_place_her_m import PickAndPlaceHerM
from simple_gpt_env import TouchCubeEnv
from simple_gpt_env_her_m import TouchCubeEnvHerM
from simple_gpt_env_her_m2 import TouchCubeEnvHerM2
from simple_gpt_env_her_m3 import TouchCubeEnvHerM3
from simple_gpt_env_her_m4 import TouchCubeEnvHerM4
from simple_gpt_env_ext import TouchCubeEnvExt
from simple_gpt_env_v2 import TouchCubeEnvV2
from simple_gpt_env_v3 import TouchCubeEnvV3
from simple_gpt_env_v4 import TouchCubeEnvV4
from simple_gpt_env_v5 import TouchCubeEnvV5
from simple_gpt_env_v6 import TouchCubeEnvV6
from soft_gating_env import TouchCubeSoftEnv
from soft_gating_env_v2 import TouchCubeSoftEnvV2

from video_callback import TimedTrajectoryVideoCallback
from mujoco_debugging.trajectory_logger import TrajectoryLoggerCallback
from checkpoint_callback import PeriodicCheckpointCallback

from stage_her_buffer import make_extract_stage_function, StageHerReplayBuffer
from entropy_coeff_clamping_callback import EntropyCoeffClampingCallback
from qstats_callback import QStatsCallback

#ENV_TYPE = "pick_and_place_h"
#ENV_TYPE = "pick_and_place_h_dact"
ENV_TYPE = "pick_and_place_lift"
#ENV_TYPE = "simple"
#ENV_TYPE = "simple_hb"
#ENV_TYPE = "simple_hb2"
#ENV_TYPE = "simple_hb3"
#ENV_TYPE = "simple_hb4"
#ENV_TYPE = "simple_hb4_lift"
#ENV_TYPE = "simple_hb4_lift_sparse"
#ENV_TYPE = "simple_ext"
#ENV_TYPE = "simple_v2"
#ENV_TYPE = "simple_v3"
#ENV_TYPE = "simple_v5"
#ENV_TYPE = "simple_v6"
#ENV_TYPE = "soft_gating"
#ENV_TYPE = "soft_gating_v2"

GRADIENT_STEPS_MODE = "classic"
#GRADIENT_STEPS_MODE = "adaptive"

experiment_spec = "15032026"
#pretrained = "/hdd_0/user/ML/Robotics/MujocoFromScratch/checkpoints/simple_gpt_vis/pick_and_place_lift/pick_and_place_lift__2026-01-26_19-16-23__steps_1360368" 
pretrained = ""

#BUFFER_TYPE = "none"
#BUFFER_TYPE = "her"
#BUFFER_TYPE = "stage_her"

BUFFER_TYPE = "compressed_images_her"

#task = "place"
task = "lift"


#params_version = "V4"
params_version = "V4_vis"
stage_version = "V1"

MAX_ENV_STEPS = 500

from gripper_jitter import GripperJitterWrapper

USE_JITTER_WRAPPER = True


if stage_version == "V0":
    stage_names=["reach", "grasp", "lift", "move", "place", "release"]
elif stage_version == "V1":
    stage_names = ["start", "end"]
else:
    raise Exception()


# ---------- env factory ----------
def make_env(xml_path: str, seed: int = 0):
    def _thunk():
        params = dict(
            xml_path=xml_path,
            frame_skip=10,
            max_steps=MAX_ENV_STEPS,            
        )

        if params_version.endswith("_vis"):
            params["use_camera_obs"] = True


        model_wtarget = "/home/user/ML/Robotics/MujocoFromScratch/simple_gpt/model_wtaget.xml"
        
        if ENV_TYPE == "pick_and_place_h":
            params["xml_path"] = model_wtarget            
            env = PickAndPlaceHerM(**params)  
        elif ENV_TYPE == "pick_and_place_h_dact":
            params["xml_path"] = model_wtarget            
            env = PickAndPlaceHerM(use_delta_actions=True, **params)        
        elif ENV_TYPE == "pick_and_place_lift":
            params["xml_path"] = model_wtarget            
            env = PickAndPlaceHerM(use_delta_actions=True, task="lift", **params)                    
        elif ENV_TYPE == "simple":
            env = TouchCubeEnv(**params)
        elif ENV_TYPE == "simple_ext":
            env = TouchCubeEnvExt(**params)            
        elif ENV_TYPE == "simple_hb":
            env = TouchCubeEnvHerM(**params)
        elif ENV_TYPE == "simple_hb2":
            env = TouchCubeEnvHerM2(**params)            
        elif ENV_TYPE == "simple_hb3":
            env = TouchCubeEnvHerM3(**params)   
        elif ENV_TYPE in ["simple_hb4", "simple_hb4_lift", "simple_hb4_lift_sparse"]:
            params["xml_path"] = model_wtarget
            sparse = False
            if "_sparse" in ENV_TYPE:
                sparse = True
            last_stage = TouchCubeEnvHerM4.RELEASE
            if "_lift" in ENV_TYPE:
                last_stage = TouchCubeEnvHerM4.LIFT
            env = TouchCubeEnvHerM4(last_stage=last_stage, sparse=sparse, **params)               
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
                grasp_pressure_on_kpa=12.0*0.5,
                grasp_pressure_off_kpa=7.0*0.5,
                grasp_depth_on=0.0015,
                grasp_depth_off=0.0008,
                transport_bottom_min_frac=0.10,
                transport_bottom_max_frac=0.30,
                use_depth_logic=False, 
                  **params)
        elif ENV_TYPE == "simple_v6":
            params["xml_path"] = "/home/user/ML/Robotics/MujocoFromScratch/simple_gpt/model_wpads.xml"
            env = TouchCubeEnvV6(
                grasp_pressure_on_kpa=12.0,
                grasp_pressure_off_kpa=7.0,
                grasp_depth_on=0.0015,
                grasp_depth_off=0.0008,
                transport_bottom_min_frac=0.10,
                transport_bottom_max_frac=0.30,
                
                drop_penalty=0.5,
                lost_grasp_metric_bias=1.5,
                drop_far_dist=0.14,
                drop_fall_vel_z=-0.05,
                drop_table_z=0.003,                 
                 
                **params)
        elif ENV_TYPE == "soft_gating":
            env = TouchCubeSoftEnv(**params)
        elif ENV_TYPE == "soft_gating_v2":
            env = TouchCubeSoftEnvV2(**params)            
        else:
            raise Exception()
        if USE_JITTER_WRAPPER:
            grip_args = {}
            if task == "lift":
                grip_args = grip_args | dict(
                    X = 150,
                    p_base = 0.4,
                    high_scale = 0.3
                )
            env = GripperJitterWrapper(env, grip_idx=3, **grip_args)
        env = Monitor(env)
        env.stage_names = stage_names
        env.reset(seed=seed)
        return env
    return _thunk


if __name__ == "__main__":
    xml_path = "/home/user/ML/Robotics/MujocoFromScratch/unified/model.xml"  # положи рядом

    # ---- TRAIN ENV ----
    n_envs = 8
    train_env = DummyVecEnv([make_env(xml_path, seed=i) for i in range(n_envs)])
    vec_norm_kwargs = {}
    if BUFFER_TYPE != "none":
        vec_norm_kwargs = dict(norm_obs_keys=["observation"],)
    if pretrained == "":
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0, **vec_norm_kwargs)
    else:
        train_env = VecNormalize.load(f"{pretrained}/vecnormalize.pkl", train_env)
        train_env.training = True
        train_env.norm_reward = False
        train_env.clip_obs = 10.0

    # ---- EVAL ENV (1 env) for видео ----
    eval_env = DummyVecEnv([make_env(xml_path, seed=12345)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False, **vec_norm_kwargs)

    sync_envs_normalization(train_env, eval_env)
    
    save_dir = f"checkpoints/simple_gpt_vis/{ENV_TYPE}{experiment_spec}/"

    os.makedirs(save_dir, exist_ok=True)

    # callback: 1 trajectory every ~10 minutes
    video_cb = TimedTrajectoryVideoCallback(
        eval_env=eval_env,
        video_dir=f"{save_dir}/videos",
        interval_sec=300,  # 5 min
        width=640,
        height=480,
        fps=30,
        deterministic=True,
        verbose=1,
    )
    trj_dir = os.path.join(save_dir, "trajectories")
    os.system(f"""rm -rf "{trj_dir}" """)
    trajectory_logger_cb = TrajectoryLoggerCallback(trj_dir, store_every=5*60)

    checkpoint_cb = PeriodicCheckpointCallback(
        base_save_dir=save_dir,            # будет создавать подпапки внутри save_dir
        vecnormalize_env=train_env,        # важно: сохраняем vecnormalize.pkl
        interval_sec=60 * 60,              # 60 минут
        name_prefix="tqc_touch_cube",      # чтобы потом TQC.load(f"{pretrained}/tqc_touch_cube", ...)
        tag_prefix=f"{ENV_TYPE}{experiment_spec}",
        verbose=1,
    )

    from stage_stats_callback import StageRunningPctCallback, StatsPrintingCallback

    stage_cb = StageRunningPctCallback(
        stage_names=stage_names,
        window_size=100,   # как ep_rew_mean обычно (по последним ~100 эпизодам)
    )
    stats_cb = StatsPrintingCallback(window_size=100)   

    
    if task == "place":
        min_ent_coef=1e-4
    elif task == "lift":
        min_ent_coef=1e-2
    else:
        raise Exception()
    entropy_coeff_clampling_cb = EntropyCoeffClampingCallback(min_ent_coef=min_ent_coef)

    qstats_cb = QStatsCallback()

    gamma=0.99
    if ENV_TYPE == "soft_gating_v2":
        gamma = 0.99 # Важно совпадение с gamma средой

    if GRADIENT_STEPS_MODE == "classic":
        gradient_steps = 1
    elif GRADIENT_STEPS_MODE == "adaptive":
        gradient_steps = -1
    else:
        raise Exception()
    
    model_kwargs = {}
    policy_type = "MlpPolicy"
    if BUFFER_TYPE == "her":
        policy_type = "MultiInputPolicy"
        max_ep_len = MAX_ENV_STEPS

        if task == "place":
            n_sampled_goal = 8
        elif task == "lift":
            n_sampled_goal = 8
        elif task == "unknown":
            n_sampled_goal = 4
        else:
            raise Exception()

        model_kwargs = model_kwargs | dict( 
            learning_starts = max_ep_len * n_envs,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(
                n_sampled_goal=n_sampled_goal, 
                goal_selection_strategy="future", 
                copy_info_dict=True,)
            )
    elif BUFFER_TYPE == "compressed_images_her":
        policy_type = "MultiInputPolicy"
        max_ep_len = MAX_ENV_STEPS
        replay_buffer_kwargs = dict(
            n_sampled_goal=4,
            goal_selection_strategy="future",
            copy_info_dict=True,

            image_keys=(
                "camera_top",
                "camera_top_prev",
                "camera_side",
                "camera_side_prev",
            ),
            codec="png",        # сначала бы пробовал PNG
            jpeg_quality=90,    # используется только для JPG
        ) 
        from compressed_images_her_buffer import CompressedImagesHerReplayBuffer 
        model_kwargs = model_kwargs | dict( 
            learning_starts = max_ep_len * n_envs,
            replay_buffer_class=CompressedImagesHerReplayBuffer,
            replay_buffer_kwargs=replay_buffer_kwargs
            )              
    elif BUFFER_TYPE == "stage_her":
        policy_type = "MultiInputPolicy"
        max_ep_len = MAX_ENV_STEPS 

        def make_desired_goal(achieved_goal, extra_info):
            return achieved_goal

        model_kwargs = model_kwargs | dict(
            learning_starts = max_ep_len * n_envs,
            replay_buffer_class=StageHerReplayBuffer,
            replay_buffer_kwargs=dict( 
                copy_info_dict=True,               
                n_sampled_goal=8,
                goal_selection_strategy="future",
                extract_stage_function=make_extract_stage_function(stage_encoding="onehot", stage_slice=(0, len(stage_names))),              # где лежит stage, если scalar
                make_desired_goal=make_desired_goal, 
                stage_filter="same_or_future",  # "none" | "same" | "same_or_future"
                #max_resample_attempts=10,
                # relabel_mask=...,          # опционально
            ),                
        )
    elif BUFFER_TYPE == "none":
        pass
    else:
        raise Exception()

    if pretrained != "":
        print(f"Loading pretrained model from {pretrained}")
        model = TQC.load(f"{pretrained}/tqc_touch_cube", env=train_env)
        rb_path = f"{pretrained}/replay_buffer.pkl"
        model.load_replay_buffer(rb_path)
    else:
        if params_version == "V1":
            policy_kwargs = dict(net_arch=[256, 256])
        elif params_version == "V2":
            policy_kwargs = dict(net_arch=[256, 256, 256], n_critics=5, n_quantiles=25)
        elif params_version == "V3":
            policy_kwargs = dict(net_arch=[512, 512, 512], n_critics=5, n_quantiles=25)
        elif params_version == "V4":
            policy_kwargs = dict(net_arch=[768, 768, 768], n_critics=5, n_quantiles=25)      
        elif params_version == "V5":
            policy_kwargs = dict(net_arch=[1024, 1024, 1024], n_critics=5, n_quantiles=25)  
        elif params_version == "V4_vis_old":
            from combined_features_extractor import TwoCamerasGoalExtractor
            policy_kwargs = dict(
                features_extractor_class=TwoCamerasGoalExtractor,
                features_extractor_kwargs=dict(features_dim=768),
                net_arch=dict(pi=[768, 768, 768], qf=[768, 768, 768]),
                normalize_images=False,  # мы нормализуем сами (/255) в extractor-е
                n_critics=5, n_quantiles=25
            )                      
        elif params_version == "V4_vis":
            from combined_features_extractor import TwoCamerasGoalExtractorAux
            policy_kwargs = dict(
                features_extractor_class=TwoCamerasGoalExtractorAux,
                features_extractor_kwargs=dict(
                    features_dim=512,
                    img_latent_dim=128,
                    visual_latent_dim=256,
                    state_latent_dim=128,
                    goal_latent_dim=128,
                    privileged_dim=13,
                ),
                net_arch=dict(
                    pi=[512, 512, 512],
                    qf=[512, 512, 512],
                ),
                normalize_images=False,
                n_critics=5,
                n_quantiles=25,

                # Для такого прототипа я бы оставил extractor раздельным
                # aux-loss тогда влияет только на actor-ветку
                share_features_extractor=False,
            )
        else:
            raise Exception()
        
        action_dim = 4
        if task == "place":
            model_kwargs = model_kwargs | dict(
                ent_coef="auto_0.2",
                #target_entropy="auto",   # если менял — верни
                target_entropy=-2*action_dim,  
                use_sde=True,
                sde_sample_freq=4,   # или -1 (только в начале rollout)
                learning_rate=1e-4,
            )
        elif task == "lift":
            model_kwargs = model_kwargs | dict(
                ent_coef="auto_0.3",
                #target_entropy="auto",   # если менял — верни
                target_entropy=-2.5*action_dim,  
                use_sde=True,
                sde_sample_freq=4,   # или -1 (только в начале rollout)
                learning_rate=1e-4,
            )
        else:
            raise Exception()
        
        if params_version.endswith("_vis"):
            buffer_size = 300_000 #100_000
            batch_size=256
        else:
            buffer_size = 1_000_000
            batch_size=256
        
        model = TQC(
            policy_type,
            train_env,
            #learning_rate=3e-4,
            buffer_size=buffer_size,
            batch_size=batch_size,
            tau=0.005,
            gamma=gamma,
            train_freq=1,
            gradient_steps=gradient_steps,
            #ent_coef="auto",



            policy_kwargs=policy_kwargs,
            verbose=1,
            **model_kwargs
        )

    callbacks = [video_cb, trajectory_logger_cb, checkpoint_cb, stage_cb, stats_cb, entropy_coeff_clampling_cb, qstats_cb]
    
    from combined_features_extractor import PrivilegedAuxCallback
    aux_callback = PrivilegedAuxCallback(
        aux_coef=0.05,
        batch_size=batch_size,
        train_every_n_steps=1,
        privileged_key="privileged_cube_state",
    )

    callbacks.append(aux_callback)

    

    model.learn(total_timesteps=2_000_000, callback=callbacks, reset_num_timesteps=False)


    # model.save(f"{save_dir}/tqc_touch_cube")
    # model.save_replay_buffer(f"{save_dir}/replay_buffer.pkl")
    # train_env.save(f"{save_dir}/vecnormalize.pkl")
