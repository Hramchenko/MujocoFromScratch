import argparse
import time
import tempfile
from typing import Optional, List, Tuple, Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import (
    DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize, VecMonitor
)
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

import math
import time
import argparse
from dataclasses import dataclass
from typing import Any, Dict
from mujoco_common import *

from touch_cube_3dof import *
from callbacks import *


from penalties import PBRS
import os

import json
import pickle

def restore_curriculum_stage(ckpt_path, venv):
    curriculum = load_curriculum_stage(ckpt_path)
    venv.env_method("set_curriculum_stage", curriculum) 

def load_curriculum_stage(ckpt_path):
    meta_path = os.path.join(ckpt_path, "meta.json")
    with open(meta_path, "r") as f:
        json_data = json.load(f)
        curriculum = json_data["curriculum_stage"]
        if isinstance(curriculum, list):
            curriculum = curriculum[0]
    return curriculum   

def make_vec_env_train(args, env_builder, vec_monitor_keywords, resume, ckpt_path=None, dummy_env=False):
    if not dummy_env:
        thunks = [_make_single_env(args, env_builder, seed_offset=i, train_mode=True) for i in range(args.n_envs)]
        venv = SubprocVecEnv(thunks) if args.env_type == "subproc" and args.n_envs > 1 else DummyVecEnv(thunks)
    else:
        thunks = [_make_single_env(args, env_builder, seed_offset=0, train_mode=True)]
        venv = DummyVecEnv(thunks)
    if args.normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.999, norm_obs_keys=["observation"])
    venv = VecMonitor(venv, info_keywords=vec_monitor_keywords)
    if resume:
        if args.normalize:
            if ckpt_path is None:
                ckpt_path = args.ckpt_path
            p = os.path.join(ckpt_path, "vecnorm.pt")
            venv = load_vecnorm_strict(venv, path=p, freeze_stats=False)
        restore_curriculum_stage(ckpt_path, venv)
    return venv



# внутри touch_the_cube_wgripper_max_bad.py
def _make_single_env(args, env_builder, seed_offset: int, train_mode: bool):
    def _thunk():
        env = env_builder(args, train_mode)
        env.set_curriculum_stage(0)
        if args.seed is not None:
            env.reset(seed=args.seed + seed_offset)
        return env
    return _thunk

def make_env_demo(args, env_builder, clone_from=None, vec_monitor_keywords=None, resume=False, ckpt_path=None, freeze_stats=True, train_mode_flag=True):
    """
    Собирает одиночную env для демо/вьюера.
    - Если активен мульти-таск и передан args.pv_task, фиксируем тип задачи для показа.
    - Если включена нормализация: оборачиваем в DummyVecEnv -> VecNormalize (clone/load/new, freeze stats) -> VecMonitor.
    - Иначе: обычный Monitor.
    """
    # 1) Создаём "сырую" среду (без VecNormalize/Monitor)

    ckpt_path_ = ckpt_path
    if ckpt_path_ is None:
        ckpt_path_ = args.ckpt_path


    if vec_monitor_keywords is None:
        raise Exception()

    def make_demo_env_():
        env = _make_single_env(args, env_builder, seed_offset=0, train_mode=train_mode_flag)()
        env.env_method("set_rehearsal", 0.0, False)
        if env is None:
            raise Exception()

        # 2) Если это MultiTaskDispatchEnv и пользователь задал конкретную задачу для показа — фиксируем её
        pv_task = getattr(args, "pv_task", "")
        try:
            # импорт здесь, чтобы функция не зависела жёстко от порядка импорта модулей
            from multitask_dispatching import MultiTaskDispatchEnv  # или оттуда, где объявлен класс
        except Exception:
            MultiTaskDispatchEnv = None  # fallback: просто пропустим фиксацию

        if pv_task and MultiTaskDispatchEnv is not None and isinstance(env, MultiTaskDispatchEnv):
            env.set_view_task(pv_task)  # теперь reset/step будут всегда этой задачи, и .base станет доступен для viewer
        return env

    if (clone_from is not None) and resume:
        raise Exception()



    # 3) Нормализация (если нужна) — всегда через VecEnv-обёртку
    if args.normalize:
        venv = DummyVecEnv([make_demo_env_])
        #vecnorm_path = ""
        # if args.resume:

        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0,  gamma=0.999, norm_obs_keys=["observation"])
        venv = VecMonitor(venv, info_keywords=vec_monitor_keywords)

        if clone_from is not None:
            clone_vecnorm_stats(clone_from, venv, freeze_stats=freeze_stats)
        elif resume:
            vecnorm_path = os.path.join(ckpt_path_, "vecnorm.pt")
            venv = load_vecnorm_strict(venv, vecnorm_path, freeze_stats=freeze_stats)
            restore_curriculum_stage(ckpt_path_, venv)
        else:
            raise Exception()
        # лог полезных info (в т.ч. 'task' для пер-тасковых метрик)
        #venv = VecMonitor(venv, info_keywords=("is_success", "distance", "task"))
        if venv is None:
            raise Exception()
        return venv

    raise Exception()
    # 4) Без нормализации — одиночный Monitor
    return Monitor(env, info_keywords=("is_success", "distance", "task"))





# ======================== Периодический viewer во время обучения ========================
import mujoco
from model_viewer import *

def save_model_builder(args, env, model, env_builder, vec_monitor_keywords):
    def save_model(ckpt_path):
        model_path = os.path.join(ckpt_path, "model.zip")
        model.save(model_path)
        print(f"[train] saved model: {model_path}")
        if args.normalize:
            vecnorm_path = os.path.join(ckpt_path, "vecnorm.pt")
            save_vecnorm_strict(env, vecnorm_path)
            print(f"[train] saved VecNormalize: {vecnorm_path}")




        

        
    return save_model

def save_training_builder(args, env, model, env_builder, vec_monitor_keywords):
    save_model = save_model_builder(args, env, model, env_builder, vec_monitor_keywords)
    def save_training(ckpt_path):
        save_model(ckpt_path)

        if True:
            replay_buffer_path = os.path.join(ckpt_path, "replay_buffer.pkl")
            model.save_replay_buffer(replay_buffer_path)
            print(f"[train] saved replay buffer: {replay_buffer_path}")

        meta_path = os.path.join(ckpt_path, "meta.json")
        curriculum = env.env_method("get_curriculum_stage")
        stamp = time.strftime("%Y%m%d_%H%M%S")

        meta = {
            "timestamp": stamp,
            "num_timesteps": model.num_timesteps,
            "curriculum_stage": curriculum,
        }

        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)


        env__ = make_vec_env_train(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=True, ckpt_path=ckpt_path, dummy_env=True)
        clone_vecnorm_stats(env, env__, True)


        print("Evaluation on saving...")
        # print("Original model")
        # rate_orig = evaluate_model(env, model)
        
        print("Restored model")
        vecnorm_path = os.path.join(ckpt_path, "vecnorm.pt")
        env_ = make_env_demo(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=True, ckpt_path=ckpt_path)
        model_ = SAC.load(os.path.join(ckpt_path, "model.zip"), env=env, tensorboard_log=args.tb_log, print_system_info=False)
        rate_restored = evaluate_model(env_, model_)            
    return save_training



# ======================== ТРЕНИРОВКА / ДЕМО ========================
def train_sac_her(args, env_builder, curriculum_callback=None, vec_monitor_keywords=None):
    

    env = make_vec_env_train(args, env_builder=env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=args.resume)

    # 2) если резюмируем — подхватим последний чекпойнт
    ckpt_path = args.ckpt_path or ( _latest_ckpt(args.ckpt_dir) if args.resume else "" )

    # # если normalize включён — загрузим соответствующие статы, чтобы размеры/масштабы совпали
    # if resume and args.normalize:
    #     # предполагаем имя вида model_step_123456.zip -> vecnormalize_step_123456.pkl
    #     tag = os.path.basename(ckpt_path).replace("model_", "").replace(".zip", "")
    #     vn_candidate = os.path.join(args.ckpt_dir, f"vecnormalize_{tag}.pkl")
    #     env = load_vecnorm_if_any(env, vn_candidate)

    # 3) модель
    model_type = args.model.lower()
    if args.resume:

        if args.normalize:
            env = load_vecnorm_strict(env, os.path.join(ckpt_path, "vecnorm.pt"), freeze_stats=False)

        print(f"[train] resume from {ckpt_path}")
        
        if model_type == "sac+her":
            model = SAC.load(os.path.join(ckpt_path, "model.zip"), env=env, tensorboard_log=args.tb_log, print_system_info=False)
            if True:
                # replay_buffer_step_*.pkl
                
                rb_path = os.path.join(ckpt_path, f"replay_buffer")
                try:
                    model.load_replay_buffer(rb_path)
                    print(f"[train] loaded replay buffer: {rb_path}")
                except Exception as e:
                    print(f"[train] replay buffer load failed: {e}")
            evaluate_model(env, model)
        elif model_type == "tqc":
            model = TQC.load(os.path.join(ckpt_path, "model.zip"), env=env, tensorboard_log=args.tb_log, print_system_info=False)
        else: 
            raise Exception()
    else:    
        # HER-буфер: можно сэмплировать только после конца 1-го эпизода → задержим старт
        max_ep_len = get_max_ep_len_from_any(env)
        learning_starts = max(args.learning_starts, max_ep_len + 1)

        # Совместимо с n_envs>1: step-based обновления
        train_freq_steps = args.train_freq_steps if args.train_freq_steps > 0 else max_ep_len
        train_freq = (train_freq_steps, "step")
        gradient_steps = args.gradient_steps  # -1 → столько же градиентных шагов, сколько собрано
        if model_type == "sac+her":
            model = SAC(
                policy="MultiInputPolicy",            # Dict-obs (GoalEnv) — необходимо для HER
                env=env,
                replay_buffer_class=HerReplayBuffer,  # HER как буфер (SB3)
                replay_buffer_kwargs=dict(
                    n_sampled_goal=args.n_sampled_goal,
                    goal_selection_strategy=args.goal_strategy,
                    copy_info_dict=True,
                ),
                buffer_size=args.buffer_size,
                batch_size=args.batch_size,
                gamma=args.gamma,
                learning_rate=args.lr,
                ent_coef=args.ent_coef,
                target_entropy=args.target_entropy,
                learning_starts=learning_starts,
                train_freq=train_freq,
                gradient_steps=gradient_steps,
                verbose=1,
                device="auto",
                tensorboard_log=args.tb_log,
                stats_window_size=args.stats_window_size,  # сглаживание mean-метрик в консоли
            )
        elif model_type == "tqc":
            model = TQC(
                policy="MultiInputPolicy",            # Dict-obs (GoalEnv) — необходимо для HER
                env=env,
                batch_size=args.batch_size,
                gamma=args.gamma,
                learning_rate=args.lr,
                ent_coef=args.ent_coef,
                target_entropy=args.target_entropy,
                learning_starts=learning_starts,
                train_freq=train_freq,
                gradient_steps=gradient_steps,
                verbose=1,
                device="auto",
                tensorboard_log=args.tb_log,
                stats_window_size=args.stats_window_size,  # сглаживание mean-метрик в консоли
            )       
        else:
            raise Exception()     
        print(f"[train] n_envs={args.n_envs}, max_ep_len={max_ep_len}, "
            f"learning_starts={learning_starts}, train_freq={train_freq}, gradient_steps={gradient_steps}")

    if curriculum_callback is None:
        # Колбэки: куррикулам + метрика + (опц.) периодический viewer + EvalCallback
        boundaries = [int(x) for x in args.curr_boundaries.split(",")] if args.curr_boundaries else [100_000, 200_000]
        curriculum_callback = CurriculumCallback(boundaries=boundaries)
    callback_list: List[BaseCallback] = [
        curriculum_callback,
        SuccessMetricsCallback(window=args.stats_window_size),
        MultiTaskSuccessCallback(window=args.stats_window_size, print_every=100),        
    ]

    # Периодический viewer
    
    def _single_env_factory_for_viewer(clone_from):
        demo_env = make_env_demo(args, env_builder=env_builder, clone_from=clone_from, vec_monitor_keywords=vec_monitor_keywords, train_mode_flag=False)
        return demo_env




    if args.pv_enabled:
        pv_cb = PeriodicViewerCallback(
            make_single_env_fn=_single_env_factory_for_viewer,
            pv_every=args.pv_every,
            pv_episodes=args.pv_episodes,
            pv_slowdown=args.pv_slowdown,
            pv_stage=args.pv_stage,
            normalize=args.normalize,
        )
        callback_list.append(pv_cb)

    save_training = save_training_builder(args, env, model, env_builder, vec_monitor_keywords)

    # периодическое сохранение
    if args.save_every > 0:
        callback_list.append(CheckpointEverythingCallback(
            save_model_fn=save_training,
            ckpt_dir=args.ckpt_dir,
            save_every=args.save_every,
            verbose=1,
        ))


    eval_env = make_env_demo(args, env_builder=env_builder, clone_from=env, vec_monitor_keywords=vec_monitor_keywords)
    eval_cb = EvalCallbackOrig(
        eval_env=eval_env,#_single_env_factory_for_viewer(train_mode=False)(),
        n_eval_episodes=30,
        eval_freq=args.eval_freq, #max(10_000, train_freq_steps),
        deterministic=True,
        render=False,
        verbose=1
    )
    
    callback_list.append(eval_cb)

    from mujoco_debugging.trajectory_logger import TrajectoryLoggerCallback
    trajectory_logger = TrajectoryLoggerCallback(os.path.join(args.ckpt_dir, "logs/traj"), store_every=2*60)            
    callback_list.append(trajectory_logger)

    # log_interval — для off-policy: "эпизодов между логами" (реже печатать таблицу).
    model.learn(total_timesteps=args.train_steps,
                tb_log_name=args.tb_name,
                callback=callback_list,
                log_interval=args.log_interval)
    save_training(os.path.join(args.ckpt_dir, "last"))



def replay_step(args, env_builder, vec_monitor_keywords=None):
    if args.replay_step == -1:
        raise Exception()
    eval_env = make_vec_env_train(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=False, dummy_env=True)
    with open(args.replay_trajectory, "rb") as f:
        trajectory = pickle.load(f)
    rec = trajectory[args.replay_step]
    reward, components = eval_env.envs[0].compute_reward(rec["achieved"], rec["desired"], rec["info"], need_components=True)    
    print(f"Total: {reward}")
    for k in components:
        print(f"{k}: {components[k]}")

from sb3_contrib import TQC

def demo_sac_her(args, env_builder, vec_monitor_keywords=None):
    eval_env = make_env_demo(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=True)
    env = make_env_demo(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=True, train_mode_flag=False)

    model_type = args.model.lower()
    if model_type == "sac+her":
        model = SAC.load(os.path.join(args.ckpt_path, "model.zip"), env=env)  # для HER грузим с env
    elif model_type == "tqc":
        model = TQC.load(os.path.join(args.ckpt_path, "model.zip"), env=env)  # для HER грузим с env
    else:
        raise Exception()

    evaluate_model(eval_env, model)


    # корректное извлечение базовой среды для viewer
    inner, is_vec = first_inner_env(env)     # может быть Monitor/VecMonitor
    base = unwrap_to_base(inner)             # снимаем обёртки → TouchCube3DOF

    step_wall = args.slowdown * (base.dt * base.substeps)

    with mujoco.viewer.launch_passive(base.model, base.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        for ep in range(args.demo_episodes):
            obs = reset_robust(env)          # ОБЯЗАТЕЛЬНО reset перед каждым эпизодом
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=True)
                obs, info, done = step_robust(env, act)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)
        print("[demo] finished")

def evaluate_model(env, model, curriculum_stage=None):
    _is_success_buffer = []
    def _log_success_callback(locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        info = locals_["info"]
        if locals_["done"]:
            maybe_is_success = info.get("is_success")
            if maybe_is_success is not None:
                _is_success_buffer.append(maybe_is_success)

    print("Policy evaluation...")
    episode_rewards, episode_lengths = evaluate_policy(
        model,
        env,
        n_eval_episodes=100,
        render=False,
        deterministic=False,
        return_episode_rewards=True,
        warn=True,
        callback=_log_success_callback,
    )
    curriculum_stage = env.env_method("get_curriculum_stage")
    print(f"Curriculum stage: {curriculum_stage}")
    sucess_rate = sum(_is_success_buffer)/len(_is_success_buffer)
    print(f"Success rate: {sucess_rate}")
    return sucess_rate


# ======================== CLI ========================
def build_argparser():
    p = argparse.ArgumentParser(description="SAC+HER (parallel + curriculum + periodic viewer + eval) for TouchCube3DOF")

    # Режимы
    p.add_argument("--model", type=str, default="sac+her")

    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--demo-episodes", type=int, default=0)
    p.add_argument("--model-path", type=str, default="sac_her_touchcube_parallel.zip")
    p.add_argument("--slowdown", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=None)


    p.add_argument("--ckpt-dir", type=str, default="./checkpoints",
                help="Папка для периодических чекпойнтов")
    p.add_argument("--save-every", type=int, default=50000,
                help="Сохранять чекпойнт каждые N шагов обучения (0 = выкл)")
    p.add_argument("--resume", action="store_true",
                help="Продолжить обучение из чекпойнта (--ckpt-path или последний в --ckpt-dir)")
    p.add_argument("--ckpt-path", type=str, default="",
                help="Путь к .zip модели для рестарта (если пусто — берётся последний из --ckpt-dir)")
    p.add_argument("--resume-buffer", action="store_true",
                help="Подгрузить replay buffer из чекпойнта, если есть")      

    # Параллельные среды
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--env-type", type=str, default="subproc", choices=["dummy", "subproc"])

    # HER / геометрия успеха
    p.add_argument("--thresh", type=float, default=0.065)
    p.add_argument("--success-exit", type=float, default=0.075)
    p.add_argument("--success-hold", type=int, default=5)
    p.add_argument("--gamma", type=float, default=0.98)

    # Shaping
    p.add_argument("--w-dist", type=float, default=4.0)
    p.add_argument("--w-top", type=float, default=1.6)
    p.add_argument("--top-margin", type=float, default=0.03)
    p.add_argument("--w-elbow", type=float, default=1.0)
    p.add_argument("--elbow-margin", type=float, default=0.06)
    p.add_argument("--dist-cap", type=float, default=0.10)

    # Действия
    p.add_argument("--act-l2", type=float, default=1e-3)
    p.add_argument("--act-rate-l2", type=float, default=5e-3)
    p.add_argument("--action-smooth", type=float, default=0.85)
    p.add_argument("--action-scale-mul", type=float, default=0.9)
    p.add_argument("--ignore-base-termination", action="store_true")

    # «ускорители» без правки исходника
    p.add_argument("--base-substeps", type=int, default=0)
    p.add_argument("--inner-action-scale-mul", type=float, default=1.0)

    # HER / SAC гиперпараметры
    p.add_argument("--n-sampled-goal", type=int, default=4)
    p.add_argument("--goal-strategy", type=str, default="future", choices=["future", "final", "episode"])
    p.add_argument("--buffer-size", type=int, default=600_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", default="auto_0.05")
    p.add_argument("--target-entropy", type=str, default="-3.5")
    p.add_argument("--learning-starts", type=int, default=0,
                   help="если 0 — автоматически max_ep_len+1; иначе использовать заданное значение")

    # Step-based обучение (совместимо с n_envs>1)
    p.add_argument("--train-freq-steps", type=int, default=0,
                   help="K для train_freq=(K,'step'); 0 → автоматически = max_ep_len")
    p.add_argument("--gradient-steps", type=int, default=-1,
                   help="-1 → столько же шагов градиента, сколько собрано в rollout")
    
    p.add_argument("--eval-freq", type=int, default=30000)

    # Логи/нормализация
    p.add_argument("--tb-log", type=str, default="./tb_logs")
    p.add_argument("--tb-name", type=str, default="SAC_HER_TouchCube_ParCurr")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--vecnorm-path", type=str, default="vecnormalize_touchcube_parallel.pkl")
    p.add_argument("--stats-window-size", type=int, default=100,
                   help="окно усреднения метрик rollout/* (успех/длина/награда) в консоли/TB")
    p.add_argument("--log-interval", type=int, default=50,
                   help="для off-policy: кол-во эпизодов между логами (реже печатать таблицу)")



    # Curriculum
    p.add_argument("--curr-boundaries", type=str, default="150000,350000")
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--curriculum-start", type=int, default=-1)

    # Periodic viewer во время обучения
    p.add_argument("--pv-enabled", action="store_true",
                   help="Показывать MuJoCo viewer во время обучения")
    p.add_argument("--pv-every", type=int, default=10000,
                   help="Период (в шагах обучения) между показами viewer")
    p.add_argument("--pv-episodes", type=int, default=2,
                   help="Сколько эпизодов показывать в каждом запуске viewer")
    p.add_argument("--pv-slowdown", type=float, default=3.0,
                   help="Коэффициент замедления анимации в viewer")
    p.add_argument("--pv-stage", type=int, default=0,
                   help="Curriculum-стадия для демо viewer (0 = лёгкая)")
    
    # Перенесённые штрафы манипулятора
    p.add_argument("--lambda-posture", type=float, default=1.0)
    p.add_argument("--lambda-energy", type=float, default=1.0)
    p.add_argument("--lambda-floor", type=float, default=1.0)
    p.add_argument("--w-push-contact", type=float, default=1.0)
    p.add_argument("--w-push-disp", type=float, default=10.0)
    p.add_argument("--w-push-vel", type=float, default=0.5)
    p.add_argument("--lambda-limit", type=float, default=1e-3)
    p.add_argument("--limit-width", type=float, default=0.15)
    p.add_argument("--time-penalty-scale", type=float, default=1.0)

    p.add_argument("--replay_trajectory", type=str, default="")
    p.add_argument("--replay_step", type=int, default=-1)

    p.add_argument("--use_mocap", type=int, default=-1)

    return p


