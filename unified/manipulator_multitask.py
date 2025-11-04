"""
python unified/manipulator_multitask.py \
  --n-envs 8 --env-type subproc --normalize \
  --train-steps 600000 --curr-boundaries 150000,350000 \
  --ignore-base-termination \
  --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 \
  --action-smooth 0.85 --action-scale-mul 0.95 \
  --ent-coef auto_0.05 --target-entropy -3.5 \
  --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 1 \
   --tasks touch,lift --task-probs 0.6,0.4
"""



# multitask_runner.py
import numpy as np
import argparse
from typing import Callable, NamedTuple, List
import mujoco
import gymnasium as gym
from gymnasium import spaces
from collections import deque


# забираем всё из вашего базового скрипта (алгоритм, callbacks, utils, TouchCube*, TouchCubeHER_Shaped и т.д.)
from touch_the_cube_dense_v2_vectorized import *  # noqa: F401,F403

from multitask_dispatching import *
# =========================
# Билдеры и сборка MultiTask
# =========================


def _build_touch(base_env: TouchCube3DOF, args, train_mode: bool) -> gym.Env:
    env = make_task_wrapper(base_env, args, train_mode)  # используем вашу дефолтную обёртку
    setattr(env, "task_name", "touch")
    return env

# регистрируем «touch» по умолчанию: длина one-hot = 2 (под будущие touch/lift)
register_task("touch", _build_touch, [1, 0])
# пример для будущей задачи:
# from my_pick_and_lift import build_pick_and_lift
# register_task("lift", build_pick_and_lift, [0, 1])



# ========= Pick & Hold (lift) — HER-совместимая обёртка поверх TouchCubeHER_Shaped c куррикулумом =========
class PickAndHoldHER_Shaped(TouchCubeHER_Shaped):
    """
    Фазы (подцели):
      0: reach_far   — ||eef - cube|| < d_far
      1: reach_close — ||eef - cube|| < d_close
      2: pinch       — обе створки касаются куба
      3: lift        — cube_z >= z_target и (опц.) pinch, удержать hold_steps

    Куррикулам: set_curriculum_stage(s) выбирает, какая фаза считается «успехом эпизода».
    """

    def __init__(self, base_env: TouchCube3DOF, *,
                 lift_h: float = 0.1,
                 hold_steps: int = 6,
                 pinch_required: bool = True,
                 w_lift: float = 1.0,

                 # --- Новые веса: плотный захват и анти-«один палец»
                 w_grasp_dense: float = 1.5,
                 onefinger_pen: float = 0.35,
                 # follow-фильтры (чуть строже, чтобы не поощрять «тычки»)
                 follow_vmin: float = 0.02,
                 follow_cos_min: float = 0.6,

                 # бонусы за прохождение фаз (разово при первом достижении)
                 bonus_reach_far: float = 0.2,
                 bonus_reach_close: float = 0.4,
                 bonus_pinch: float = 0.6,
                 **kw):
        self.add_pinch_obs = True
        super().__init__(base_env=base_env, **kw)
        self.lift_h = float(lift_h)
        self.hold_steps_default = int(hold_steps)
        self.pinch_required = bool(pinch_required)
        self.w_lift = float(w_lift)

        self.w_grasp_dense = 2.0
        self.onefinger_pen = float(onefinger_pen)

        self.bonus_reach_far = float(bonus_reach_far)
        self.bonus_reach_close = float(bonus_reach_close)

        # пороги фаз (могут меняться в set_curriculum_stage)
        self.d_far = 0.12
        self.d_close = 0.06
        self.hold_steps = self.hold_steps_default

        # состояние эпизода
        self._z_target = None
        self._lift_hold_streak = 0
        self._phase_seen = {0: False, 1: False, 2: False, 3: False}  # для «разовых» бонусов
        self._ever_success = False

        # какая фаза сейчас является «целью успеха эпизода» (куррикулам)

        self.w_phase = float(0.25)      # вес фазового shaping-а (подберите 0.15–0.35)
        self.use_phase_pbrs = True      # включатель фазового PBRS

       

        # внутри __init__ после порогов pinch EMA
        self.rehearse_prob = 0.15 #0.35         # доля эпизодов-«разминок» на ранних фазах
        self.rehearse_geom = True         # геометрическое распределение в сторону более близких фаз

        self.b_lift_step  = 0.20  # маленький + за каждый шаг в lift

        self.use_sparse_step_bonuses = True


        # self.ws_lift_thresh = 0.75   # для lift можно строже
        # self.ws_drop_eps    = 0.02   # минимальная "разгрузка" от мира, чтобы засчитать прогресс

        self.ws_lift_thresh = 0.85
        self.ws_drop_eps    = 0.01


        self.ws_alpha       = 0.25 #1.0    # степень для масштаба step-бонусов по (1 - world_support)

        self.pushdown_pen = 0.6     # сила штрафа за «вдавливание» (подберите 0.4–0.8)
        self.press_open_pen = 0.3  # очень мягкий штраф за «опора на мир при открытой клешне»


        # ---- keep reach habit on s=3 (latched PBRS) ----
        self.keep_reach_until_pinch = True
        self.s3_reach_window = 40        # шагов после reset, пока "подлёт" релевантен
        self.s3_reach_sigma  = 0.06      # м, φ(d)=exp(-d/σ)
        self.s3_reach_weight = 0.25      # доля от веса reach на s=2

        from collections import deque

        # --- Reliable Grasp: object follows gripper without world support ---
        self._hist_len = 8
        self._kin_hist = deque(maxlen=self._hist_len)  # [(t, eef(3), obj(3))]
        self._ema_beta = 0.2
        self._ema_follow = 0.0
        self._ema_world_support = 0.0

        # пороги события
        self.follow_vmin = 0.005        # м/с: хват должен реально двигаться
        self.follow_cos_min = 0.5      # косинусное сходство скоростей
        self.support_max_frac = 0.35   # какую долю "мира" допускаем
        self.grasp_score_min = 0.55    # порог итогового grasp_score
        self.recent_touch_horizon = 6  # шагов для "двустороннего" касания (если есть клешня)

        # удержание события на стадии (как раньше у pinch)
        self._grasp_hold_streak = 0

        self.grasp_hold_steps = 2

        # === Grip-effort PBRS (новое) ===
        self.w_grip_pbrs = 1.2           # вес PBRS по усилию захвата
        self._grip_phi_last = 0.0        # прошлое значение потенциала

        # нормировки (см. forcerange в model.xml)
        self._tau_arm_norm  = 10.0       # ~ forcerange актуаторов плеча/локтя
        self._tau_grip_norm = 10.0       # ~ forcerange a_grip

        # подавление "мир держит"
        self.ws_grip_alpha = 0.6         # чем больше — тем сильнее штрафуем опору о мир
        # гейт "вдавливаем вниз"
        self.push_z_gate = 0.012         # м/шаг: начиная с ~1.2 см/шаг считаем это прижиманием
        self.grip_boost_bilat = True     # усиливать метрическую за счёт двусторонности контакта

        # индексы степеней свободы для чтения qfrc_actuator
        m = self.base.model
        self._dof_yaw   = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_yaw")])
        self._dof_pitch = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_pitch")])
        self._dof_elbow = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_elbow")])
        if getattr(self.base, "has_gripper", False):
            self._dof_grip  = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_l")])
        else:
            self._dof_grip = None

        # шкала сил контакта по массе куба (≈ 3·mg — "уверенный" пинч)
        g_mag = float(np.linalg.norm(m.opt.gravity))
        m_cube = float(m.body_mass[self.base.cube_body])
        self._pinch_norm_newton = max(1e-6, 3.0 * m_cube * g_mag)

        # --- Phase-free reward weights ---
        self.w_press = 0.8      # штраф за опору на мир (не дискретный, а непрерывный)
        # self.w_share можно не вводить: используем уже существующий onefinger_pen через (1 - bilat)

        # ---- Suffix Replay (Backplay) конфиг ----
        self.suffix_replay_prob = 0.30   # вероятность стартовать эпизод из «хвоста» успеха
        self.suffix_horizons_sec = [1.0, 2.0]  # брать снимки за 1–2 c до финала
        self.suffix_bank_capacity = 200   # сколько эпизодов с успехом хранить

        # шум (небольшой), чтобы не переобучаться на ровно тот же кадр
        noise_alpha = 0.5
        self.noise_cube_pos = 0.005*noise_alpha   # м
        self.noise_cube_vel = 0.05*noise_alpha    # м/с
        self.noise_arm_q   = 0.02*noise_alpha     # рад
        self.noise_arm_dq  = 0.20*noise_alpha     # рад/с
        self.noise_grip_q  = 0.03*noise_alpha     # рад

        # адреса для freejoint куба (qpos:7, qvel:6) — чтобы вносить шум точечно
        jid_cube_free = mujoco.mj_name2id(self.base.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self._cube_qadr = int(self.base.model.jnt_qposadr[jid_cube_free])  # qpos-адрес
        self._cube_dadr = int(self.base.model.jnt_dofadr[jid_cube_free])   # qvel-адрес

        # предрасчёт горизонтов ...
        self._h_steps = [
            max(1, int(sec / (self.base.dt * self.base.substeps)))
            for sec in self.suffix_horizons_sec
        ]

        # буфер кадров эпизода
        from collections import deque
        self._ep_state_ring = deque(maxlen=max(self._h_steps) + 5)

        # --- ГРУППОВЫЙ банк: root_id -> deque[снапшоты]
        self.suffix_groups_capacity = 120                 # макс. число уникальных "корневых" траекторий
        self.suffix_per_group_capacity = max(6, len(self._h_steps) * 3)  # сколько кадров храним на группу
        self._suffix_groups: dict[int, deque] = {}        # {root_id: deque([state_dict, ...])}
        self._suffix_group_order = deque()                # FIFO порядок для выселения групп при переполнении

        # учёт корней эпизодов
        self._root_counter = 0
        self._ep_root_id: int | None = None

        # флаг тренировочного режима
        self._train_mode = True



    def observation_extra_size(self):
        extra_dim = super().observation_extra_size()

        return extra_dim

    def reset_ema(self):
        super().reset_ema()


    def _update_ema_states(self, base_obs: np.ndarray):
        super()._update_ema_states(base_obs)



    def _make_observation_arr(self, base_obs: np.ndarray) -> List:
        parts = super()._make_observation_arr(base_obs)
        return parts


    # ---------- helpers ----------
    def _eef(self):   return self.base._eef_pos()
    def _cube(self):  return self.base._cube_pos()
    def _elbow_z(self): return float(self.base.data.xpos[self.elbow_bid][2])

    def _distance_abs(self) -> float:
        return float(np.linalg.norm(self._cube() - self._eef()))

    def _pinch(self) -> bool:
        return bool(self.base._pinch_both_fingers_on_cube()) if self.base.has_gripper else False

    # ---------- curriculum API ----------
    def set_curriculum_stage(self, stage: int):
        """
        s=0 → успех=reach_far; s=1 → reach_close; s=2 → pinch; s>=3 → lift.
        Также подстраивает пороги/удержание/плавность действия.
        """
        s = int(np.clip(stage, 0, 4))
        super().set_curriculum_stage(s)
        
        if s <= 0:
            self.d_far, self.d_close = 0.14, 0.08
            self.hold_steps = max(3, self.hold_steps_default - 2)
            #self.action_smooth, self.action_scale_mul = 0.92, 1.1
        elif s == 1:
            self.d_far, self.d_close = 0.12, 0.065
            self.hold_steps = max(5, self.hold_steps_default - 1)
            #self.action_smooth, self.action_scale_mul = 0.88, 1.0
        else:
            self.d_far, self.d_close = 0.10, 0.065
            self.hold_steps = max(6, self.hold_steps_default)
            #self.action_smooth, self.action_scale_mul = 0.86, 0.95
        # else:  # s >= 3
        #     self.d_far, self.d_close = 0.10, 0.050
        #     self.hold_steps = max(7, self.hold_steps_default + 1)
            #self.action_smooth, self.action_scale_mul = 0.85, 0.90

    def set_rehearsal(self, prob: float, geom: bool | None = None):
        self.rehearse_prob = float(prob)
        if geom is not None:
            self.rehearse_geom = bool(geom)

    def _sample_train_stage(self) -> int:
        """Выбираем учебную фазу на эпизод: <= self.stage."""
        s = int(self.stage)
        if s <= 0:
            return s
        import random
        if random.random() >= self.rehearse_prob:
            return s  # чаще тренируем текущую фазу
        # иначе берём одну из предыдущих: 0..s-1
        if self.rehearse_geom:
            # геометрия: чем ближе к текущей, тем чаще
            # p(k) ~ (1-p)^k p  для k=0..s-1
            p = 0.5
            k = 0
            while k < s-1 and random.random() > p:
                k += 1
            return s - 1 - k
        else:
            return random.randint(0, s-1)


    # === Kinematics history ===
    def _update_kin_hist(self):
        # используем счётчик базовой среды, чтобы время росло ровно в sim-шагах
        t = self.base._step_count * (self.base.dt * self.base.substeps)
        self._kin_hist.append((t, self._eef().copy(), self._cube().copy()))

    def _instant_velocities(self):
        if len(self._kin_hist) < 2:
            return np.zeros(3), np.zeros(3), 0.0
        (t0, pe0, po0), (t1, pe1, po1) = self._kin_hist[-2], self._kin_hist[-1]
        dt = max(1e-6, t1 - t0)
        ve = (pe1 - pe0) / dt
        vo = (po1 - po0) / dt
        return ve, vo, dt

    # === Follow score: объект следует хвату ===
    def _follow_score(self) -> float:
        ve, vo, _ = self._instant_velocities()
        ve_n = np.linalg.norm(ve)
        vo_n = np.linalg.norm(vo)
        if ve_n < self.follow_vmin:
            s = 0.0
        else:
            rel_err = np.linalg.norm(vo - ve) / (ve_n + 1e-6)
            base = np.clip(1.0 - rel_err, 0.0, 1.0)
            cos = float(np.dot(ve, vo) / (max(ve_n * vo_n, 1e-6)))
            dir_gate = np.clip((cos - self.follow_cos_min) / (1.0 - self.follow_cos_min + 1e-6), 0.0, 1.0)
            s = base * dir_gate
        # EMA от «дребезга»
        self._ema_follow = (1 - self._ema_beta) * self._ema_follow + self._ema_beta * s
        return float(self._ema_follow)

    def _recent_two_finger_touches(self) -> bool:
        # если клешня есть — хотим мягкую проверку двустороннего касания
        if getattr(self.base, "has_gripper", False):
            return bool(self.base._pinch_both_fingers_on_cube())
        return True  # без клешни — не гейтим

    def _reliable_grasp(self, ws_now: float):
        """
        Возвращает (ok:bool, score:float, details:dict).
        База: активный вариант (мгновенные ve/vo + статический режим + двусторонность).
        Дополнительно: усилие схвата g_eff (учитывает world_support и прижим вниз).
        """
        # EMA — только для логов/награды, не для жёсткого гейтинга
        self._ema_world_support = (1 - self._ema_beta) * self._ema_world_support + self._ema_beta * float(ws_now)

        # мгновенные скорости
        ve, vo, _ = self._instant_velocities()
        ve_n = float(np.linalg.norm(ve))
        vo_n = float(np.linalg.norm(vo))
        cos = float(np.dot(ve, vo) / max(ve_n * vo_n, 1e-6))

        if ve_n >= self.follow_vmin:
            rel_err = float(np.linalg.norm(vo - ve) / (ve_n + 1e-6))
            base = float(np.clip(1.0 - rel_err, 0.0, 1.0))
            dir_gate = float(np.clip((cos - self.follow_cos_min) / (1.0 - self.follow_cos_min + 1e-6), 0.0, 1.0))
            s_follow = base * dir_gate
        else:
            # статический хват: оба почти неподвижны и есть двустороннее касание
            s_follow = 1.0 if (vo_n < self.follow_vmin * 0.6 and self._recent_two_finger_touches()) else 0.0

        # EMA только для отчётности
        self._ema_follow = (1 - self._ema_beta) * self._ema_follow + self._ema_beta * s_follow

        # двусторонность и компоненты "эффективного усилия"
        bilat, fL, fR = self._bilateral_contact_balance()
        # предыдущая и текущая высота для анти-пуш гейта
        if len(self._kin_hist) < 2:
            z0 = z1 = float(self._cube()[2])
        else:
            z0 = float(self._kin_hist[-2][2][2])
            z1 = float(self._kin_hist[-1][2][2])

        g_eff, phi_g, det_g = self._effective_grip_strength(ws_now=ws_now, z_prev=z0, z_next=z1,
                                                             fL=fL, fR=fR, bilat=bilat)

        # мягко усиливаем follow-score через силу захвата (без жёсткого порога)
        s = s_follow * (0.3 + 0.7 * g_eff)

        support_now = float(ws_now)  # моментальное значение для гейтинга
        ok = ((self._ema_follow >= self.grasp_score_min) or (s >= self.grasp_score_min)) \
            and (support_now <= self.support_max_frac) \
            and self._recent_two_finger_touches()

        details = {
            "follow": float(self._ema_follow),
            "world_support": support_now,
            "cos": cos, "ve": ve_n, "vo": vo_n,
            "bilateral": bilat,
            "grip_eff": g_eff, "grip_phi": phi_g
        }
        details.update(det_g)
        return ok, float(self._ema_follow), details



    # --- Сумма сил контактов по левой/правой створке; баланс 0..1 (1 = двусторонний) ---
    def _bilateral_contact_balance(self):
        """
        Возвращает: balance(0..1), f_left, f_right.
        Суммируем величину контактной силы (|fn|+|ft|) для контактов cube<->finger_L / cube<->finger_R.
        """
        if not getattr(self.base, "has_gripper", False):
            return 1.0, 0.0, 0.0
        m, d = self.base.model, self.base.data
        cube_gid = self.base.cube_gid
        left_set  = set(self.base.fing_l_gids)
        right_set = set(self.base.fing_r_gids)
        buf = np.zeros(6, dtype=np.float64)
        fL = fR = 0.0
        for i in range(int(d.ncon)):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if cube_gid not in (g1, g2):
                continue
            mujoco.mj_contactForce(m, d, i, buf)
            fn = abs(buf[0]); ft = (abs(buf[1]) + abs(buf[2]))
            fmag = float(fn + ft)
            other = g2 if g1 == cube_gid else g1
            if other in left_set:
                fL += fmag
            elif other in right_set:
                fR += fmag
        denom = max(fL + fR, 1e-8)
        balance = 2.0 * min(fL, fR) / denom   # 0..1
        return float(balance), float(fL), float(fR)

    def _joint_torques(self):
        """Абсолютные обобщённые усилия от актуаторов по DOF (|qfrc_actuator|)."""
        qfrc = self.base.data.qfrc_actuator
        tau_y = abs(float(qfrc[self._dof_yaw]))
        tau_p = abs(float(qfrc[self._dof_pitch]))
        tau_e = abs(float(qfrc[self._dof_elbow]))
        tau_g = abs(float(qfrc[self._dof_grip])) if self._dof_grip is not None else 0.0
        return tau_y, tau_p, tau_e, tau_g

    def _effective_grip_strength(self, ws_now: float, z_prev: float, z_next: float,
                                 fL: float, fR: float, bilat: float):
        """
        Возвращает (g_eff∈[0..1], φ_grip∈[0..1], детали).
        g_eff ↑ при росте крутящего момента схвата и минимальной парной силы pinch,
        и ↓ если держит мир (world_support) и/или есть прижим вниз "плечом".
        """
        ty, tp, te, tg = self._joint_torques()

        # нормированные моменты
        tau_arm = np.sqrt(ty*ty + tp*tp + te*te)
        tau_arm_n  = np.clip(tau_arm / (np.sqrt(3.0) * self._tau_arm_norm), 0.0, 1.5)
        tau_grip_n = np.clip(tg       / self._tau_grip_norm,               0.0, 1.5)

        # прокси "силы сжатия" из контактов: ограничиваем по min(fL,fR)
        pinch_n = np.clip(min(fL, fR) / self._pinch_norm_newton, 0.0, 1.5)

        # мир держит? — подавляем
        sfree = np.clip(1.0 - float(ws_now), 0.0, 1.0) ** self.ws_grip_alpha

        # прижим вниз (z падает) + высокие моменты руки → ещё подавление
        z_drop   = max(0.0, float(z_prev - z_next))
        push_gate = np.clip(z_drop / self.push_z_gate, 0.0, 1.0)
        anti_push = 1.0 - np.clip(0.6 * tau_arm_n * push_gate, 0.0, 0.9)

        # комбинируем (геометрическое среднее: нужен и момент схвата, и контактный пинч)
        base = np.sqrt(max(tau_grip_n * max(pinch_n, 0.15), 0.0))
        if self.grip_boost_bilat:
            base *= (0.4 + 0.6 * float(np.clip(bilat, 0.0, 1.0)))

        g_eff = float(np.clip(base * sfree * anti_push, 0.0, 1.0))
        # потенциальная функция из g_eff: плавная монотонная, в [0..1]
        phi_grip = float(np.log1p(4.0 * g_eff) / np.log1p(4.0))

        details = {
            "tau_grip": float(tg),
            "tau_arm":  float(tau_arm),
            "pinch_minN": float(min(fL, fR)),
            "sfree": sfree,
            "anti_push": anti_push,
            "eff": g_eff,
        }
        return g_eff, phi_grip, details


    def _snapshot_state(self) -> dict:
        # снимок полного состояния MuJoCo-базы
        return self.base.get_mj_state()
    
    def _suffix_sample(self):
        """Равновероятно по root-группам, затем случайный кадр внутри группы.
        Возвращает (root_id, deepcopy(state)) или (None, None) если пусто."""
        import random
        if not self._suffix_groups:
            return None, None
        roots = list(self._suffix_groups.keys())
        rid = random.choice(roots)
        group = self._suffix_groups.get(rid, None)
        if not group:
            return None, None
        st0 = random.choice(list(group))
        # глубокая копия, чтобы не испортить банк при _perturb_inplace
        st = {"qpos": st0["qpos"].copy(), "qvel": st0["qvel"].copy(), "ctrl": st0["ctrl"].copy()}
        return rid, st    

    def _perturb_inplace(self, st: dict):
        # лёгкий шум: рука + свободный куб
        qpos = st["qpos"]; qvel = st["qvel"]

        # 1) Рука (3 DOF) и схват
        qpos[:3] += np.random.normal(0.0, self.noise_arm_q, size=3)
        qvel[:3] += np.random.normal(0.0, self.noise_arm_dq, size=3)
        if self.base.has_gripper and qpos.shape[0] >= 4:
            qpos[3] += np.random.normal(0.0, self.noise_grip_q)
            qvel[3] += np.random.normal(0.0, self.noise_arm_dq)

        # 2) Куб (freejoint: pos(3)+quat(4), vel(6))
        i = self._cube_qadr; j = self._cube_dadr
        # сдвинем позицию, скорость — слегка; ориентацию не трогаем (кватернион — нормирован)
        qpos[i:i+3] += np.random.normal(0.0, self.noise_cube_pos, size=3)
        qvel[j:j+3] += np.random.normal(0.0, self.noise_cube_vel, size=3)

    def _restore_state(self, st: dict):
        # восстановление с прогоном forward и служебными сбросами
        self.base.set_mj_state(st)
        mujoco.mj_forward(self.base.model, self.base.data)
        # после восстановления обновим некоторые лэчи
        self._kin_hist.clear()
        self._ema_follow = 0.0
        self._ema_world_support = 0.0
        self._grasp_hold_streak = 0
        self._grasp_ever = False
        self._grip_phi_last = 0.0
        self._t_since_reset = 0

    def _record_step_state(self):
        # вызываем каждый step — складываем снимки в кольцо
        self._ep_state_ring.append(self._snapshot_state())

    def _push_success_suffixes(self):
        if not self._ep_state_ring:
            return

        # определяем корень; на всякий случай создадим, если его ещё нет
        rid = self._ep_root_id
        if rid is None:
            rid = self._root_counter
            self._root_counter += 1
            self._ep_root_id = rid

        # создаём группу при первом успехе этого root_id
        if rid not in self._suffix_groups:
            if len(self._suffix_groups) % 3 == 0:
                print(f"Replay groups count: {len(self._suffix_groups)}")
            from collections import deque
            self._suffix_groups[rid] = deque(maxlen=self.suffix_per_group_capacity)
            self._suffix_group_order.append(rid)
            # выселение старых групп при переполнении
            while len(self._suffix_group_order) > self.suffix_groups_capacity:
                old = self._suffix_group_order.popleft()
                self._suffix_groups.pop(old, None)
        else:
            print(f"Adding to {rid} with {len(self._suffix_groups[rid])} tracks.")

        group = self._suffix_groups[rid]

        last_idx = len(self._ep_state_ring) - 1
        for h in self._h_steps:
            if last_idx - h >= 0:
                st0 = self._ep_state_ring[last_idx - h]
                # глубокая копия
                group.append({
                    "qpos": st0["qpos"].copy(),
                    "qvel": st0["qvel"].copy(),
                    "ctrl": st0["ctrl"].copy(),
                })




    # ---------- reset ----------
    def reset(self, *, seed=None, options=None):
        # переспаун через родителя (он спаунит куб и считает PBRS)
        self._train_stage = int(self._sample_train_stage())

        obs, info = super().reset(seed=seed, options=options)
        cube_z = float(self.base._cube_pos()[2])
        self._z_target = cube_z + self.lift_h

        self._lift_hold_streak = 0
        self._phase_seen = {0: False, 1: False, 2: False, 3: False, 4: False}
        self._ever_success = False

        # прокинем в info цели лифта — важно для HER (copy_info_dict=True при создании буфера)
        info = dict(info) if isinstance(info, dict) else {}


        


        self._ws_prev = None

        # for s=3 "latched reach" shaping
        # for s=3 "latched reach" shaping — теперь относительно grasp
        self._grasp_ever = False
        self._t_since_reset = 0   


        # Reliable grasp buffers
        self._kin_hist.clear()
        self._ema_follow = 0.0
        self._ema_world_support = 0.0
        self._grasp_hold_streak = 0
        self._grasp_ever = False
        self._grip_phi_last = 0.0

        # --- Suffix replay reset (только в тренировке) ---
        self._ep_state_ring.clear()
        if self._suffix_groups: # and (self._train_mode):
            import random
            if random.random() < self.suffix_replay_prob:
                rid, st = self._suffix_sample()
                if st is not None:
                    self._perturb_inplace(st)
                    self._restore_state(st)
                    self._ep_root_id = int(rid)  # ВАЖНО: успехи реплея идут в ту же группу-«корень»
                    # пересобираем obs/info без base.reset_
                    obs_vec = self.base._get_obs()
                    cube_z = float(self.base._cube_pos()[2])
                    self._z_target = cube_z + self.lift_h
                    info = dict(info) if isinstance(info, dict) else {}
                    info["z_target"] = float(self._z_target)
                    info["target_phase"] = int(self._train_stage)
                    info["reset_mode"] = "suffix"
                    print("reading from bank")
                    return self._pack(obs_vec), info
                else:
                    print("Bank has no tracks.")

        # обычный путь: НОВЫЙ «корень»
        self._ep_root_id = self._root_counter
        self._root_counter += 1

        info["z_target"] = float(self._z_target)
        info["target_phase"] = int(self._train_stage)
        info["reset_mode"] = "normal"
        return obs, info
    
    def _phase_potential_vec(self, d_abs, grasp, z_ok):
        # бинарные фазовые индикаторы (каждый добавляет +1 к потенциалу)
        s0 = (d_abs < self.d_far)
        s1 = (d_abs < self.d_close)
        s3 = grasp
        #s4 = z_ok & (pinch | (not self.pinch_required))
        # суммируем: 0..4 (каждый следующий этап даёт ещё +1)
        return (s0.astype(np.float32) +
                s1.astype(np.float32) +
                s3.astype(np.float32)) #+
                #s4.astype(np.float32))


    def _z_phase_potential_vec(self, z: np.ndarray, z_target: np.ndarray) -> np.ndarray:
        """
        Возвращает количество достигнутых высотных ступеней (0..4) для батча.
        Ступени: 25%, 50%, 75%, 100% от запланированного подъёма (self.lift_h).
        """
        # прогресс подъёма относительно стартовой высоты z0 = z_target - lift_h
        # prog=0 -> на старте, prog=1 -> цель (0.25,0.5,0.75,1.0 — пороги ступеней)
        h = max(self.lift_h, 1e-8)
        prog = (z - (z_target - h)) / h            # shape: (B,)
        tiers = np.array([0.01, 0.03, 0.05, 0.125, 0.25, 0.50, 0.75, 1.00], dtype=np.float32)  # (4,)
        return (prog[:, None] >= tiers[None, :]).sum(axis=1).astype(np.float32)  # (B,)    

    # ---------- фазовая логика успеха ----------
    def _phase_flags(self, dist: float, grasp: bool, cube_z: float) -> dict:
        return {
            0: (dist < self.d_far),
            1: (dist < self.d_close),
            2: (dist < self.d_close),
            3: bool(grasp),  # успех фазы 3 = надёжный захват
            4: (cube_z >= float(self._z_target)) and (grasp or not self.pinch_required),
        }

    def _sparse_for_target_phase(self, flags: dict) -> float:
        """0 если достигнута целевая фаза (по куррикулуму), иначе -1."""
        return 0.0 if flags.get(self.stage, False) else -1.0
    




    def world_support(self_, *, include_friction: bool = True,
                    k_abs: float = 0.5,         # чувствительность по абсолютной силе мира ~ mg*k_abs
                    w_force_abs: float = 0.5,   # веса смешивания индексов (сумма не обяз. =1)
                    w_force_comp: float = 0.4,
                    w_count: float = 0.1,
                    eps: float = 1e-8,
                    ):
        """
        Оценивает, насколько сильно кубик опирается на МИР (0..1).
        Учитывает вертикальную опору (стол) и боковые подпоры (стены).

        include_friction: если True, учитывает и тангенциальные силы контактов (полезно при боковых подпорах).
        k_abs: масштаб чувствительности для абсолютного индекса по массе (mg). Меньше -> насыщение быстрее.
        *-weights: веса для смешивания компонент (см. ниже).

        Возвращает:
        score in [0,1], а при return_details=True ещё и словарь с компонентами.
        """

        self = self_.base

        # --- 1) подготовка наборов геомов ---
        # геомы робота (рука + eef + пальцы), чтобы отличать их от "мира"
        robot_gids = set(self.arm_non_eef_gids) | set(self.eef_gids)
        cube_gid   = int(self.cube_gid)

        # единичный вектор «вверх» по гравитации (для отладочной метрики, если понадобится)
        g = np.array(self.model.opt.gravity, dtype=float)

        # масса куба и «эталонная» сила
        cube_bid = int(self.cube_body)
        m = float(self.model.body_mass[cube_bid])
        mg = m * np.linalg.norm(g)

        # --- 2) суммируем контактные силы по миру и по роботу ---
        # Используем mj_contactForce -> сила в КОНТАКТНОЙ РАМКЕ (берём норму первых 3 компонент, force-only).
        Fw = 0.0  # суммарная сила контактов "мир↔куб"
        Fr = 0.0  # суммарная сила контактов "робот↔куб"
        Nw = 0    # счётчик мировых контактов
        Nr = 0    # счётчик робот-контактов



        # буфер под mj_contactForce
        cf = np.zeros(6, dtype=float)

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)

            # оставляем только контакты с КУБОМ
            if not (g1 == cube_gid or g2 == cube_gid):
                continue

            # оппонент куба
            other = g2 if g1 == cube_gid else g1

            # сила в контактной РАМКЕ (f_n, f_t1, f_t2, ...); берём либо только нормаль, либо норму силы
            mujoco.mj_contactForce(self.model, self.data, i, cf)
            if include_friction:
                fmag = float(np.linalg.norm(cf[:3]))
            else:
                fmag = float(max(cf[0], 0.0))  # нормальная составляющая (вперёд по нормали)

            # классификация: робот vs мир
            if other in robot_gids:
                Fr += fmag
                Nr += 1
            else:
                Fw += fmag
                Nw += 1

        # --- 3) индексы 0..1 ---
        # Абсолютный: растёт с суммой мировых сил и быстро насыщается около ~ k_abs * mg
        # (даже если робот почти не давит — этот индекс покажет "на столе ≈ 1")
        s_abs = 1.0 - np.exp(- Fw / (max(k_abs * mg, eps)))

        # Конкурентный: доля мира против робота (если робот начинает «брать на себя», индекс падает)
        s_comp = Fw / (Fw + Fr + eps)

        # Контактный: мягкая доля по счёту контактов, помогает быть чувствительным к "лёгкому" pinch
        s_cnt = Nw / (Nw + Nr + eps)

        # Итог: выпуклая смесь (веса можно подстроить; по умолчанию ориентируемся на силы)
        score = float(np.clip(w_force_abs * s_abs + w_force_comp * s_comp + w_count * s_cnt, 0.0, 1.0))


        return score


    # # ---------- reward (батчевый для HER) ----------
    # def compute_reward_gpt(self, achieved, desired, info_list):
    #     """
    #     PBRS + дельта-рост куба + other_penalty + sparse(по target_phase).
    #     Для батча используем target_phase из info['target_phase'] (если нет — берём self.stage).
    #     """
    #     F = make_dict_of_arrays(
    #         info_list,
    #         ["eef_prev", "elbow_z_prev", "eef", "elbow_z",
    #          "other_penalty", "other_phi", "other_phi_prev", 
    #          "grip_phi", "grip_phi_prev",
    #          "cube_z", "cube_z_prev", "z_target",
    #          "grasp", "grasp_prev", "grasp_score",
    #          "world_support", "world_support_prev",
    #          "wshare", "wshare_prev", 
    #          "t_since_reset",
    #          "grasp_ever",
             
    #          ],
    #          optional_keys={"bilateral": np.array([0], dtype=np.float32), "cube_pos": np.array([np.inf, np.inf, np.inf], dtype=np.float32)}
    #     )

    #     # PBRS (как в TouchCubeHER_Shaped)
    #     phi_prev = self.pbrs.phi(desired, F["eef_prev"], F["elbow_z_prev"])
    #     phi_next = self.pbrs.phi(desired, F["eef"],     F["elbow_z"])
    #     shaped   = self.pbrs.calc(phi_prev=phi_prev, phi_next=phi_next)[:, 0]  # (B,)

    #     grasp_relabel_ok = (np.linalg.norm(desired - F["cube_pos"], axis=1) < 0.03)

    #     # # лифтовый терм
    #     # dcz = (F["cube_z"] - F["cube_z_prev"]).astype(np.float32)[:, 0]        # (B,)
    #     # lift_term = self.w_lift * dcz


    #     # # Лифт как PBRS: r = w_lift * (γ z' − z)
    #     # gamma = float(getattr(self.pbrs, "gamma", 1.0))
    #     # z_prev = F["cube_z_prev"][:, 0]
    #     # z_next = F["cube_z"][:, 0]
    #     # lift_term = self.w_lift * (gamma * z_next - z_prev)

    #     grasp = F["grasp"][:, 0].astype(bool) & grasp_relabel_ok
    #     grasp_prev = (F["grasp_prev"][:, 0] > 0.5)  & grasp_relabel_ok


    #     # Лифт как фазовый PBRS: r = w_lift * (γ Φ_z' − Φ_z),
    #     # где Φ_z — количество достигнутых «высотных ступеней» (0..4).
    #     gamma = float(getattr(self.pbrs, "gamma", 1.0))
    #     z_prev    = F["cube_z_prev"][:, 0]
    #     z_next    = F["cube_z"][:, 0]
    #     z_target  = F["z_target"][:, 0]
    #     phi_z_prev = grasp_prev.astype(np.float32)*self._z_phase_potential_vec(z_prev, z_target)     # (B,)
    #     phi_z_next = grasp.astype(np.float32)*self._z_phase_potential_vec(z_next, z_target)     # (B,)
    #     lift_term  = self.w_lift * (gamma * phi_z_next - phi_z_prev)   # (B,)

    #     # PBRS по усилию схвата
    #     grip_phi_prev = F["grip_phi_prev"][:, 0]
    #     grip_phi_next = F["grip_phi"][:, 0]
    #     grip_pbrs = self.w_grip_pbrs * (gamma * grip_phi_next - grip_phi_prev)

    #     other = F["other_penalty"][:, 0]

    #     other_phi = F["other_phi"][:, 0]
    #     other_phi_prev = F["other_phi_prev"][:, 0]
    #     other_pbrs = gamma*other_phi - other_phi_prev  

    #     # === PHASE-FREE REWARD (без target_phase) ===

    #     # Близость для «пора сжимать»
    #     d_abs = np.linalg.norm(F["eef"] - F.get("cube_pos", np.zeros_like(F["eef"])), axis=1)
    #     reach_close = (d_abs < self.d_close)

    #     # Валидный лифт: только если есть хват и мир почти не держит
    #     z_ok  = (F["cube_z"][:, 0] >= F["z_target"][:, 0])
    #     ws      = F["world_support"][:, 0]
    #     ws_prev = F["world_support_prev"][:, 0]

    #     support_free = np.clip(1.0 - ws, 0.0, 1.0)
    #     support_gain = np.clip(ws_prev - ws, 0.0, 1.0)

    #     lift_valid  = z_ok & (grasp | (not self.pinch_required)) \
    #                   & ((ws <= self.ws_lift_thresh) | (support_gain >= self.ws_drop_eps))

    #     # --- События «включился хват» и «включился валидный лифт» ---
    #     grasp_on = (F["grasp"][:, 0] > 0.5) & (F["grasp_prev"][:, 0] < 0.5)

    #     z_prev = F["cube_z_prev"][:, 0]
    #     z_next = F["cube_z"][:, 0]
    #     lift_prev = (
    #         (z_prev >= F["z_target"][:, 0]) &
    #         (F["world_support_prev"][:, 0] <= self.ws_lift_thresh) &
    #         (F["grasp_prev"][:, 0] > 0.5)
    #     )
    #     lift_on = lift_valid & (~lift_prev)

    #     # Одноразовые «искры» прогресса (без фазы)
    #     sparse = (
    #         1.5 * grasp_on.astype(np.float32) +     # разовый щелчок за появление схвата
    #         self.b_lift_step * lift_on.astype(np.float32)  # разовый щелчок за появление валидного лифта
    #     )

    #     # --- Плотный стимул «пробуй зажимать» ---
    #     grasp_score = F["grasp_score"][:, 0].astype(np.float32)
    #     grip_dense = self.w_grasp_dense * reach_close.astype(np.float32) * \
    #                  np.clip(grasp_score, 0.0, 1.0) * support_free

    #     # --- Анти-чит: опора на мир и «одним пальцем» ---
    #     # bilat ∈ [0..1], где 1 — симметричный контакт двумя пальцами
    #     bilat = np.clip(F["bilateral"][:, 0].astype(np.float32), 0.0, 1.0)

    #     press_world = - self.w_press * ws.astype(np.float32)
    #     onefinger   = - self.onefinger_pen * (1.0 - bilat)

    #     # Анти-прижим вниз «плечом» (не когда уже схватили)
    #     z_drop = np.clip(z_prev - z_next, 0.0, 0.05)
    #     downpush = - self.pushdown_pen * z_drop * (1.0 - (F["grasp"][:, 0] > 0.5).astype(np.float32))

    #     # Фазовые PBRS и прежние «якоря» больше не используем

    #     # Итоговая награда: базовый PBRS (shaped) + лифт-PBRS + PBRS по усилию + плотные/событийные термы
    #     total = shaped + lift_term + grip_pbrs + other_pbrs + other + sparse + grip_dense + press_world + onefinger + downpush



    #     min_reward = total.min()
    #     if min_reward < -1000:
    #         print(f"min reward: {min_reward}")
    #     return total.astype(np.float32)





    # ---------- reward (батчевый для HER) ----------
    def compute_reward(self, achieved, desired, info_list):
        """
        PBRS + дельта-рост куба + other_penalty + sparse(по target_phase).
        Для батча используем target_phase из info['target_phase'] (если нет — берём self.stage).
        """
        F = make_dict_of_arrays(
            info_list,
            ["eef_prev", "elbow_z_prev", "eef", "elbow_z",
             "other_penalty", "other_phi", "other_phi_prev", 
             "grip_phi", "grip_phi_prev",
             "cube_z", "cube_z_prev", "z_target",
             "grasp", "grasp_prev", "grasp_score",
             "world_support", "world_support_prev",
             "wshare", "wshare_prev", 
             "t_since_reset",
             "grasp_ever",
             
             ],
             optional_keys={"bilateral": np.array([0], dtype=np.float32), "cube_pos": np.array([np.inf, np.inf, np.inf], dtype=np.float32)}
        )

        # PBRS (как в TouchCubeHER_Shaped)
        phi_prev = self.pbrs.phi(desired, F["eef_prev"], F["elbow_z_prev"])
        phi_next = self.pbrs.phi(desired, F["eef"],     F["elbow_z"])

        # оценим дистанцию из achieved/desired (абсолютные eef/cube как у родителя)
        d_abs = np.linalg.norm(achieved - desired, axis=-1)

        shaped   = self.pbrs.calc(phi_prev=phi_prev, phi_next=phi_next)[:, 0]  # (B,)
        near_mask = (d_abs < self.d_close).astype(np.float32)
        shaped = shaped * (1.0 - 0.80 * near_mask)  # ~80% глушим, чтобы не тянуло «в лоб»  

        grasp_relabel_ok = (np.linalg.norm(desired - F["cube_pos"], axis=1) < 0.03)

        # # лифтовый терм
        # dcz = (F["cube_z"] - F["cube_z_prev"]).astype(np.float32)[:, 0]        # (B,)
        # lift_term = self.w_lift * dcz


        # # Лифт как PBRS: r = w_lift * (γ z' − z)
        # gamma = float(getattr(self.pbrs, "gamma", 1.0))
        # z_prev = F["cube_z_prev"][:, 0]
        # z_next = F["cube_z"][:, 0]
        # lift_term = self.w_lift * (gamma * z_next - z_prev)

        grasp = F["grasp"][:, 0].astype(bool) & grasp_relabel_ok
        grasp_prev = (F["grasp_prev"][:, 0] > 0.5)  & grasp_relabel_ok


        # Лифт как фазовый PBRS: r = w_lift * (γ Φ_z' − Φ_z),
        # где Φ_z — количество достигнутых «высотных ступеней» (0..4).
        gamma = float(getattr(self.pbrs, "gamma", 1.0))
        z_prev    = F["cube_z_prev"][:, 0]
        z_next    = F["cube_z"][:, 0]
        z_target  = F["z_target"][:, 0]
        phi_z_prev = grasp_prev.astype(np.float32)*self._z_phase_potential_vec(z_prev, z_target)     # (B,)
        phi_z_next = grasp.astype(np.float32)*self._z_phase_potential_vec(z_next, z_target)     # (B,)
        lift_term  = self.w_lift * (gamma * phi_z_next - phi_z_prev)   # (B,)

        # PBRS по усилию схвата
        grip_phi_prev = F["grip_phi_prev"][:, 0]
        grip_phi_next = F["grip_phi"][:, 0]
        grip_pbrs = self.w_grip_pbrs * (gamma * grip_phi_next - grip_phi_prev)

        other = F["other_penalty"][:, 0]


        # sparse по целевой фазе

        z_ok  = (F["cube_z"][:, 0] >= F["z_target"][:, 0])


        # определим флаги фаз по текущим батчьным значениям (используем «средний» порог — d_close)
        # Но нам нужна именно sparse для target_phase -> вычислим поэлементно:
        #print("Ошибка target_phase_vec + Где награда за каждую стадию?")
        # векторные условия
        reach_far   = (d_abs < self.d_far)
        reach_close = (d_abs < self.d_close)
        lift_ok     = z_ok & (grasp | (not self.pinch_required))
        #print("Ошибка. lift_ok не нужен. lift_term нужно умножить на pinch. Как проконтролировать усилие pinch?")


        ws      = F["world_support"][:, 0]
        ws_prev = F["world_support_prev"][:, 0]

        support_free = np.clip(1.0 - ws, 0.0, 1.0)                # 0: держит мир, 1: держит хват
        support_gain = np.clip(ws_prev - ws, 0.0, 1.0)            # разгрузка от мира за шаг

        # валидные события стадии с учётом опоры о мир:
        lift_valid  = lift_ok & ((ws <= self.ws_lift_thresh) | (support_gain >= self.ws_drop_eps))

        target_phase_vec = np.zeros_like(d_abs, dtype=np.uint32)
        target_phase_vec[reach_far] = 1
        target_phase_vec[reach_close] = 3
        target_phase_vec[grasp] = 4



        sparse_vec = np.zeros_like(d_abs, dtype=np.float32)
        sparse_vec += np.where(target_phase_vec <= 0, np.where(reach_far,   1.0, 0.0), 0.0)
        sparse_vec += np.where(target_phase_vec == 1, np.where(reach_close, 1.0, 0.0), 0.0)
        sparse_vec += np.where(target_phase_vec == 2, np.where(reach_close, 1.0, 0.0), 0.0)
        sparse_vec += np.where(target_phase_vec >= 3, np.where(grasp,      10.0, 0.0), 0.0)
        sparse_vec += np.where(target_phase_vec >= 4, np.where(lift_valid, 20.0, 0.0), 0.0)

        



        # Плотный бонус за "надёжный захват" с учётом двустороннего контакта (0.2..1.0 множитель)
        grasp_score = F["grasp_score"][:, 0].astype(np.float32)*grasp_relabel_ok.astype(np.float32)
        bilat = np.clip(F["bilateral"][:, 0].astype(np.float32), 0.0, 1.0)
        bilat_gate = 0.2 + 0.8 * bilat
        grasp_step  = self.w_grasp_dense * ((target_phase_vec >= 3).astype(np.float32)) \
                      * grasp_score * bilat_gate



        if self.use_sparse_step_bonuses:
            sfree = (support_free ** self.ws_alpha).astype(np.float32)
            sfree_eff = np.where(target_phase_vec == 3, 0.40 + 0.60 * sfree, sfree)

            # лифтовый шаг (как был), выгрузка, и наш grasp_step
            lift_step  = self.b_lift_step * ((target_phase_vec >= 4) & lift_valid).astype(np.float32) * sfree_eff
            unload_step = 0.08 * (target_phase_vec >= 3).astype(np.float32) * support_gain

            sparse_vec = sparse_vec + lift_step + unload_step + grasp_step
        else:
            sparse_vec = sparse_vec + grasp_step




        if self.keep_reach_until_pinch:
            d_abs_prev = np.linalg.norm(F["eef_prev"] - desired, axis=-1)
            sigma = max(self.s3_reach_sigma, 1e-6)
            phi_r_prev = np.exp(-d_abs_prev / sigma)
            phi_r_next = np.exp(-d_abs      / sigma)
            pbrs_reach = (phi_r_next - phi_r_prev)

            mask_latched = ((target_phase_vec == 3)
                            & (F["grasp_ever"][:, 0] < 0.5)
                            & (F["t_since_reset"][:, 0] < self.s3_reach_window))
            shaped = shaped + self.s3_reach_weight * pbrs_reach * mask_latched.astype(np.float32)




        # --- Анти-«прижим вниз без pinch» (только для s>=3) ---
        late_mask_num = (target_phase_vec >= 3).astype(np.float32)

        # Сколько «просела» высота за шаг (только вниз)
        z_drop = np.clip(z_prev - z_next, 0.0, 0.05)

        # Штраф: чем сильнее просадка и чем дальше от захвата, тем больше минус
        downpush_pen = - self.pushdown_pen * z_drop * (1.0 - grasp.astype(np.float32)) * late_mask_num

        # Мягкий анти-«опора мира при открытой клешне»: бьём только когда явно опираемся (ws высок)
        press_world_pen = - self.press_open_pen * np.clip(ws - 0.75, 0.0, 1.0) \
                        * (1.0 - grasp.astype(np.float32)) * late_mask_num
        
        # Мягкий анти-«один палец по столу»: если опора мира высокая и двусторонность низкая — штраф
        onefinger_pen = - self.onefinger_pen * (1.0 - bilat) * ws * (1.0 - grasp.astype(np.float32)) * late_mask_num

        last_phases_penalties = (downpush_pen + press_world_pen + onefinger_pen).clip(-10, 10)
        last_phases_penalties = last_phases_penalties + (1 - late_mask_num)*np.full_like(last_phases_penalties, -10)



        # >>> ФАЗОВЫЙ PBRS (добавка): поэтапное поощрение
        if self.use_phase_pbrs:
            d_abs_prev = np.linalg.norm(F["eef_prev"] - desired, axis=-1)
            
            z_ok_prev  = (F["cube_z_prev"][:, 0] >= F["z_target"][:, 0])

            phi_phase_prev = self._phase_potential_vec(d_abs_prev, grasp_prev, z_ok_prev)
            phi_phase_next = self._phase_potential_vec(d_abs,  grasp, z_ok)
            phase_pbrs = self.w_phase * (gamma * phi_phase_next - phi_phase_prev)
        else:
            phase_pbrs = 0.0    

        other_phi = F["other_phi"][:, 0]
        other_phi_prev = F["other_phi_prev"][:, 0]
        other_pbrs = gamma*other_phi - other_phi_prev   

        early_world_pen = -0.25 * np.clip(ws - 0.45, 0.0, 1.0) * (1.0 - grasp.astype(np.float32))
        onefinger_early = -0.20 * (1.0 - bilat) * (d_abs < self.d_close).astype(np.float32)
     

        total = sparse_vec + shaped + lift_term + phase_pbrs + other + other_pbrs + last_phases_penalties + grip_pbrs + early_world_pen + onefinger_early

        min_reward = total.min()
        if min_reward < -1000:
            print(f"min reward: {min_reward}")
        return total.astype(np.float32)







    # ---------- step ----------
    def step(self, action):
        a = np.asarray(action, dtype=np.float64) * self.action_scale_mul
        if self.action_smooth < 1.0:
            beta = float(self.action_smooth)
            a = (1.0 - beta) * self._a_prev + beta * a

        # снимки до шага (для PBRS/Δ)
        eef_prev, elbow_z_prev = self._eef(), self._elbow_z()
        cube_z_prev = float(self.base._cube_pos()[2])
        phi_other_prev = self._other_phi()

        # шаг физики базовой среды
        obs_vec, _r_base, term_base, trunc, info_base = self.base.step(a)

        eef, elbow_z = self._eef(), self._elbow_z()
        cube_z = float(self.base._cube_pos()[2])
        dist = float(np.linalg.norm(self._cube() - self._eef()))
        phi_other = self._other_phi()

        ws = float(self.world_support())                 # 0..1
        wshare = float(self.world_support(w_force_abs=0.0, w_force_comp=1.0, w_count=0.0))
        if self._ws_prev is None:
            ws_prev = ws
            wshare_prev = wshare
        else:
            ws_prev = self._ws_prev
            wshare_prev = self._wshare_prev
        self._ws_prev = ws
        self._wshare_prev = wshare

        # обновим историю для follow
        self._update_kin_hist()

        self._record_step_state()

        # надёжный захват
        grasp_ok, grasp_score, grasp_det = self._reliable_grasp(ws_now=ws)

        # двусторонний контакт (для плотной награды и анти-«один палец»)
        bilat, fL, fR = self._bilateral_contact_balance()


        # метрика эффективного захвата и её потенциальная функция для PBRS
        # высоты для анти-пуш гейта (как в _reliable_grasp)
        if len(self._kin_hist) < 2:
            z0 = z1 = cube_z
        else:
            z0 = float(self._kin_hist[-2][2][2])
            z1 = float(self._kin_hist[-1][2][2])

        g_eff, grip_phi, grip_det = self._effective_grip_strength(
            ws_now=ws, z_prev=z0, z_next=z1, fL=fL, fR=fR, bilat=bilat
        )        

        # удержание надёжного захвата
        self._grasp_hold_streak = self._grasp_hold_streak + 1 if grasp_ok else max(0, self._grasp_hold_streak - 1)
        grasp_state = (self._grasp_hold_streak >= self.grasp_hold_steps)
        # latched-флаг для shaping
        self._grasp_ever = self._grasp_ever or bool(grasp_state)





        # update episode-wise latches / timers
        self._t_since_reset += 1        

        # фазы сейчас
        flags = self._phase_flags(dist=dist, grasp=grasp_state, cube_z=cube_z)

        # разовые бонусы при первом достижении подцели
        bonus = 0.0


        ts = self._train_stage        

        # prepare info for batched compute_reward
        other_penalty = self._compose_other_penalty(a, info_base)
        
        info_reward = {
            "eef_prev": eef_prev.copy(),
            "elbow_z_prev": np.array([elbow_z_prev], dtype=np.float32),
            "eef": eef.copy(),
            "elbow_z": np.array([elbow_z], dtype=np.float32),
            "other_penalty": np.array([other_penalty], dtype=np.float32),
            "cube_z": np.array([cube_z], dtype=np.float32),
            "cube_z_prev": np.array([cube_z_prev], dtype=np.float32),
            "z_target": np.array([float(self._z_target)], dtype=np.float32),
            "grasp": np.array([1.0 if grasp_state else 0.0], dtype=np.float32),
            "grasp_prev": np.array([1.0 if (self._grasp_hold_streak > 0) else 0.0], dtype=np.float32),
            "grasp_score": np.array([float(grasp_score)], dtype=np.float32),
            "target_phase": np.array([int(ts)], dtype=np.int32),
            "world_support": np.array([ws], dtype=np.float32),        # (1,)
            "world_support_prev": np.array([ws_prev], dtype=np.float32),
            "wshare": np.array([wshare], dtype=np.float32),
            "wshare_prev": np.array([wshare_prev], dtype=np.float32),
            "grasp_ever": np.array([1.0 if self._grasp_ever else 0.0], dtype=np.float32),
            "t_since_reset": np.array([int(self._t_since_reset)], dtype=np.int32),        
            "bilateral": np.array([bilat], dtype=np.float32),
            "cube_pos": self.base._cube_pos().copy(),
            "other_phi": np.array([phi_other], dtype=np.float32),            
            "other_phi_prev": np.array([phi_other_prev], dtype=np.float32),
            "grip_phi": np.array([float(grip_phi)], dtype=np.float32),
            "grip_phi_prev": np.array([float(self._grip_phi_last)], dtype=np.float32),
        }



        reward_core = self.compute_reward(self._eef()[None, ...], self._cube()[None, ...], [info_reward]).item()

        self._grip_phi_last = float(grip_phi)

        # goal-независимые штрафы (как у родителя)
        push_pen = (self.w_push_contact * float(info_base.get("bad_touch", False))
                    + self.w_push_disp  * float(info_base.get("cube_disp", 0.0))
                    + self.w_push_vel   * float(info_base.get("cube_speed", 0.0)))
        floor_pen = self.lambda_floor * (self.base.floor_penalty if info_base.get("touch_floor", False) else 0.0)
        time_pen  = self.time_penalty_scale * float(self.base.time_penalty)

        r = reward_core + bonus - (push_pen + floor_pen + time_pen)
        
        

        # успех по текущей целевой фазе (куррикулам)
        if ts == 3:
            
            term_success = grasp_state
        elif ts == 4:
            lift_ok = flags[4]
            self._lift_hold_streak = self._lift_hold_streak + 1 if lift_ok else 0
            term_success = (self._lift_hold_streak >= self.hold_steps)
        else:
            term_success = flags[ts]

        if term_success:
            self._ever_success = True

        # завершение
        self._a_prev = a
        term = bool(term_success or (term_base and not self.ignore_base_termination))

        # info для логов/HER
        info = dict(info_base)
        info.update(info_reward)
        info["lift/hold_streak"] = int(self._lift_hold_streak)
        info["lift/flags"] = {
            "reach_far":   bool(flags[0]),
            "reach_close": bool(flags[1]),
            "reach_close_full": bool(flags[2]),
            "grasp":       bool(flags[3]),
            "lift":        bool(flags[4]),
        }
        info["lift/target_phase"] = int(ts)
        info["rew_parts"] = {
            "total": float(r),
            "core(PBRS+lift+other+sparse)": float(reward_core),
            "bonus_phase": float(bonus),
            "push": -float(push_pen),
            "floor": -float(floor_pen),
            "time": -float(time_pen),
        }
        info["term_success"] = bool(term_success)
        info["term_base"] = bool(term_base)
        info["truncated"] = bool(trunc)
        info["stage"] = self.stage

        done_now = bool(term or trunc)
        if done_now:
            if ts == self.stage:
                info["is_success"] = 1.0 if (self._ever_success) else 0.0
            else:
                info.pop("is_success", None)  # rehearsal-эпизод: исключаем из метрики
            info["is_success_stage"] = 1.0 if (self._ever_success and ts == self.stage) else 0.0
        else:
            info.pop("is_success", None)
            info.pop("is_success_stage", None)

        if term_success and (self.stage >= 3):
            self._push_success_suffixes()    

        return self._pack(obs_vec), float(r), term, trunc, info

    def _other_phi(self) -> float:
        # Потенциал: чем «удобнее» поза и дальше от лимитов — тем выше Φ (меньше штраф)
        # ВАЖНО: знак «минус» — как у ваших Φ в PBRS.
        q = self.base.data.qpos[:3].copy()
        posture = self.base._posture_penalty(q)
        limit_sum = float(np.sum(self.base._hinge_penalty(
            q, self.base.jnt_ranges, width=self.limit_width)))        
        return - (self.lambda_posture * float(posture) + self.lambda_limit * float(limit_sum))



    def _compose_other_penalty(self, a: np.ndarray, info_base: dict) -> float:
        arm, g = a[:3], float(a[3])
        # если близко к кубу — ещё сильнее удешевляем схват
        try:
            d_abs = float(np.linalg.norm(self._eef() - self.base._cube_pos()))
        except Exception:
            d_abs = 1e9
        g_w = 0.2 if d_abs < self.d_close * 1.4 else 0.5  # было 1.0

        act_pen  = self.act_l2      * (float(np.square(arm).sum()) + g_w * g*g)
        rate_pen = self.act_rate_l2 * (float(np.square(arm - self._a_prev[:3]).sum())
                                    + g_w * float((g - self._a_prev[3])**2))
        energy_pen  = self.lambda_energy  * float(info_base.get("energy", 0.0))
        return - act_pen - rate_pen - energy_pen


# --- билдер для pick&hold ---
def build_pick_and_hold(args, train_mode: bool) -> gym.Env:
    base_env = build_base(args)
    env = PickAndHoldHER_Shaped(
        base_env=base_env,
        # наследуем все параметры от touch (ваши args):
        her_success_thresh=args.thresh,     # не критично для lift (успех считаем по высоте)
        success_exit=args.success_exit,     # гистерезис можно оставить
        success_hold=args.success_hold,     # в lift используется hold_steps, но пусть останется синхронизированным
        gamma=args.gamma,
        w_dist=args.w_dist,
        w_top=max(args.w_top, 1.6),
        top_margin=max(args.top_margin, 0.04),
        w_elbow=args.w_elbow,
        elbow_margin=max(args.elbow_margin, 0.06),
        dist_cap=args.dist_cap,
        act_l2=args.act_l2,
        act_rate_l2=args.act_rate_l2,
        action_smooth=args.action_smooth,
        action_scale_mul=args.action_scale_mul,
        ignore_base_termination=args.ignore_base_termination if train_mode else False,
        lambda_posture=args.lambda_posture,
        lambda_energy=args.lambda_energy,
        lambda_floor=args.lambda_floor,
        w_push_contact=args.w_push_contact,
        w_push_disp=args.w_push_disp,
        w_push_vel=args.w_push_vel,
        lambda_limit=args.lambda_limit,
        limit_width=args.limit_width,
        time_penalty_scale=args.time_penalty_scale,
        # lift-специфика:
        lift_h=0.1 + 0.05,
        hold_steps=max(5, args.success_hold),
        pinch_required=True,
        w_lift=1.0,
    )
    env._train_mode = bool(train_mode)
    setattr(env, "task_name", "lift")
    return env

# где у вас регистрируются задачи:
register_task("lift", build_pick_and_hold, [0, 1])  # если touch = [1,0], то lift = [0,1]






import os
import touch_the_cube_dense_v2_vectorized as base  # модуль, где лежит train_sac_her

# подменяем фабрики окружений базового раннера
# base._make_single_env   = _make_single_env
# base.make_vec_env_train = make_vec_env_train
# base.make_env_demo      = make_env_demo

# =========================
# CLI: расширяем базовый парсер
# =========================
def build_argparser_multitask():
    p = base.build_argparser()  # из базового файла
    p.add_argument("--tasks", type=str, default="",
                   help="Список задач через запятую, напр.: 'touch,lift'. Пусто = одна touch.")
    p.add_argument("--task-probs", type=str, default="",
                   help="Вероятности выбора задач через запятую (сумма=1), напр.: '0.7,0.3'. Пусто = равномерно.")
    p.add_argument("--pv-task", type=str, default="",
               help="Имя задачи для визуализации (touch/lift/...). Пусто — без фиксации.")

    return p





# =========================
# main
# =========================
def main():

    import shlex
    #cmd_string = """ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 1 --tasks touch,lift --task-probs 0.6,0.4"""

    # cmd_string = """ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 3 --tasks lift  --save-every 30000 --eval-freq 1000"""

    #cmd_string = """ --ckpt-dir ./checkpoints/experiment_5/ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 3 --tasks lift  --save-every 5000 --eval-freq 1000"""

    #cmd_string = """  --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 3 --tasks lift  --save-every 500 --eval-freq 1000 --ckpt-path checkpoints/experiment_1/0150000 --resume --train-steps 0 --demo-episodes 100 """

    # cmd_string = """ --ckpt-dir ./checkpoints/experiment_9/ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 3 --tasks lift  --save-every 30000 --eval-freq 1000 --ckpt-path ./checkpoints/experiment_8_cont/0090000 --resume --curriculum-start 2 --learning-starts 5000"""

    #cmd_string = """ --ckpt-dir ./checkpoints/experiment_20/ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 3 --tasks lift  --save-every 30000 --eval-freq 1000 --learning-starts 5000"""
    #cmd_string = """ --ckpt-dir ./checkpoints/experiment_20_cont/ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 4 --tasks lift  --save-every 30000 --eval-freq 1000 --learning-starts 5000 --resume --ckpt-path   ./checkpoints/experiment_20/0090000/"""

    #cmd_string = """ --ckpt-dir ./checkpoints/experiment_15/ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 3 --tasks lift  --save-every 30000 --eval-freq 1000 --learning-starts 5000"""


    #cmd_string = """ --ckpt-dir ./checkpoints/experiment_6/ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 3 --tasks lift  --save-every 30000 --eval-freq 1000"""


    cmd_string = """ --ckpt-dir ./checkpoints/experiment_30/ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 3 --tasks lift  --save-every 30000 --eval-freq 1000"""
    #cmd_string = """ --ckpt-dir ./checkpoints/experiment_29_cont2/ --n-envs 8 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 4 --tasks lift  --save-every 30000 --eval-freq 1000 --learning-starts 5000 --resume --ckpt-path   ./checkpoints/experiment_29/0270000"""

    args = build_argparser_multitask().parse_args(shlex.split(cmd_string))

    
    env_builder = make_multitask_dispatch_env_builder(build_base)

    # args = build_argparser_multitask().parse_args()
    curriculum_stage = {"touch": 0, "lift": 0}
    if args.resume:
        curriculum_stage = curriculum_stage | load_curriculum_stage(args.ckpt_path)
    if args.curriculum_start >= 0:
        for k in curriculum_stage:
            curriculum_stage[k] = args.curriculum_start

    if args.train_steps > 0:
        curriculum = TaskRoutedCallback({
            "touch": AdaptiveCurriculumCallback(starting_stage=curriculum_stage["touch"], window=30, threshold=0.75, cooldown_episodes=30, max_stage=2),
            "lift": AdaptiveCurriculumCallback(starting_stage=curriculum_stage["lift"], window=120, threshold=0.65, lower_threshold=0.5, cooldown_episodes=120, max_stage=4, verbose=1)
        }, only_dones=True)        

        train_sac_her(args, env_builder, curriculum_callback=curriculum, vec_monitor_keywords=("is_success_stage", "distance", "task"))   # используем реализацию из базового файла
    if args.demo_episodes > 0:
        demo_sac_her(args, env_builder, vec_monitor_keywords=("is_success_stage", "distance", "task"))

if __name__ == "__main__":
    main()
