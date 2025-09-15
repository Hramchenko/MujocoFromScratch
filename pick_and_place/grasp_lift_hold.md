Класс! Тогда дальше делаем «Grasp–Lift–Hold»: уверенно зажать кубик, приподнять его над столом на пару сантиметров и удержать N шагов. Ниже — минимальные правки прямо в твоём текущем `sac_her_runner_full_advanced_wgripper.py` + несколько физ.настроек MuJoCo, чтобы захват реально держал.

---

# 1) Формулируем цель и «истину» успеха

Идея: успех = **две створки касаются куба (pinch)** ∧ **куб выше стола на Δz** ∧ **это держится ≥ N шагов**. Для HER используем простую, бинарную `compute_reward`: 0, когда **куб находится над точкой спавна на высоте ≥ (z\_spawn+Δz)** (XY — внутри радиуса r\_xy). Требование «pinch» и «удержание» учитываем в `is_success`/терминации — этого достаточно, а для HER остаётся чистая геометрия цели, как в классике Gym Fetch\*. ([robotics.farama.org][1])

### Рекомендуемые пороги

* `lift_delta` (на сколько поднять): **0.05–0.08 м** (начать с 0.05).
* `hold_steps`: **12–20** (начни с 15).
* `xy_tol` (не уползать вбок): **0.06–0.08 м**.
* «pinch» = обе створки одновременно в контакте с кубом (у тебя уже есть `_pinch_both_fingers_on_cube()`).

---

# 2) Патчи к твоему файлу (минимально инвазивно)

### 2.1. База: сохраняем точку спавна куба

В `TouchCube3DOF.reset()` после установки позы куба добавь:

```python
self._spawn_cube_pos = np.array([x, y, z], dtype=np.float64)
```

### 2.2. HER-обёртка: новые аргументы и логика успеха

В `TouchCubeHER_Shaped.__init__(...)` добавь параметры (и сохрани их в `self`):

```python
def __init__(..., lift_delta: float = 0.06, hold_steps: int = 15, xy_tol: float = 0.07, require_pinch: bool = True, ...):
    ...
    self.lift_delta = float(lift_delta)
    self.hold_steps = int(hold_steps)
    self.xy_tol = float(xy_tol)
    self.require_pinch = bool(require_pinch)
    # счетчик удержания
    self._hold_streak = 0
```

В `reset()` посчитай цель подъёма на эпизод:

```python
def reset(...):
    obs_vec, info = self.base.reset(seed=seed, options=options)
    self._a_prev.fill(0.0)
    self._succ_streak = 0
    self._ever_success = False
    self._hold_streak = 0
    # цель подъёма: над местом спавна
    sp = self.base._spawn_cube_pos
    self._lift_goal = np.array([sp[0], sp[1], sp[2] + self.lift_delta], dtype=np.float32)
    return self._pack(obs_vec), info
```

Сделай `achieved_goal = позиция куба`, `desired_goal = lift_goal`:

```python
def _pack(self, obs_vec):
    ag = self._cube().astype(np.float32)      # теперь "achieved" = куб
    dg = self._lift_goal.astype(np.float32)   # цель: x,y спавна; z приподнятая
    return {"observation": obs_vec, "achieved_goal": ag, "desired_goal": dg}
```

Определи «геометрический» успех для HER (без pinch/hold):

```python
def _geo_success(self, cube: np.ndarray, goal: np.ndarray) -> bool:
    xy_ok = np.linalg.norm(cube[:2] - goal[:2]) < self.xy_tol
    z_ok  = cube[2] >= goal[2]
    return bool(xy_ok and z_ok)
```

Перепиши `compute_reward` под это:

```python
def compute_reward(self, achieved, desired, info):
    # achieved, desired — (..., 3)
    d_xy = np.linalg.norm(achieved[..., :2] - desired[..., :2], axis=-1)
    z_ok = achieved[..., 2] >= desired[..., 2]
    ok   = (d_xy < self.xy_tol) & z_ok
    return np.where(ok, 0.0, -1.0).astype(np.float32)
```

Теперь в `step()` считаем **терминацию по удержанию** c «pinch»:

```python
def step(self, action):
    ...
    obs_vec, _r_base, term_base, trunc, info = self.base.step(a)
    cube = self._cube(); goal = self._lift_goal
    pinch = self.base._pinch_both_fingers_on_cube() if self.require_pinch else True
    geo_ok = self._geo_success(cube, goal)
    # держим, если одновременно поднят и зажат
    if geo_ok and pinch:
        self._hold_streak += 1
    else:
        self._hold_streak = 0
    term_success = (self._hold_streak >= self.hold_steps)

    # sparse для HER (по геометрии; pinch/hold в compute_reward не нужны)
    r_sparse = float(self.compute_reward(cube, goal, info))
    ...
    r = r_sparse + shaped - act_pen - rate_pen \
        - (posture_pen + energy_pen + floor_pen + push_pen + limit_pen + time_pen)

    self._a_prev = a
    term = bool(term_success or (term_base and not self.ignore_base_termination))

    info = dict(info)
    done_now = bool(term or trunc)
    if done_now:
        info["is_success"] = 1.0 if term_success else 0.0
    else:
        info.pop("is_success", None)
    return self._pack(obs_vec), float(r), term, trunc, info
```

> Почему так: HER по определению требует согласованной `compute_reward(achieved, desired)`, и лучше, когда она чисто «геометрическая» (без скрытых флагов), а сложные условия удержания публикуются через `is_success`/терминацию — этим SB3 и измеряет `success_rate`. ([stable-baselines3.readthedocs.io][2])

### 2.3. Куррикулум под «lift & hold»

Добавь в `set_curriculum_stage()`:

```python
def set_curriculum_stage(self, stage:int):
    ...
    if stage <= 0:
        self.lift_delta, self.hold_steps, self.xy_tol = 0.03, 8, 0.09
    elif stage == 1:
        self.lift_delta, self.hold_steps, self.xy_tol = 0.05, 12, 0.08
    else:
        self.lift_delta, self.hold_steps, self.xy_tol = 0.06, 15, 0.07
```

### 2.4. CLI-флаги

В аргпарсер добавь:

```python
p.add_argument("--lift-delta", type=float, default=0.06)
p.add_argument("--hold-steps", type=int, default=15)
p.add_argument("--xy-tol", type=float, default=0.07)
p.add_argument("--no-pinch", action="store_true")
```

и прокинь их в конструктор `TouchCubeHER_Shaped(..., lift_delta=args.lift_delta, hold_steps=args.hold_steps, xy_tol=args.xy_tol, require_pinch=not args.no_pinch, ...)`.

Запуск (пример):

```
python pick_and_place/sac_her_runner_full_advanced_wgripper.py \
  --n-envs 8 --env-type subproc --normalize \
  --train-steps 600000 --curr-boundaries 150000,350000 \
  --ignore-base-termination \
  --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 \
  --action-smooth 0.85 --action-scale-mul 0.95 \
  --ent-coef auto_0.05 --target-entropy -4.0 \
  --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 1 \
  --lift-delta 0.06 --hold-steps 15 --xy-tol 0.07
```

(Для 4-мерного действия лучше `target-entropy = -4` или `auto`, чтобы SAC сам попал в правильную энтропию для размерности A. ([stable-baselines3.readthedocs.io][2]))

---

# 3) Чуть подправим физику захвата (чтобы «держало»)

1. **Трение пальцы↔куб.** В MuJoCo у геомов ровно **3 коэффициента** `friction="slide torsion roll"`; увеличь сдвиговое и слегка крутильное/катящееся для пальцев и куба, например:

```xml
<geom name="cube_geom" friction="1.2 0.01 0.002" .../>
<geom name="fing_l_tip" friction="1.6 0.01 0.002" .../>
<geom name="fing_r_tip" friction="1.6 0.01 0.002" .../>
```

Это даст больше сопротивления скольжению и провороту блока в «щипке». ([mujoco.readthedocs.io][3])

2. **Контактная модель.** Для стабильности захвата полезно чуть «жёстче» контакты:

```xml
<geom name="fing_l_tip" solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2" .../>
<geom name="fing_r_tip" solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2" .../>
<geom name="cube_geom"  solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2" .../>
```

(Семейство `solref/solimp` контролирует жёсткость/демпф контактных ограничений; кто «старше» — тот задаёт параметры. ([mujoco.readthedocs.io][4]))

3. **condim**. Для пальцев/куба оставь `condim="3"` (две тангенциальные + нормальная) — это стандарт для «конуса трения». ([mujoco.readthedocs.io][5])

> Если после этого всё равно «проскакивает», можно временно поднять `impratio` (увеличивает «жёсткость» трения относительно нормальных сил). ([GitHub][6])

---

# 4) Шейпинг под новую цель (аккуратно)

Ты уже используешь потенциально-базир. шейпинг. Добавь к своей `φ(s)` компоненту за **pinch** и **высоту куба**, например:

```python
phi_lift = - self.w_lift * max(0.0, (self._lift_goal[2] - self._cube()[2]))
phi_pinch = + self.w_pinch if pinch else 0.0   # небольшой бонус при захвате
phi_next = phi_base + phi_lift + phi_pinch
```

Потенциально-базовый шейпинг (разность φ) не портит оптимум политики, так что можем смело усиливать «подъём». ([people.eecs.berkeley.edu][7])

---

# 5) Мелкие практичные советы

* **Анти-push:** оставь твои штрафы за «плохие контакты» локтями/предплечьем и за смещение куба по столу — это предотвращает «подпихивание снизу», вместо захвата. Такая «санкция» хорошо сочетается с lift-reward. (В Fetch-семействе тоже поощряется движение к цели в воздухе. ([robotics.farama.org][1]))
* **Энтропия SAC:** для 4D действия поставь `--target-entropy auto` (или −4) — устойчивее исследование. ([stable-baselines3.readthedocs.io][2])
* **Гейтинг схвата:** как и раньше — постепенно «включай» четвёртую компоненту: сжимать только когда `||cube-eef|| < 0.09`, чтобы не дрожать «вхолостую».

---

Хочешь — кину готовый diff под твой файл, но описанных вставок достаточно, чтобы уже сегодня получить «схватил—поднял—подержал» и растущий `success_rate` на новой метрике удержания. Если где-то залипнет (обычно из-за трения), начинай с меньшего `lift_delta=0.03` и большего `xy_tol=0.09`, а затем ужесточай.

[1]: https://robotics.farama.org/envs/fetch/pick_and_place/?utm_source=chatgpt.com "Pick And Place - Gymnasium-Robotics Documentation"
[2]: https://stable-baselines3.readthedocs.io/en/master/modules/her.html?utm_source=chatgpt.com "HER — Stable Baselines3 2.7.0a1 documentation"
[3]: https://mujoco.readthedocs.io/en/latest/modeling.html?utm_source=chatgpt.com "Modeling - MuJoCo Documentation"
[4]: https://mujoco.readthedocs.io/en/stable/modeling.html?utm_source=chatgpt.com "Modeling - MuJoCo Documentation"
[5]: https://mujoco.readthedocs.io/en/stable/computation/index.html?utm_source=chatgpt.com "Computation - MuJoCo Documentation"
[6]: https://github.com/google-deepmind/mujoco/discussions/656?utm_source=chatgpt.com "Mujoco impratio #656"
[7]: https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf?utm_source=chatgpt.com "Policy invariance under reward transformations"
