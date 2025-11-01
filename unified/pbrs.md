Понял — речь про «затык» по **вертикали**: куб катится по столу, а рука тянет локоть/эффектор **вверх**, зависает почти вертикально и дрожит. Это не случайность: так «учит» твой PBRS.

## Почему так происходит (по твоему коду)

Коротко: твой PBRS даёт слишком выгодный градиент за «поднимись повыше», даже если по XY до кубика далеко.

1. **Термин `top` — односторонний и негейтированный по расстоянию в XY.**

```python
top = relu((cube.z + top_margin) - eef.z)
```

Он платит каждый шаг, пока EEF ниже плоскости над кубом. Самый дешёвый способ улучшить shaping — просто **поднять** руку. Как только EEF «перепрыгнул» плоскость, этот градиент обнуляется → получаем «плато» без стимула опускаться ближе к контакту.

2. **Дистанционный термин «dist» с маленьким капом (`dist_cap=0.10`) быстро насыщается.**
   Когда рука высоко и далеко, штраф за расстояние **уже упёрся в потолок** и почти не растёт, зато `top` продолжает давать прибыль за подъём → оптимально «задрать» руку как можно раньше.

3. **`elbow` тоже подталкивает вверх.**

```python
elbow = relu(elbow_margin - elbow_z)
```

Пока «локоть» низко — идёт штраф; поднять локоть (а значит и руку) — легко и выгодно.

4. **Дрожание = «щелчковая» граница + сглаживание действий.**
   `top` — это ReLU: чуть ниже плоскости — большой положительный shaping за прыжок вверх; чуть выше — ноль. В сочетании с `action_smooth≈0.85` получаешь **перерегулирование** вокруг порога → вертикальные колебания.

---

## Как это починить минимальными правками

Ниже — «вклейки» в твой `PBRS`, которые сохраняют твою идею, но убирают вертикальный перекос.

### PATCH 1 — сделай `top` «умным»: включай его только рядом по XY и штрафуй «слишком высоко»

**Файл:** где у тебя объявлен `PBRS` (тот, что ты прислал).
**Замени `__init__` и `phi` на варианты ниже (пара новых параметров с дефолтами).**

```python
class PBRS:
    def __init__(self,
        gamma: float = 0.98,
        w_dist: float = 4.0,
        w_top: float = 1.6,
        top_margin: float = 0.03,
        w_elbow: float = 1.0,
        elbow_margin: float = 0.06,
        dist_cap: float = 0.10,
        # --- новое: раздельный кап по XY и Z и «включатель» top по радиусу ---
        dist_cap_xy: float = 0.30,
        dist_cap_z: float  = 0.10,
        r_top_gate: float  = 0.20,   # топ-стимул активен, если по XY ближе ~20см
        over_margin: float = 0.04,   # на сколько можно быть выше плоскости без штрафа
        w_top_over: float  = 0.5,    # штраф за «слишком высоко»
        w_xy: float = None,          # если None, берём w_dist
        w_z:  float = None,          # если None, берём 0.75 * w_dist
    ):
        self.gamma = gamma
        self.dist_cap     = dist_cap
        self.dist_cap_xy  = dist_cap_xy
        self.dist_cap_z   = dist_cap_z
        self.elbow_margin = elbow_margin
        self.top_margin   = top_margin
        self.w_elbow = w_elbow
        self.w_top   = w_top
        self.w_top_over = w_top_over
        self.w_dist  = w_dist
        self.w_xy    = w_dist if w_xy is None else w_xy
        self.w_z     = (0.75 * w_dist) if w_z is None else w_z
        self.r_top_gate = r_top_gate
        self.over_margin = over_margin

    def phi(self, cube_pos, eef, elbow_z) -> float:
        """
        Φ(s): меньше штрафов -> выше Φ -> γΦ(s′)-Φ(s) > 0 даёт shaping
        """
        err = (cube_pos - eef).astype(np.float32)

        # --- раздельная дистанция по горизонтали и высоте ---
        d_xy = np.linalg.norm(err[:, :2], axis=1, keepdims=True)
        d_z  = np.abs(err[:, 2:3])
        dist_xy = np.minimum(d_xy, self.dist_cap_xy)
        dist_z  = np.minimum(d_z,  self.dist_cap_z)

        # --- top: работает вблизи по XY и ещё и штрафует «слишком высоко» ---
        plane = cube_pos[:, 2:3] + self.top_margin
        below = np.maximum(0.0, plane - eef[:, 2:3])                         # ниже плоскости → поднимись
        over  = np.maximum(0.0, eef[:, 2:3] - (plane + self.over_margin))    # слишком высоко → опустись
        gate  = np.exp(- (d_xy / max(1e-6, self.r_top_gate))**2)             # далеко по XY → сигнал затухает
        top   = gate * below + self.w_top_over * over

        # --- локоть: как было ---
        elbow = np.maximum(0.0, self.elbow_margin - elbow_z)

        result = - (self.w_xy * dist_xy + self.w_z * dist_z + self.w_top * top + self.w_elbow * elbow)
        return result

    def calc(self, phi_prev, phi_next):
        return self.gamma * phi_next - phi_prev
```

**Что меняется логически:**

* `top` больше **не тянет вверх издалека** (затухание `gate` по XY).
* Появился мягкий **штраф за “слишком высоко”** (`over_margin`, `w_top_over`), чтобы не висеть вертикально.
* Дистанция **не saturates** полностью по XY уже в 10 см — у неё свой кап (`0.30`), т.е. далеко стоять «дорого».

Если хочешь без новых параметров — просто умножь твой `top` на `gate` и добавь `over` со скромным коэффициентом. Это уже снимет «вертикальный» аттрактор.

---

### PATCH 2 — приглуши вертикальную дрожь (без лома физики)

В HER-обёртке у тебя уже есть `act_rate_l2`. Добавим **микроштраф за скорость EEF по оси Z**, чтобы не «клевал» плоскость.

**Файл:** `touch_the_cube_dense_v2_vectorized.py` (класс `TouchCubeHER_Shaped`), в `step()` там, где ты собираешь `other_penalty`:

```python
# было:
other_penalty = - act_pen - rate_pen - (posture_pen + energy_pen + limit_pen)

# добавь перед this assignment:
v_z = float(eef[2] - eef_prev[2])
v_z_pen = 0.01 * (v_z ** 2)

# и включи в other_penalty:
other_penalty = - act_pen - rate_pen - (posture_pen + energy_pen + limit_pen) - v_z_pen
```

Коэффициент маленький, он только гасит «дребезг» у порога top.

---

### PATCH 3 (опционально) — чуть усили твой постурный приор против «торчит вверх»

Если всё ещё любит «вставать свечкой», подними штраф за крайние **pitch** и слегка уменьшай допустимый максимум:

**Файл:** `touch_cube_3dof.py`, где `self.comfy`:

```python
self.comfy = {
    "j_pitch": {"min": np.deg2rad(-60),  "max": np.deg2rad(95),  "coef": 1.0},  # было 110°, 0.5
    "j_elbow": {"min": np.deg2rad(-150), "max": np.deg2rad(150), "coef": 0.2},
}
```

Это не «ломает» задачу, а просто делает вертикальный стоймяк дороже.

---

## Быстрые проверки после правок

Добавь в `info` (или лог) четыре вещи и глянь на распреды:

* `d_xy = ||cube[:2]-eef[:2]||`,
* `dz   = eef.z - (cube.z + top_margin)`,
* `top_gate = exp(- (d_xy / r_top_gate)^2)`,
* `face_cos`/`delta_yaw` (если ещё не добавлял) — пригодится горизонталью управлять.

Ожидаемый эффект:

* На старте рука **перестаёт задираться** до упора;
* Приближается по **горизонтали**, и только потом аккуратно доводит `dz` до небольшого положительного;
* Колебания по Z заметно уменьшаются.

Если хочешь — соберу тебе единый diff под твои файлы с этими точечными правками.
