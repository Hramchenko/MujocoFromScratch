Коротко: да, смысл есть — но лучше давать «поэтапную» награду как **potential-based shaping (PBRS)**, а не разовые бонусы. Так вы:

* не меняете оптимальную политику (инвариантность PBRS),
* убираете мотивацию «фармить» одноразовые бонусы,
* получаете стабильный сигнал на каждом шаге и по всем подцелям.

Ниже — минимальные правки под ваш код.

---

# Что поменять

### 1) Сделать фазовую награду тоже PBRS

Идея: заводим «фазовый потенциал» как целое число от 0 до 4 (сколько подцелей уже выполнено на этом шаге), и добавляем к общей награде разницу потенциалов с дисконтом.

```python
# в __init__:
self.w_phase = float(0.25)      # вес фазового shaping-а (подберите 0.15–0.35)
self.use_phase_pbrs = True      # включатель фазового PBRS
self.use_oneoff_bonuses = False # отключаем разовые бонусы для инвариантности
```

```python
# helpers внутрь класса
def _phase_potential_vec(self, d_abs, pinch, z_ok):
    # бинарные фазовые индикаторы (каждый добавляет +1 к потенциалу)
    s0 = (d_abs < self.d_far)
    s1 = (d_abs < self.d_close)
    s2 = pinch
    s3 = z_ok & (pinch | (not self.pinch_required))
    # суммируем: 0..4 (каждый следующий этап даёт ещё +1)
    return (s0.astype(np.float32) +
            s1.astype(np.float32) +
            s2.astype(np.float32) +
            s3.astype(np.float32))
```

### 2) В `compute_reward(...)` добавить фазовый PBRS и починить «лифтовый терм» под PBRS

Сейчас у вас `lift_term = w_lift * (z' - z)`, это PBRS-корректно только при γ=1. Лучше сделать как γ·ϕ(s') − ϕ(s), где ϕ(s)=w_lift·z(s).

```python
def compute_reward(self, achieved, desired, info_list):
    F = make_dict_of_arrays(
        info_list,
        ["eef_prev", "elbow_z_prev", "eef", "elbow_z",
         "other_penalty", "cube_z", "cube_z_prev", "z_target",
         "pinch", "target_phase"]
    )

    # Базовый ваш PBRS
    phi_prev = self.pbrs.phi(desired, F["eef_prev"], F["elbow_z_prev"])
    phi_next = self.pbrs.phi(desired, F["eef"],     F["elbow_z"])
    shaped   = self.pbrs.calc(phi_prev=phi_prev, phi_next=phi_next)[:, 0]  # (B,)

    # Лифт как PBRS: r = w_lift * (γ z' − z)
    gamma = float(getattr(self.pbrs, "gamma", 1.0))
    z_prev = F["cube_z_prev"][:, 0]
    z_next = F["cube_z"][:, 0]
    lift_term = self.w_lift * (gamma * z_next - z_prev)

    other = F["other_penalty"][:, 0]

    # Sparse по целевой фазе (как было)
    pinch_now = F["pinch"][:, 0].astype(bool)
    z_ok_now  = (F["cube_z"][:, 0] >= F["z_target"][:, 0])
    d_abs_now = np.linalg.norm(achieved - desired, axis=-1)

    target_phase_vec = F["target_phase"][:, 0] if "target_phase" in F else np.full_like(d_abs_now, self.target_phase)
    sparse_vec = np.full_like(d_abs_now, -1.0, dtype=np.float32)

    reach_far   = (d_abs_now < self.d_far)
    reach_close = (d_abs_now < self.d_close)
    lift_ok     = z_ok_now & (pinch_now | (not self.pinch_required))

    sparse_vec = np.where(target_phase_vec <= 0, np.where(reach_far,   0.0, -1.0), sparse_vec)
    sparse_vec = np.where(target_phase_vec == 1, np.where(reach_close, 0.0, -1.0), sparse_vec)
    sparse_vec = np.where(target_phase_vec == 2, np.where(pinch_now,   0.0, -1.0), sparse_vec)
    sparse_vec = np.where(target_phase_vec >= 3, np.where(lift_ok,     0.0, -1.0), sparse_vec)

    # >>> ФАЗОВЫЙ PBRS (добавка): поэтапное поощрение
    if self.use_phase_pbrs:
        d_abs_prev = np.linalg.norm(F["eef_prev"] - desired, axis=-1)
        pinch_prev = (F["pinch"][:, 0] > 0.5)  # у вас pinсh хранится как {0,1}
        z_ok_prev  = (F["cube_z_prev"][:, 0] >= F["z_target"][:, 0])

        phi_phase_prev = self._phase_potential_vec(d_abs_prev, pinch_prev, z_ok_prev)
        phi_phase_next = self._phase_potential_vec(d_abs_now,  pinch_now, z_ok_now)
        phase_pbrs = self.w_phase * (gamma * phi_phase_next - phi_phase_prev)
    else:
        phase_pbrs = 0.0

    total = sparse_vec + shaped + lift_term + phase_pbrs + other
    return total.astype(np.float32)
```

### 3) Бонусы «один раз за фазу» — по желанию, лучше отключить

Ваш блок с `self._phase_seen` можно оставить **под флагом** `self.use_oneoff_bonuses`. По умолчанию выключите — это единственная часть, которая точно ломает инвариантность.

```python
bonus = 0.0
if self.use_oneoff_bonuses:
    if (not self._phase_seen[0]) and flags[0]:
        self._phase_seen[0] = True; bonus += self.bonus_reach_far
    if (not self._phase_seen[1]) and flags[1]:
        self._phase_seen[1] = True; bonus += self.bonus_reach_close
    if (not self._phase_seen[2]) and flags[2]:
        self._phase_seen[2] = True; bonus += self.bonus_pinch
```

И в конце шага просто `r = reward_core + bonus - (push_pen + floor_pen + time_pen)` как у вас.

---

## Почему это лучше «разовых» бонусов

* **Нет фарма**: агент не может набивать очки на вход-выход в фазу — shaping идёт через разность потенциалов.
* **Совместимо с HER**: потенциал зависит только от (s,g) на текущем/предыдущем шагах; вы уже прокидываете `z_target` и используете абсолютные `achieved/desired`.
* **Согласовано с γ**: и лифт-терм, и фазовый терм теперь PBRS-корректные.

---

## Практические настройки

* Начните с `w_phase=0.25` и вашим `sparse=-1/0`. Если фазовый сигнал «забивает» спарс — снизьте до `0.15`.
* Когда переходите на stage ≥ 3, можно временно включать `use_oneoff_bonuses=True` с маленькими величинами (0.05…0.1) как «новизну» — и выключать, когда медиа́на return стабилизируется.
* Логи: разнесите части по info (у вас уже есть `rew_parts`). Добавьте туда `phase_PBRS` (можно вычислить вторично в `step` теми же формулами для текущего шага) — удобно смотреть баланс сигналов.

---

Если хотите, могу врезать эти правки в ваш полный класс и аккуратно проставить флаги по умолчанию (инвариантно, без одноразовых бонусов).
