Ок — “без жёстких стадий” обычно делают как **soft-gating**: ты считаешь несколько подзадач (reach / grasp / lift / move / place / release), но **не переключаешься дискретно**, а плавно меняешь вклад каждой поднаграды через веса (w_i \in [0,1]), зависящие от текущего состояния.

Идея: **более поздние термы включаются только когда ранние почти выполнены**, но плавно (через сигмоиды), без `if stage == ...`.

Ниже — готовая замена для твоего `TouchCubeStageEnv`: убираем `stage`, `_metric_for_stage()`, `_check_stage_done()`, и вместо этого добавляем soft-reward.

---

## Патч: soft-gating reward (замени/добавь в env)

### 1) Добавь хелперы в класс

```python
def _sigmoid(self, x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))

def _submetrics(self):
    """Все метрики (меньше = лучше) + полезные сигналы для весов."""
    cube = self._cube_pos()
    eef = self._eef_pos()
    tip_dist = self._grip_aperture()
    dxy = float(np.linalg.norm(cube[:2] - self.target_pos[:2]))
    v = float(np.linalg.norm(self._cube_linvel()))
    z = float(cube[2])

    # контакты (дискретно, но используем как "подсказку" в весах)
    contact_l = self._has_contact_with_cube(self.fing_l_tip_geom_id) or self._has_contact_with_cube(self.fing_l_leg_geom_id)
    contact_r = self._has_contact_with_cube(self.fing_r_tip_geom_id) or self._has_contact_with_cube(self.fing_r_leg_geom_id)
    contact_score = 0.5 * float(contact_l) + 0.5 * float(contact_r)  # 0, 0.5, 1.0
    no_contact = float(not (contact_l or contact_r))

    dist = float(np.linalg.norm(eef - cube))
    lift_err = float(max(0.0, self.lift_z - z))
    place_z_err = float(abs(z - self.place_z_tol))

    # метрики по этапам (все "уменьшать"):
    m_reach = dist
    m_grasp = 0.7 * dist + 0.3 * tip_dist  # простая непрерывная прокси
    m_lift = lift_err
    m_move = dxy + 0.5 * lift_err
    m_place = dxy + 0.5 * place_z_err + 0.25 * v

    open_thresh = self.grip_close_tip_dist + 0.03
    m_release = float(max(0.0, open_thresh - tip_dist) + (1.0 - no_contact) * 0.5 + 0.25 * v)

    return dict(
        dist=dist,
        tip_dist=tip_dist,
        dxy=dxy,
        z=z,
        v=v,
        contact_score=contact_score,
        no_contact=no_contact,
        m_reach=m_reach,
        m_grasp=m_grasp,
        m_lift=m_lift,
        m_move=m_move,
        m_place=m_place,
        m_release=m_release,
    )

def _soft_weights(self, S):
    """
    Плавные "готовности" p_i в [0,1].
    Поздние p_i зависят от ранних (soft hierarchy).
    """
    # "температуры" (чем меньше, тем резче включение)
    s_reach = 0.02
    s_grip  = 0.01
    s_lift  = 0.02
    s_move  = 0.03
    s_place = 0.03
    s_z     = 0.02
    s_v     = 0.05
    s_open  = 0.02

    dist = S["dist"]
    tip_dist = S["tip_dist"]
    dxy = S["dxy"]
    z = S["z"]
    v = S["v"]
    contact = S["contact_score"]
    no_contact = S["no_contact"]

    # reach: близко к кубу
    p_reach = self._sigmoid((self.reach_tol - dist) / s_reach)

    # grasp: близко + "челюсти" закрылись + контакты (контакты не обязательны, но помогают)
    p_close = self._sigmoid((self.grip_close_tip_dist - tip_dist) / s_grip)
    p_grasp = p_reach * p_close * (0.5 + 0.5 * contact)

    # lift: куб поднят
    p_lift = p_grasp * self._sigmoid((z - self.lift_z) / s_lift)

    # move: куб по XY рядом с целью
    p_move = p_lift * self._sigmoid((self.move_tol_xy - dxy) / s_move)

    # place: куб в цели + правильная высота + стабилен
    p_place = p_move \
        * self._sigmoid((self.place_tol_xy - dxy) / s_place) \
        * self._sigmoid((0.03 - abs(z - self.place_z_tol)) / s_z) \
        * self._sigmoid((self.stable_vel - v) / s_v)

    # release: раскрыли + нет контакта + стабилен
    open_thresh = self.grip_close_tip_dist + 0.03
    p_open = self._sigmoid((tip_dist - open_thresh) / s_open)
    p_release = p_place * p_open * self._sigmoid((self.stable_vel - v) / s_v) * no_contact

    return dict(
        p_reach=p_reach,
        p_grasp=p_grasp,
        p_lift=p_lift,
        p_move=p_move,
        p_place=p_place,
        p_release=p_release,
    )
```

---

### 2) В `reset()` инициализируй `prev_submetrics`

В конце `reset()` (после `mj_forward`) добавь:

```python
S = self._submetrics()
self.prev_submetrics = S
```

и убери `self.stage / self.prev_metric`.

---

### 3) Замени reward-часть в `step()`

В `step()` после `mj_step` сделай так:

```python
S = self._submetrics()
W = self._soft_weights(S)

# progress по каждой метрике (положительно, если стало лучше)
def prog(key):
    return float(self.prev_submetrics[key] - S[key])

# мягкая иерархия: поздний прогресс учитываем только когда раннее "почти готово"
r = 0.0
r += 10.0 * prog("m_reach")                         # всегда
r += 10.0 * W["p_reach"]  * prog("m_grasp")
r += 10.0 * W["p_grasp"]  * prog("m_lift")
r += 10.0 * W["p_lift"]   * prog("m_move")
r += 10.0 * W["p_move"]   * prog("m_place")
r += 10.0 * W["p_place"]  * prog("m_release")

# маленький штраф на действия
r -= float(self.action_penalty * np.sum(np.square(action)))

# success (можно оставить "почти" условие, без жёстких стадий)
success = (W["p_release"] > 0.95)

# бонус за успех (чтобы агент "закрывал" эпизод)
if success:
    r += 10.0

self.prev_submetrics = S

terminated = bool(success)
truncated = bool(self.steps >= self.max_steps)

obs = self._obs()
info = {
    "is_success": success,
    "W": W,  # полезно логировать
    "target": self.target_pos.copy(),
}
return obs, float(r), terminated, truncated, info
```

---

## Почему это реально работает

* Агент всегда получает dense-сигнал (progress), но **не может “фармить” поздние термы**, пока не сделал ранние (веса почти ноль).
* Нет дёрганья из-за `stage`-переключений, потому что всё **плавно**.

---

## Самые частые тюнинги (если всё ещё “не заводится”)

1. Если “не начинает хватать” → увеличь влияние grasp:

   * увеличь коэффициент у `prog("m_grasp")` или сделай `p_grasp = p_reach * p_close * (0.2 + 0.8*contact)`
2. Если “тащит куб, не отпускает” → увеличь `success_bonus` и/или сделай `m_release` сильнее (штраф за контакт + за “не открыл”).
3. Если веса слишком “жёсткие” → увеличь `s_*` (температуры), будет мягче.

---

Если хочешь, я могу прислать **полную версию файла `touch_cube_env.py`** уже с этим режимом (без `stage` вообще), и добавить:

* логирование `W` в TensorBoard,
* и критерий success без termination (чтобы можно было потом легко включить HER).
