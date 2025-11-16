Отличный кейс. Ниже — «устойчивый» критерий захвата, который не опирается на параллельность граней и работает даже когда кубик сначала клинится ребром/углом и постепенно доверчивается в пальцах.

Ключевая идея: проверяем **силовое замыкание вдоль оси сжатия** (линии между кончиками пальцев), а не ориентиры по нормалям граней. Это автоматически покрывает касания по ребру/углу и мягкую «доверотку».

---

# Критерий захвата (в 2 уровня)

**Обозначения (доступно в твоей модели):**

* Кончики: геомы `fing_l_tip` и `fing_r_tip`, у них есть сайты `fing_l_tip_site`, `fing_r_tip_site`.
* Куб: `cube_geom`.
* Параметры трения кончиков и куба заданы в MJCF; масса куба 0.1 кг. Есть датчик момента на шарнире хвата `tau_grip` (на левой створке) и симметрия створок через `<equality>`. 

**Ось сжатия** `v̂`: единичный вектор из правого кончика в левый (или наоборот — важно фиксировать знак и использовать последовательно). Берём позиции по сайтам кончиков; это стабильнее, чем считать из угла сустава.

---

## A) Срабатывание «grasp_onset» (начало захвата)

Считаем контакты «кончик ↔ кубик», раскладываем силы в мировой системе и проецируем на ось сжатия `v̂`.

* Пусть

  * `F_L = Σ max(0,  -f_i · v̂)` по всем контактам **левого** кончика с кубом,
  * `F_R = Σ max(0,   f_j · v̂)` по всем контактам **правого** кончика с кубом.
    (Смысл: левый давит вправо, правый — влево, то есть навстречу друг другу по `v̂`.)

* Дополнительно контролируем «утечки» силы вне оси сжатия:

  * `F_out = Σ || f_k - (f_k·v̂) v̂ ||` по всем контактам обоих кончиков с кубом.

* **Условия «grasp_onset»:**

  1. `F_L > Fmin` и `F_R > Fmin` — обе стороны реально сжимают,
  2. `F_out ≤ β · (F_L + F_R)` — сила не уходит заметно «вбок» (обычно β=0.6…1.0),
  3. Держится ≥ *K_onset* кадров подряд (3–6 достаточно), чтобы отсечь кратковременные пики от удара/скольжения.

**Как выбрать `Fmin`:**
Нужно, чтобы суммарное трение двух пальцев «держало» вес кубика:
`μ_eff · (F_L + F_R) ≥ m g`.
Отсюда удобно брать
`Fmin = α · (m g) / (2 μ_eff)` с `α≈0.8…1.0`.
Для твоих параметров (m=0.1 кг → m g≈0.98 Н; у кончиков `friction[0]=1.6`, у куба 0.4; смешанное трение обычно около 0.8…1.2) разумный старт — `Fmin ≈ 0.5…0.7 Н`. 

> Почему это работает при непараллельных гранях?
> Потому что мы не требуем совпадения нормалей граней с направлением пальцев: достаточно, чтобы **проекция** контактных сил с обоих кончиков **сходилась** вдоль оси сжатия и была не слишком «косой» (ограничение через `F_out`). Куб может клиниться ребром/углом, постепенно довернуться — и критерий всё равно валиден.

---

## B) «grasp_stable» (устойчивый хват — то, что хочется для награды/флага успеха фазы 3)

Добавляем к условиям A ещё две проверки устойчивости:

4. **Дезамбигация «зажима в пол»**: внешняя опора на стол мала.
   Оценка: суммарная нормальная сила контактов **куб–пол** `F_floor` за последние *K_stable* кадров мала: `F_floor ≤ γ · (F_L + F_R)` (γ≈0.1…0.2) **или** куб поднят над столом на `Δz ≥ 5…10 мм` относительно старта.

5. **Геометрическая «клетка» (опционально, но помогает):**
   Центр куба должен находиться «между» кончиками:
   `|(c - m)·v̂| ≤ 0.5·a - δ`, где `a = ||p_r - p_l||` — текущий зазор между кончиками, `m` — середина между кончиками, `δ≈3…5 мм` — небольшой запас.
   Это заставляет пальцы реально «обнимать» куб, а не просто царапать одну грань сбоку.

И всё это удерживается в течение *K_stable* кадров (обычно 6–12).

---

# Непрерывный «скор» для PBRS

Для shaping-части удобно формировать **скалярный скор**:

```
score = wF * clamp01( min(F_L, F_R) / Fmin )
      * wAx * clamp01( (F_L + F_R) / ( (F_L + F_R) + F_out + ε ) )
      * wC  * clamp01( (0.5*a - |(c - m)·v̂| - δ) / δ_max )
```

Весами можно задать приоритеты: `wF=1.0, wAx=0.6, wC=0.4`. Этот скор растёт, когда:

* обе стороны давят сильнее (`min(F_L, F_R)`),
* давление «прямое», а не с большим боковым сдвигом (`F_out` мало),
* куб всё больше оказывается между пальцами (геометрическая «клетка»).

---

# Готовый код (MuJoCo Python API)

Ниже — минимально самодостаточная реализация детектора. Работает с новым `mujoco` (mjx/dm-control адаптируется похожим образом). Нужны реальные имена геометрий/сайтов из твоей MJCF: `fing_l_tip`, `fing_r_tip`, `fing_l_tip_site`, `fing_r_tip_site`, `cube_geom` — они у тебя именно такие. 

```python
import numpy as np
import mujoco as mj

class GraspDetector:
    def __init__(self, model, *,
                 geom_left_tip='fing_l_tip',
                 geom_right_tip='fing_r_tip',
                 site_left_tip='fing_l_tip_site',
                 site_right_tip='fing_r_tip_site',
                 geom_cube='cube_geom',
                 geom_floor='floor',
                 m_cube=0.1,
                 mu_eff=0.9,
                 alpha=0.9,
                 beta=0.8,
                 gamma=0.15,
                 delta=0.003,
                 delta_max=0.02,
                 k_onset=4,
                 k_stable=8):
        self.model = model
        # ids
        self.g_left = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom_left_tip)
        self.g_right = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom_right_tip)
        self.g_cube  = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom_cube)
        self.g_floor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom_floor)
        self.s_left  = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, site_left_tip)
        self.s_right = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, site_right_tip)

        self.Fmin = alpha * (m_cube * 9.81) / (2.0 * mu_eff)
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.delta_max = delta_max
        self.k_onset = k_onset
        self.k_stable = k_stable

        self.onset_buf = 0
        self.stable_buf = 0
        self.c0 = None  # z-уровень куба в начале эпизода (для Δz)

    def _axis_and_gap(self, data):
        pL = data.site_xpos[self.s_left]
        pR = data.site_xpos[self.s_right]
        v = pR - pL
        a = np.linalg.norm(v) + 1e-9
        vhat = v / a
        mid = 0.5 * (pL + pR)
        return vhat, a, mid

    def _contact_forces_world(self, data, geomA, geomB_predicate):
        """Собираем все контакты, где один из геомов == geomA, а второй удовлетворяет предикату.
           Возвращаем список кортежей (f_world, pos)."""
        out = []
        # mj_contactForce пишет силу в системе контакта: [fn, ft1, ft2, 0, 0, 0] (обычно)
        # Преобразуем в мировой базис через контактный фрейм R (3x3), который хранится в contact.frame (shape 9).
        for k in range(data.ncon):
            con = data.contact[k]
            g1, g2 = con.geom1, con.geom2
            if not (g1 == geomA or g2 == geomA):
                continue
            other = g2 if g1 == geomA else g1
            if not geomB_predicate(other):
                continue

            frc = np.zeros(6, dtype=float)
            mj.mj_contactForce(self.model, data, k, frc)
            # сила в фрейме контакта
            fn, ft1, ft2 = frc[0], frc[1], frc[2]
            f_local = np.array([fn, ft1, ft2])
            # матрица поворота контакта → мир
            R = np.array(con.frame).reshape(3, 3)  # столбцы — оси фрейма контакта
            f_world = R @ f_local
            out.append((f_world, con.pos.copy()))
        return out

    def _sum_normals_along_axis(self, forces, vhat, side):
        """Проекция на ось сжатия: side='left' даёт max(0, -f·v̂), 'right' даёт max(0, +f·v̂)."""
        acc = 0.0
        leak = 0.0
        for f, _ in forces:
            proj = float(f.dot(vhat))
            if side == 'left':
                acc += max(0.0, -proj)
            else:
                acc += max(0.0,  proj)
            leak += np.linalg.norm(f - proj * vhat)
        return acc, leak

    def _floor_normal_on_cube(self, data):
        """Оценка нормальной силы пола на куб (приближенно по сумме нормалей в контактах cube-floor)."""
        F = 0.0
        for k in range(data.ncon):
            con = data.contact[k]
            pair = {con.geom1, con.geom2}
            if self.g_cube in pair and self.g_floor in pair:
                frc = np.zeros(6)
                mj.mj_contactForce(self.model, data, k, frc)
                F += max(0.0, frc[0])  # нормальная составляющая
        return F

    def reset(self, data):
        # запомним стартовую высоту COM куба
        cbody = self.model.geom_bodyid[self.g_cube]
        self.c0 = data.xipos[cbody, 2]  # COM-body pos z (xipos — CoM body world position)
        self.onset_buf = 0
        self.stable_buf = 0

    def step(self, data):
        vhat, a, mid = self._axis_and_gap(data)
        # Контакты кончиков с кубом
        left_forces  = self._contact_forces_world(data, self.g_left,  lambda g: g == self.g_cube)
        right_forces = self._contact_forces_world(data, self.g_right, lambda g: g == self.g_cube)

        F_L, leak_L = self._sum_normals_along_axis(left_forces,  vhat, side='left')
        F_R, leak_R = self._sum_normals_along_axis(right_forces, vhat, side='right')
        F_out = leak_L + leak_R

        # геометрическая клетка (опционально)
        cbody = self.model.geom_bodyid[self.g_cube]
        cpos = data.xipos[cbody]  # COM
        cage_ok = (0.5 * a - abs((cpos - mid).dot(vhat)) - self.delta) > 0.0

        # onset
        onset_now = (F_L > self.Fmin) and (F_R > self.Fmin) and (F_out <= self.beta * (F_L + F_R))
        self.onset_buf = min(self.k_onset, self.onset_buf + 1) if onset_now else 0
        grasp_onset = (self.onset_buf >= self.k_onset)

        # stable: нет «зажима в пол» или заметный подъем
        F_floor = self._floor_normal_on_cube(data)
        dz = (cpos[2] - (self.c0 if self.c0 is not None else cpos[2]))
        stable_now = grasp_onset and (F_floor <= self.gamma * (F_L + F_R) or dz >= 0.007) and cage_ok
        self.stable_buf = min(self.k_stable, self.stable_buf + 1) if stable_now else 0
        grasp_stable = (self.stable_buf >= self.k_stable)

        # непрерывный «скор» для PBRS
        eps = 1e-6
        s_force = min(F_L, F_R) / (self.Fmin + eps)
        s_axis  = (F_L + F_R) / ((F_L + F_R) + F_out + eps)
        # геометрию смягчим, чтобы не обнуляло скор, если куб ещё доверчивается
        cage_margin = (0.5 * a - abs((cpos - mid).dot(vhat)) - self.delta)
        s_cage = np.clip((cage_margin) / (self.delta_max + eps), 0.0, 1.0)
        score = (1.0 * np.clip(s_force, 0.0, 1.0)
                 * 0.6 * np.clip(s_axis,  0.0, 1.0)
                 * 0.4 * s_cage)

        debug = dict(F_L=F_L, F_R=F_R, F_out=F_out, F_floor=F_floor, dz=dz, cage_ok=bool(cage_ok),
                     onset_buf=self.onset_buf, stable_buf=self.stable_buf,
                     axis_gap=a, Fmin=self.Fmin, score=score)
        return grasp_onset, grasp_stable, score, debug
```

**Как встраивать:**

* Вызывай `detector.reset(data)` в начале эпизода.
* На каждом шаге делай `grasp_onset, grasp_stable, score, debug = detector.step(data)`.
* Для shaped-награды добавь небольшой коэффициент к `score` (например, `+ 0.2 * score`) и **единовременный бонус** при `grasp_stable=True`.
* В условиях успеха фазы 3 используй `grasp_stable`, а для «предуспеха» — `grasp_onset`.

---

## Практические подсказки по порогам

* Начни с `μ_eff=0.9`, `Fmin≈0.6 Н`, `β=0.8`, `γ=0.15`, `K_onset=4`, `K_stable=8`, `δ=3 мм`.
* Если хватает «в бок» (много сдвига), уменьшай `β`.
* Если ложно срабатывает, когда прижимает к полу — увеличь `γ` или требуемый `Δz` для стабильности.
* Если хват не загорается при реальном сжатии — слегка понизь `Fmin` или увеличь `K_onset` (для фильтра шпилек).

---

Если хочешь, я подгоню численные пороги под твои реальные масштабы зазора/жёсткостей, и добавлю версию под `mujoco_py` (API для контактов там немного отличается).
