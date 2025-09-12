Отличный запуск! Ниже — почему **именно эта комбинация флагов** “завела” обучение и убрала прежние затыки.

# Что именно помогло

**1) Параллельные среды: `--n-envs 8 --env-type subproc`**
Больше сред = больше разнообразия переходов за единицу времени и стабильнее off-policy тренинг. `SubprocVecEnv` реально выполняет окружения параллельно в отдельных процессах, поэтому буфер наполняется быстрее и HER получает богаче «сырьё» для релэйблинга целей. Это ровно то, для чего в SB3 существуют векторизованные среды. ([stable-baselines3.readthedocs.io][1])

**2) Нормализация: `--normalize` (VecNormalize)**
Робототехника = «пёстрые» масштабы признаков (углы в рад, метры, скорости). `VecNormalize` сглаживает статистики наблюдений онлайн (скользящее среднее/дисперсия), что делает градиенты актёра/критиков устойчивее. Плюс ты сохраняешь/подгружаешь те же статистики для демонстрации, чтобы политика видела «тот же мир». ([stable-baselines3.readthedocs.io][2])

**3) HER «раскрылся»: длинные эпизоды + «future»-семплирование**
Ты дал **600k шагов** и **8 сред** → много эпизодов, а значит много будущих состояний для стратегии `future` (HER делает виртуальные переходы с заменой цели на будущую позицию из *того же эпизода*). Ключ: эпизоды не обрываются слишком рано ⇒ есть «будущее», из которого можно сэмплировать. ([stable-baselines3.readthedocs.io][3])

**4) `--ignore-base-termination`**
Раньше эпизоды часто заканчивались из-за штрафа/касания пола → у HER с `future` практически не оставалось «будущих кадров» для релэйблинга. С этим флагом твоя обёртка не завершает эпизод на базовых терминациях, и HER получает плотный материал даже из неудачных траекторий (а «успех» всё равно формализован порогом по расстоянию). Это критично именно для `future`-стратегии. (Механика `future` в коде HER прямо опирается на индексы будущих шагов внутри эпизода.) ([stable-baselines3.readthedocs.io][4])

**5) Потенциальное shaping’-вознаграждение настроено «в меру»**
Пара `--w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10` дала направляющий градиент: тянуться к кубику (distance), стремиться сверху (top-margin), не «класть локоть на стол» (elbow-margin), и не «заваливать» критику близко к цели (saturation `dist_cap`). Мы используем **разностный** (potential-based) shaping, который теоретически не меняет оптимальную политику, лишь ускоряет обучение — классический результат Ng, Harada, Russell. ([people.eecs.berkeley.edu][5])

**6) Плавность и масштаб действия: `--action-smooth 0.85 --action-scale-mul 0.95`**
Сглаживание действия (EMA) убрало высокочастотные «дёрганья», а лёгкое уменьшение амплитуды дало более «подконтрольные» шаги для позиционных сервоприводов (в твоей модели — `position`-актуаторы). Итог — меньше шумных штрафов, критики не «разлетаются».

**7) Энтропия SAC: `--ent-coef auto_0.05 --target-entropy -2.5`**
SAC автоматически настраивает «температуру» (энтропийный коэффициент α) — это делает обучение устойчивее. Выбор target entropy чуть «жёстче» классического эвристического −|A| (у тебя |A|=3 → около −3), то есть ты поощряешь *чуть менее* стохастическую политику после разогрева — полезно, когда есть shaping и ясный градиент на цель. Всё это соответствует реализованной в SB3 авто-настройке энтропии. ([stable-baselines3.readthedocs.io][6])

**8) Curriculum с границами `--curr-boundaries 150000,350000`**
Сначала задача проще (широкий «радиус успеха» и мягкие штрафы), затем по мере обучения мы ужесточаем критерии/штрафы. Это классическая идея curriculum learning: учить от простого к сложному улучшает сходимость и обобщение. ([Ronan Collobert][7])

**9) Периодический viewer `--pv-*`**
На обучение не влияет (кроме паузы), но позволил тебе верифицировать, что политика действительно тянется к цели именно на той стадии куррикулума, где она обучается/оценивается.

---

## Почему раньше не шло (и почему теперь идёт)

* **Мало и «бедных» данных для HER.** Короткие/ранние терминации обнуляли смысл `future`-релэйблинга; теперь эпизоды длиннее, сред больше и терминации базы игнорируются → HER реально работает. ([stable-baselines3.readthedocs.io][3])
* **Нестабильные масштабы признаков.** Без `VecNormalize` критики переобучались на «сырой» масштаб наблюдений; нормализация стабилизировала целевые значения и градиенты. ([stable-baselines3.readthedocs.io][2])
* **Слишком стохастичная либо слишком «жёсткая» политика.** Авто-энтропия SAC с разумным `target_entropy` дала хороший баланс exploration/exploitation. ([stable-baselines3.readthedocs.io][8])
* **«Дёрганье» привода.** Сглаживание действия и ограничение масштаба устранили высокочастотный шум в управлении, что особенно важно для позиционных актуаторов.
* **Неверная метрика успеха в логах.** (Теперь у тебя уже ок.) Для `rollout/success_rate` SB3 требует `is_success` на финальном шаге и протаскивания через монитор — это у тебя реализовано вместе с `VecMonitor`. ([stable-baselines3.readthedocs.io][1])

Если коротко: ты одновременно улучшил **сбор данных** (8 env + subproc), **стабильность представления** (VecNormalize), **обучаемость** (curriculum + potential-shaping) и **поиск политики** (SAC с авто-энтропией и сглаженными действиями). В такой конфигурации и SAC, и HER начинают работать «как задумано».

[1]: https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html?utm_source=chatgpt.com "Vectorized Environments - Stable Baselines3 - Read the Docs"
[2]: https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/common/vec_env/vec_normalize.html?utm_source=chatgpt.com "stable_baselines3.common.vec_env.vec_normalize"
[3]: https://stable-baselines3.readthedocs.io/en/master/modules/her.html?utm_source=chatgpt.com "HER — Stable Baselines3 2.7.1a0 documentation"
[4]: https://stable-baselines3.readthedocs.io/en/v1.6.2/_modules/stable_baselines3/her/her_replay_buffer.html?utm_source=chatgpt.com "stable_baselines3.her.her_replay_buffer - Stable Baselines3"
[5]: https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf?utm_source=chatgpt.com "Theory and application to reward shaping - People @EECS"
[6]: https://stable-baselines3.readthedocs.io/en/master/modules/sac.html?utm_source=chatgpt.com "SAC — Stable Baselines3 2.7.1a2 documentation"
[7]: https://ronan.collobert.com/pub/2009_curriculum_icml.pdf?utm_source=chatgpt.com "Curriculum Learning - Ronan Collobert"
[8]: https://stable-baselines3.readthedocs.io/en/v2.0.0/modules/sac.html?utm_source=chatgpt.com "SAC — Stable Baselines3 2.0.0 documentation"
