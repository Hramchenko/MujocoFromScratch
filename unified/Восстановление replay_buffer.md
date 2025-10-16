Точно! Вот куда и как «рубить» апдейты:

* **Отключить обновление весов модели:** в SB3 достаточно временно поставить `model.gradient_steps = 0` — оптимайзеры не совершают шаги.
* **Заморозить обновление статистики нормализации:** найти `VecNormalize` внутри векторайзера и выставить `vecnorm.training = False` (нормализация по-прежнему применяется, но `running_mean/var` не меняются).

Минимальный, «нехитрый» патч к твоей функции, чтобы собирать траектории батчами и *не* обучаться в это время:

```python
from stable_baselines3.common.vec_env import VecNormalize

def _get_vecnorm(venv):
    env = venv
    while env is not None:
        if isinstance(env, VecNormalize):
            return env
        env = getattr(env, "venv", None)
    return None

def learn_until_episodes(model, min_episodes: int, chunk_steps: int = 10_000, include_timeouts=False):
    import numpy as np

    def episodes_in_buffer(rb, include_timeouts=False) -> int:
        if rb is None:
            return 0
        pos = rb.buffer_size if rb.full else rb.pos
        dones = np.asarray(rb.dones)[:pos].astype(bool)
        timeouts = np.asarray(getattr(rb, "timeouts", np.zeros_like(dones)))[:pos].astype(bool)
        return int((dones | timeouts).sum()) if include_timeouts else int((dones & ~timeouts).sum())

    # --- freeze: веса + обновление нормализации ---
    orig_gs = model.gradient_steps
    model.gradient_steps = 0

    vecnorm = _get_vecnorm(model.get_env())
    orig_vn_training = None
    if vecnorm is not None:
        orig_vn_training = bool(vecnorm.training)
        vecnorm.training = False  # перестаём обновлять статы, но продолжаем нормировать

    # (не обязательно, но можно) перевести политику в eval-режим
    if hasattr(model, "policy"):
        model.policy.set_training_mode(False)

    try:
        while True:
            model.learn(total_timesteps=chunk_steps, reset_num_timesteps=False)
            n = episodes_in_buffer(model.replay_buffer, include_timeouts=include_timeouts)
            print(f"[buf] episodes={n}, capacity={model.replay_buffer.buffer_size}")
            if n >= min_episodes:
                break
    finally:
        # --- unfreeze обратно ---
        model.gradient_steps = orig_gs
        if vecnorm is not None and orig_vn_training is not None:
            vecnorm.training = orig_vn_training
        if hasattr(model, "policy"):
            model.policy.set_training_mode(True)
```

Куда вставить:

* Вызывай `learn_until_episodes(model, min_episodes=... , chunk_steps=10_000)` сразу после загрузки модели/окружения.
* После выхода из функции весы и нормализация вернутся к исходным настройкам, и можно запускать обычное обучение.

