Коротко: «короткий BC-претрен» = быстрый поведенческий клонинг (Behavioral Cloning) перед RL — чтобы policy умела делать хоть что-то осмысленное (у вас: корректный pinch), а дальше её уже дообучает SAC+HER.

# Зачем

* На стадии 3 (pinch) успехи редки → сигнал от награды/TD слабый.
* Пара тысяч градиент-шагов супервизии по демонстрациям даёт «мостик»: policy сразу ставит пальцы правильно и чаще попадает в область, где HER начинает работать.

# Что именно делаем

1. Сохраняем демо-датасет из успешных (или частично успешных) траекторий фазы 3:
   пары `(obs_dict, action)`; в `obs_dict` — ваши `observation`, `achieved_goal`, `desired_goal` в том же нормализованном виде, что и на тренинге.

2. Запускаем *короткий* supervised-тренинг актёра:

* **Лосс BC**: максимизируем правдоподобие демонстрационного действия под вашей гауссовой политикой
  (L_{\text{BC}} = -\mathbb{E}[\log \pi_\theta(a_{\text{demo}}|s)])
  (или MSE между (a_{\text{demo}}) и (\mu_\theta(s)) — тоже ок).
* **Объём**: обычно хватает ~5–20k градиент-шагов с batch 256–1024 (ориентируйтесь по убыванию лосса, не «впихивайте» слишком много — иначе переобучите на демо).
* **Что тренируем**: минимум актёр (policy); опционально фичи-экстрактор, но критик лучше не трогать на этой стадии.

3. Переходим к обычному SAC+HER и, чтобы не «забыть» навык сразу:

* Первые (K) апдейтов добавляем к RL-лоссу маленький **BC-штраф** с коэффициентом (\lambda_{\text{BC}}), плавно затухающий к нулю (cosine/linear decay).
* По желанию — **Q-filter**: применять BC-лосс только если (Q(s, a_{\text{demo}}) > Q(s, \pi(s))).

# Мини-рецепт под SB3 (SAC + HER)

Идея: быстро подправить актёр через лог-правдоподобие демонстраций.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

# 1) Загружаем демонстрации (нормализованные так же, как на тренинге)
# obs is a dict of np arrays: {"observation":..., "achieved_goal":..., "desired_goal":...}
obs_tensor = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in demos_obs.items()}
act_tensor = torch.as_tensor(demos_actions, dtype=torch.float32)

dataset = TensorDataset(
    obs_tensor["observation"], obs_tensor["achieved_goal"], obs_tensor["desired_goal"], act_tensor
)
loader = DataLoader(dataset, batch_size=512, shuffle=True, drop_last=True)

policy = model.policy
policy.set_training_mode(True)               # включаем train-режим
optim = policy.actor.optimizer               # SB3 уже создал оптимайзер для актёра

def make_obs_dict(o, ag, dg):
    # SB3 MultiInputPolicy ждёт словарь тензоров
    return {"observation": o, "achieved_goal": ag, "desired_goal": dg}

# 2) Короткий BC-претрен актёра
for step in range(10000):                    # ~10k шагов как отправная точка
    for o, ag, dg, a_demo in loader:
        obs_batch = make_obs_dict(o, ag, dg)
        dist = policy.get_distribution(obs_batch)   # Диаг.гаусс; совместимо с log_prob
        neg_loglik = -dist.log_prob(a_demo).mean()  # L_BC
        optim.zero_grad()
        neg_loglik.backward()
        optim.step()
```

Дальше запускаете `model.learn(...)` как обычно. Если хотите «смягчить» забывание в первые апдейты — добавьте в свой форк SAC смешанный лосс `L_total = L_RL + λ(t) * L_BC(batch_demo)` с линейным/косинусным спадом `λ(t)` к нулю.

# Практические заметки

* **Данные важнее объёма.** Лучше 10–20 аккуратных успешных pinch-роллаутов, чем сотни «грязных». В траекториях должно явно встречаться корректное сведение пальцев и удержание ≥N шагов (под вашу метрику).
* **Совместимость нормализаций.** Если вы используете VecNormalize/скейлинг obs — применяйте те же параметры при формировании батчей BC.
* **Action bounds.** Убедитесь, что демонстрационные действия в пределах action_space; если у вас tanh-политика — корректно сопоставляйте «сырой» action и выход актора.
* **HER всё ещё нужен.** BC даёт «точку входа», а не решает задачу. После претрена HER начнёт эффективно «доучивать» нюансы pinch.

Если хотите, могу дать точный `diff` для добавления краткого BC-претраина прямо в вашу функцию `train_sac_her` (без сторонних либ), или вариант с «успешным буфером» и затухающим `λ_BC`.
