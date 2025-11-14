class ReplayBuffer:

    def __init__(self, env):
        self.env = env
        # ---- Suffix Replay (Backplay) конфиг ----
        self.suffix_horizons_sec = [1.0, 2.0]  # брать снимки за 1–2 c до финала
        self.suffix_bank_capacity = 200   # сколько эпизодов с успехом хранить        
    
        # предрасчёт горизонтов ...
        self._h_steps = [
            max(1, int(sec / (env.base.dt * env.base.substeps)))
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
    
    def clear_state_ring(self):
        self._ep_state_ring.clear()

    def new_root(self):        
        # обычный путь: НОВЫЙ «корень»
        self._ep_root_id = self._root_counter
        self._root_counter += 1
    


    def _record_step_state(self):
        # вызываем каждый step — складываем снимки в кольцо
        self._ep_state_ring.append(self.env._snapshot_state())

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