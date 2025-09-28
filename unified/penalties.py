import numpy as np


class PBRS:

    def __init__(self,
        gamma: float = 0.98,
        w_dist: float = 4.0,
        w_top: float = 1.6,
        top_margin: float = 0.03,
        w_elbow: float = 1.0,
        elbow_margin: float = 0.06,
        dist_cap: float = 0.10):
        self.gamma = gamma
        self.dist_cap = dist_cap
        self.elbow_margin = elbow_margin
        self.top_margin = top_margin
        self.w_elbow = w_elbow
        self.w_top = w_top
        self.w_dist = w_dist


    def phi(self, cube_pos, eef, elbow_z) -> float:
        """
        Это потенциальная функция Φ(s), из которой далее строится PBRS-шейпинг:
        shaping = γ·Φ(s′) − Φ(s). Если робот делает «правильное» действие (подходит к кубу, поднимает хватку над кубом, не опускает «локоть»), сумма штрафов уменьшается → Φ становится более высокой (т.к. стоит минус перед суммой) → разность γΦ(s′)−Φ(s) положительная и даёт дополнительную награду. Такой шейпинг по теореме Ng–Harada–Russell не меняет оптимальную политику, если используется именно как разность потенциалов между соседними состояниями (а не как абсолютная добавка в каждом шаге) — поэтому это безопасный способ «подталкивать» политику без искажения цели обучения. 
        people.eecs.berkeley.edu
        +1

        (Доп. факт: PBRS эквивалентен особой инициализации Q-значений, что даёт ещё интуиции о том, почему он ускоряет обучение. 
        arXiv
        )

        Интерпретация трёх слагаемых:

        dist (с dist_cap) — тянет EEF к кубу, но не раздувает градиенты на дальних расстояниях.

        top — штрафует, если EEF ниже плоскости «чуть выше куба» (куб.z + top_margin): подталкивает подводить хват сверху.

        elbow — мягкое требование держать «локоть» выше порога (геометрическая безопасность/кинетика).
        """
        errvec = (cube_pos - eef).astype(np.float32)
        dist = np.minimum(np.linalg.norm(errvec, axis=1), self.dist_cap)[:, None]
        if dist.shape[0] != errvec.shape[0]:
            print("zzz", errvec.shape, dist.shape)
            raise Exception()
        top  = np.maximum(0.0, (cube_pos[:, 2:2+1] + self.top_margin) - eef[:, 2:2+1])
        if top.shape[0] != errvec.shape[0]:
            raise Exception()
        elbow = np.maximum(0.0, self.elbow_margin - elbow_z)
        result = -(self.w_dist*dist + self.w_top*top + self.w_elbow*elbow)
        if (result.shape[0] != errvec.shape[0]) or (result.shape[1] != 1):
            print("rrr", result.shape)
            print("TTT", (self.w_dist*dist).shape, (self.w_top*top).shape, (self.w_elbow*elbow).shape)
            raise Exception()

        return result    
    
    def calc(self, phi_prev, phi_next):
        shaped = self.gamma * phi_next - phi_prev
        return shaped
