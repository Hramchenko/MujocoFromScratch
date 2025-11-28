import numpy as np

def soft_clamp(x, min_val, max_val, sharpness=1.0):
    # sharpness > 1 => жестче похоже на clip
    mid = 0.5 * (min_val + max_val)
    half = 0.5 * (max_val - min_val)
    return mid + half * np.tanh((x - mid) * sharpness / half)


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
        dist_raw = np.linalg.norm(errvec, axis=1)
        
        k = 3.5  # стартовое значение
        phi = 1.0 - np.tanh(k * dist_raw)
        return phi        
        
        
        
        
        #dist = np.minimum(dist_raw, self.dist_cap)[:, None]
        #dist = np.tanh(0.1*dist_raw)[:, None]
        dist_cap = 3 #self.dist_cap
        dist = soft_clamp(dist_raw, 0, dist_cap, sharpness=5)[:, None]
        

         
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


class PBRS_new:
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
