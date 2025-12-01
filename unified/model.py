import os
from relative_path import relative_path

# ====== длина звеньев (равные) ======
L = 0.28  # м, одинаково для плеча и предплечья

def load_model(use_mocap=False):
    f = "model.xml"
    if use_mocap:
        f = "model_wmocap.xml"
    p = relative_path(__file__, f)
    s = ""
    with open(p, "r") as f:
        for l in f.readlines():
            s += l + "\n"
    return s

# # ===================== MJCF =====================
# MJCF = load_model()