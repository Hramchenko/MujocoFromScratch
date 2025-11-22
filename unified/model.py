import os

# ====== длина звеньев (равные) ======
L = 0.28  # м, одинаково для плеча и предплечья

def load_model():
    d = os.path.dirname(__file__)
    p = os.path.join(d, "model.xml")
    s = ""
    with open(p, "r") as f:
        for l in f.readlines():
            s += l + "\n"
    return s

# ===================== MJCF =====================
MJCF = load_model()