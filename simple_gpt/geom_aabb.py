import numpy as np
import mujoco

def geom_aabb_world(model: mujoco.MjModel, data: mujoco.MjData, gid: int):
    """Возвращает (aabb_min, aabb_max) в мировых координатах для BOX-геома."""
    gtype = model.geom_type[gid]
    if gtype != mujoco.mjtGeom.mjGEOM_BOX:
        raise NotImplementedError(f"geom_aabb_world: implemented only for BOX, got type={gtype}")

    # half-sizes for box
    hs = model.geom_size[gid].copy()  # (3,) = [hx, hy, hz]

    # world pose
    p = data.geom_xpos[gid].copy()                   # (3,)
    R = data.geom_xmat[gid].reshape(3, 3).copy()     # (3,3)

    # 8 углов бокса в локальной СК геома
    corners_local = np.array([
        [+hs[0], +hs[1], +hs[2]],
        [+hs[0], +hs[1], -hs[2]],
        [+hs[0], -hs[1], +hs[2]],
        [+hs[0], -hs[1], -hs[2]],
        [-hs[0], +hs[1], +hs[2]],
        [-hs[0], +hs[1], -hs[2]],
        [-hs[0], -hs[1], +hs[2]],
        [-hs[0], -hs[1], -hs[2]],
    ], dtype=np.float64)

    # в мир
    corners_world = (corners_local @ R.T) + p  # (8,3)

    aabb_min = corners_world.min(axis=0)
    aabb_max = corners_world.max(axis=0)
    return aabb_min, aabb_max


def body_aabb_world(model: mujoco.MjModel, data: mujoco.MjData, body_id: int):
    """AABB по всем геомам тела (объединение)."""
    adr = model.body_geomadr[body_id]
    num = model.body_geomnum[body_id]
    if num == 0:
        raise ValueError("body has no geoms")

    mins = []
    maxs = []
    for gid in range(adr, adr + num):
        # если у тела есть не-box геомы — можно либо пропускать, либо расширить реализацию
        gtype = model.geom_type[gid]
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            mn, mx = geom_aabb_world(model, data, gid)
            mins.append(mn)
            maxs.append(mx)
        else:
            # минимально: можно хотя бы оценить по сфере радиуса geom_rbound
            # (чтобы не падать), но для кубика обычно не нужно
            p = data.geom_xpos[gid].copy()
            r = model.geom_rbound[gid]
            mn = p - r
            mx = p + r
            mins.append(mn)
            maxs.append(mx)

    aabb_min = np.min(np.stack(mins, axis=0), axis=0)
    aabb_max = np.max(np.stack(maxs, axis=0), axis=0)
    return aabb_min, aabb_max