import math
import numpy as np
import omni
from pxr import Usd, UsdGeom, Gf
try:
    from omni.isaac.debug_draw import _debug_draw
    _dd = _debug_draw.acquire_debug_draw_interface()
    _HAS_DEBUG_DRAW = True
except Exception:
    _dd = None
    _HAS_DEBUG_DRAW = False



_EPS = 1e-12

def normalize_gf(v: Gf.Vec3d) -> Gf.Vec3d:
    n = v.GetLength()
    if n < 1e-12:
        return Gf.Vec3d(0.0, 0.0, 0.0)
    return v / n


def safe_orthogonal_gf(v: Gf.Vec3d) -> Gf.Vec3d:
    ax, ay, az = abs(v[0]), abs(v[1]), abs(v[2])

    if ax <= ay and ax <= az:
        other = Gf.Vec3d(1,0,0)
    elif ay <= ax and ay <= az:
        other = Gf.Vec3d(0,1,0)
    else:
        other = Gf.Vec3d(0,0,1)

    return normalize_gf(Gf.Cross(v, other))

def look_at_rotation_world(forward_world: Gf.Vec3d, up_world: Gf.Vec3d) -> Gf.Quatd:
    """
    Returns quaternion for a frame where:
      local +Z = forward_world
      local +Y = up_world (as close as possible)
      local +X = right
    """
    fwd = normalize_gf(forward_world)
    if fwd.GetLength() < 1e-12:
        raise ValueError("Forward vector is zero.")

    up = normalize_gf(up_world)
    if up.GetLength() < 1e-12 or abs(Gf.Dot(fwd, up)) > 0.999:
        up = safe_orthogonal_gf(fwd)

    # Right-handed basis
    right = normalize_gf(Gf.Cross(fwd, up))
    up2 = normalize_gf(Gf.Cross(right, fwd))

    R = Gf.Matrix3d(1.0)
    R.SetColumn(0, right)
    R.SetColumn(1, up2)
    R.SetColumn(2, fwd)

    q = R.ExtractRotation().GetQuat()
    return q.GetNormalized()

def get_stage_up_vector(stage: Usd.Stage) -> Gf.Vec3d:
    """
    Returns the world up vector of the current USD stage.
    """
    up_axis = UsdGeom.GetStageUpAxis(stage)

    if up_axis == UsdGeom.Tokens.y:
        return Gf.Vec3d(0.0, 1.0, 0.0)
    elif up_axis == UsdGeom.Tokens.z:
        return Gf.Vec3d(0.0, 0.0, 1.0)
    else:
        # Safe fallback
        return Gf.Vec3d(0.0, 1.0, 0.0)

def gf_to_np(v: Gf.Vec3d) -> np.ndarray:
    return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)


def np_to_gf(v: np.ndarray) -> Gf.Vec3d:
    return Gf.Vec3d(float(v[0]), float(v[1]), float(v[2]))


def normalize_np(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < _EPS:
        return np.zeros(3, dtype=np.float64)
    return v / n


def normalize_gf(v: Gf.Vec3d) -> Gf.Vec3d:
    n = v.GetLength()
    if n < _EPS:
        return Gf.Vec3d(0.0, 0.0, 0.0)
    return v / n


def get_stage():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open.")
    return stage


def get_world_transform(stage: Usd.Stage, prim_path: str, time=Usd.TimeCode.Default()) -> Gf.Matrix4d:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Invalid prim path: {prim_path}")
    xform_cache = UsdGeom.XformCache(time)
    return xform_cache.GetLocalToWorldTransform(prim)


def get_world_translation(stage: Usd.Stage, prim_path: str, time=Usd.TimeCode.Default()) -> Gf.Vec3d:
    M = get_world_transform(stage, prim_path, time=time)
    t = M.ExtractTranslation()
    return Gf.Vec3d(float(t[0]), float(t[1]), float(t[2]))


def get_world_rotation(stage: Usd.Stage, prim_path: str, time=Usd.TimeCode.Default()) -> Gf.Rotation:
    M = get_world_transform(stage, prim_path, time=time)
    return M.ExtractRotation()


def get_world_bbox_center(stage: Usd.Stage, prim_path: str, time=Usd.TimeCode.Default()) -> Gf.Vec3d:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Invalid prim path: {prim_path}")

    bbox_cache = UsdGeom.BBoxCache(
        time,
        includedPurposes=[UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )

    world_bound = bbox_cache.ComputeWorldBound(prim)
    aligned_box = world_bound.ComputeAlignedBox()

    mn = aligned_box.GetMin()
    mx = aligned_box.GetMax()

    if (mx[0] < mn[0]) or (mx[1] < mn[1]) or (mx[2] < mn[2]):
        return get_world_translation(stage, prim_path, time=time)

    center = (mn + mx) * 0.5
    return Gf.Vec3d(float(center[0]), float(center[1]), float(center[2]))


def basis_from_gf_rotation(rot: Gf.Rotation, forward_axis: str = "+Z"):
    """
    Returns right/up/forward vectors in WORLD from a rotation.

    Expected convention for look_at_rotation_world():
      local +X = right
      local +Y = up
      local +Z = forward
    """
    right_w = normalize_np(gf_to_np(rot.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))))
    up_w = normalize_np(gf_to_np(rot.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0))))
    z_w = normalize_np(gf_to_np(rot.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))))

    if forward_axis == "+Z":
        fwd_w = z_w
    elif forward_axis == "-Z":
        fwd_w = -z_w
    else:
        raise ValueError("forward_axis must be '+Z' or '-Z'")

    # Rebuild orthonormal basis consistently
    right_w = normalize_np(np.cross(fwd_w, up_w))
    up_w = normalize_np(np.cross(right_w, fwd_w))
    fwd_w = normalize_np(fwd_w)

    return right_w, up_w, fwd_w


def compute_frustum_corners_world(
    cam_pos_world: Gf.Vec3d,
    cam_rot_world: Gf.Rotation,
    fov_y_deg: float,
    aspect: float,
    near: float,
    far: float,
    forward_axis: str = "-Z",
):
    cam_pos_w = gf_to_np(cam_pos_world)
    right_w, up_w, fwd_w = basis_from_gf_rotation(cam_rot_world, forward_axis=forward_axis)

    fov_y = math.radians(float(fov_y_deg))

    h_near = 2.0 * math.tan(fov_y * 0.5) * float(near)
    w_near = h_near * float(aspect)
    h_far = 2.0 * math.tan(fov_y * 0.5) * float(far)
    w_far = h_far * float(aspect)

    c_near = cam_pos_w + fwd_w * float(near)
    c_far = cam_pos_w + fwd_w * float(far)

    n_tl = c_near + up_w * (h_near * 0.5) - right_w * (w_near * 0.5)
    n_tr = c_near + up_w * (h_near * 0.5) + right_w * (w_near * 0.5)
    n_br = c_near - up_w * (h_near * 0.5) + right_w * (w_near * 0.5)
    n_bl = c_near - up_w * (h_near * 0.5) - right_w * (w_near * 0.5)

    f_tl = c_far + up_w * (h_far * 0.5) - right_w * (w_far * 0.5)
    f_tr = c_far + up_w * (h_far * 0.5) + right_w * (w_far * 0.5)
    f_br = c_far - up_w * (h_far * 0.5) + right_w * (w_far * 0.5)
    f_bl = c_far - up_w * (h_far * 0.5) - right_w * (w_far * 0.5)

    corners = np.stack([n_tl, n_tr, n_br, n_bl, f_tl, f_tr, f_br, f_bl], axis=0)
    return corners, (right_w, up_w, fwd_w)


def ensure_xform(stage: Usd.Stage, path: str):
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        return UsdGeom.Xform(prim)
    return UsdGeom.Xform.Define(stage, path)


def create_or_update_line_segment(stage: Usd.Stage, prim_path: str, p0: np.ndarray, p1: np.ndarray, width: float = 0.01):
    """
    Draw one line segment as a BasisCurves primitive.
    """
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        curve = UsdGeom.BasisCurves.Define(stage, prim_path)
    else:
        curve = UsdGeom.BasisCurves(prim)

    curve.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
    curve.CreateBasisAttr().Set(UsdGeom.Tokens.bezier)
    curve.CreateWrapAttr().Set(UsdGeom.Tokens.nonperiodic)
    curve.CreateCurveVertexCountsAttr().Set([2])

    pts = [Gf.Vec3f(float(p0[0]), float(p0[1]), float(p0[2])),
           Gf.Vec3f(float(p1[0]), float(p1[1]), float(p1[2]))]
    curve.CreatePointsAttr().Set(pts)
    curve.CreateWidthsAttr().Set([width, width])


def create_or_update_frustum_usd(
    frustum_root_path: str,
    cam_pos_world: Gf.Vec3d,
    cam_rot_world: Gf.Rotation,
    fov_y_deg: float,
    aspect: float,
    near: float,
    far: float,
    forward_axis: str = "-Z",
):
    """
    Creates/updates 12 USD line segments representing the frustum.
    """
    stage = get_stage()
    ensure_xform(stage, frustum_root_path)

    corners, basis = compute_frustum_corners_world(
        cam_pos_world=cam_pos_world,
        cam_rot_world=cam_rot_world,
        fov_y_deg=fov_y_deg,
        aspect=aspect,
        near=near,
        far=far,
        forward_axis=forward_axis,
    )

    n0, n1, n2, n3, f0, f1, f2, f3 = corners

    edges = [
        (n0, n1), (n1, n2), (n2, n3), (n3, n0),
        (f0, f1), (f1, f2), (f2, f3), (f3, f0),
        (n0, f0), (n1, f1), (n2, f2), (n3, f3),
    ]

    for i, (a, b) in enumerate(edges):
        create_or_update_line_segment(stage, f"{frustum_root_path}/edge_{i:02d}", a, b)

    return {
        "corners_world": corners,
        "right_world": basis[0],
        "up_world": basis[1],
        "forward_world": basis[2],
        "root_path": frustum_root_path,
    }


def world_to_camera(points_w: np.ndarray, cam_pos_w: np.ndarray, right_w, up_w, fwd_w) -> np.ndarray:
    R_wc = np.stack([right_w, up_w, fwd_w], axis=0)
    pw = points_w - cam_pos_w.reshape(1, 3)
    return (R_wc @ pw.T).T


def filter_points_in_frustum(
    points_world: np.ndarray,
    cam_pos_world: Gf.Vec3d,
    cam_rot_world: Gf.Rotation,
    cam_euler_world: np.ndarray,
    fov_y_deg: float,
    aspect: float,
    near: float,
    far: float,
    forward_axis: str = "-Z",
):
    cam_pos_w = gf_to_np(cam_pos_world)
    right_w, up_w, fwd_w = basis_from_gf_rotation(cam_rot_world, forward_axis=forward_axis)

    pc = world_to_camera(points_world, cam_pos_w, right_w, up_w, fwd_w)
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]

    fov_y = math.radians(float(fov_y_deg))
    tan_y = math.tan(fov_y * 0.5)
    tan_x = tan_y * float(aspect)

    in_depth = (z >= float(near)) & (z <= float(far))
    in_x = np.abs(x) <= z * tan_x
    in_y = np.abs(y) <= z * tan_y

    euler = cam_rot_world.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
    # euler is a Gf.Vec3d-like (X_angle, Y_angle, Z_angle)
    z_cam = float(euler[2])  # use Z (yaw) for comparison

    # compute orientation-based mask using circular angular difference
    try:
        orient_diff = angular_diff_deg(z_cam, rotations_world)
        orient_mask = orient_diff < 45.0
    except Exception:
        # fallback to conservative false mask
        orient_mask = np.zeros(points_world.shape[0], dtype=bool)

    frustum_mask = in_depth & in_x & in_y

    # final mask: inside frustum OR oriented within 45 degrees of camera Z (yaw)
    mask = frustum_mask | orient_mask

    filtered_points_world = points_world[mask]

    return filtered_points_world, mask, (right_w, up_w, fwd_w)


def show_frustum_between_prims(
    prim_a_path: str,
    prim_b_path: str,
    fov_y_deg: float,
    aspect: float,
    near: float = 0.1,
    far: float = None,
    frustum_root_path: str = "/World/AB_Frustum",
):
    """
    Frustum origin = bbox center of prim A
    Frustum direction = from center of prim A to center of prim B

    This matches the same logic as show_normal_between_meshes().
    """
    stage = get_stage()

    cA = get_world_bbox_center(stage, prim_a_path)
    cB = get_world_bbox_center(stage, prim_b_path)

    forward = normalize_gf(cB - cA)
    if forward.GetLength() < _EPS:
        raise ValueError("The two centers are identical; frustum direction is undefined.")

    dist = (cB - cA).GetLength()
    if far is None:
        far = max(float(near) + 1e-3, float(dist) * 1.25)

    up_w = get_stage_up_vector(stage)

    # This creates a rotation where local +Z points from A to B
    q = look_at_rotation_world(forward, up_w)
    cam_rot = Gf.Rotation(q)

    frustum_info = create_or_update_frustum_usd(
        frustum_root_path=frustum_root_path,
        cam_pos_world=cA,
        cam_rot_world=cam_rot,
        fov_y_deg=fov_y_deg,
        aspect=aspect,
        near=near,
        far=far,
        forward_axis="+Z",   # important: look_at_rotation_world defines local +Z as forward
    )

    return {
        "centerA_world": cA,
        "centerB_world": cB,
        "forward_world": forward,
        "near": float(near),
        "far": float(far),
        **frustum_info,
    }

def filter_points_using_two_prims(
    points_world: np.ndarray,
    prim_a_path: str,
    prim_b_path: str,
    fov_y_deg: float,
    aspect: float,
    near: float = 0.1,
    far: float = None,
    draw_frustum: bool = False,
    frustum_root_path: str = "/World/AB_Frustum",
):
    """
    Filters points using the same pose definition as the arrow:
    - camera/frustum origin = bbox center of prim A
    - camera/frustum forward = centerB - centerA
    """
    stage = get_stage()

    cA = get_world_bbox_center(stage, prim_a_path)
    cB = get_world_bbox_center(stage, prim_b_path)

    forward = normalize_gf(cB - cA)
    if forward.GetLength() < _EPS:
        raise ValueError("The two centers are identical; frustum direction is undefined.")

    dist = (cB - cA).GetLength()
    if far is None:
        far = max(float(near) + 1e-3, float(dist) * 1.25)

    up_w = get_stage_up_vector(stage)
    q = look_at_rotation_world(forward, up_w)
    cam_rot = Gf.Rotation(q)

    filtered_points, mask, basis = filter_points_in_frustum(
        points_world=points_world,
        cam_pos_world=cA,
        cam_rot_world=cam_rot,
        fov_y_deg=fov_y_deg,
        aspect=aspect,
        near=near,
        far=far,
        forward_axis="+Z",   # important
    )

    if draw_frustum:
        create_or_update_frustum_usd(
            frustum_root_path=frustum_root_path,
            cam_pos_world=cA,
            cam_rot_world=cam_rot,
            fov_y_deg=fov_y_deg,
            aspect=aspect,
            near=near,
            far=far,
            forward_axis="+Z",
        )

    return {
        "filtered_points_world": filtered_points,
        "mask": mask,
        "centerA_world": cA,
        "centerB_world": cB,
        "forward_world": forward,
        "right_world": basis[0],
        "up_world": basis[1],
        "near": float(near),
        "far": float(far),
    }


def angular_diff_deg(a, b):
    """
    Return the minimal absolute angular difference in degrees between a and b,
    handling wrap-around at 360 degrees.

    Args:
      a, b: scalar or array-like of angles in degrees. Shapes are broadcastable.

    Returns:
      numpy array (or scalar) of absolute minimal differences in degrees in range [0, 180].
    """
    import numpy as _np
    a_arr = _np.asarray(a, dtype=float)
    b_arr = _np.asarray(b, dtype=float)
    # print(f"angular_diff_deg: a={a_arr}, b={b_arr}")
    # Broadcast subtraction and wrap into [-180, +180)
    diff = abs((a_arr - b_arr + 180.0) % 360.0 - 180.0)
    # print(f"angular_diff_deg: a={a_arr}, b={b_arr}, diff={diff}")
    return diff

def wrap_to_180(angle):
    angle = angle % 360
    if angle <= 180:
        return float(angle)
    else:
        return float(angle - 360)

def filter_cams_in_frustum(
    points_world: np.ndarray,
    rotations_world: np.ndarray,
    cam_pos_world: Gf.Vec3d,
    cam_rot_world: Gf.Rotation,
    cam_euler_world: np.ndarray,
    fov_y_deg: float,
    aspect: float,
    near: float,
    far: float,
    forward_axis: str = "-Z",
):
    cam_pos_w = gf_to_np(cam_pos_world)
    right_w, up_w, fwd_w = basis_from_gf_rotation(cam_rot_world, forward_axis=forward_axis)

    pc = world_to_camera(points_world, cam_pos_w, right_w, up_w, fwd_w)
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]

    fov_y = math.radians(float(fov_y_deg))
    tan_y = math.tan(fov_y * 0.5)
    tan_x = tan_y * float(aspect)

    in_depth = (z >= float(near)) & (z <= float(far))
    in_x = np.abs(x) <= z * tan_x
    in_y = np.abs(y) <= z * tan_y
    euler = cam_euler_world
    # euler = cam_rot_world.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
    # euler is a Gf.Vec3d-like (X_angle, Y_angle, Z_angle)
    z_cam = wrap_to_180(euler[1])  # use Z (yaw) for comparison
    # print(f"Camera Euler Angles: {z_cam}")

    # compute orientation-based mask using circular angular difference
    try:
        orient_diff = angular_diff_deg(z_cam, rotations_world)
        orient_mask = orient_diff > 45.0
    except Exception:
        # fallback to conservative false mask
        orient_mask = np.zeros(points_world.shape[0], dtype=bool)

    frustum_mask = in_depth & in_x & in_y
    # print(f"Frustum Mask: {frustum_mask}")
    # final mask: inside frustum OR oriented within 45 degrees of camera Z (yaw) frustum_mask | 
    mask = orient_mask & frustum_mask

    return points_world[mask], mask, (right_w, up_w, fwd_w)



def filter_points_using_multiple_prim_pairs_intersection(
    points_world: np.ndarray,
    prim_pairs,
    fov_y_deg: float,
    aspect: float,
    near: float = 0.1,
    far: float = None,
    draw_frustums: bool = False,
    frustum_root_base_path: str = "/World/MultiAB_Frustum",
):
    """
    Filters points using the intersection of multiple frustums.

    Each frustum is built using the exact same logic as filter_points_using_two_prims():
      - origin = bbox center of prim A
      - forward = centerB - centerA
      - rotation = look_at_rotation_world(forward, up_w)
      - forward_axis = "+Z"

    Args:
        points_world: np.ndarray of shape (N, 3)
        prim_pairs: list of tuples:
            [
                (prim_a_path_0, prim_b_path_0),
                (prim_a_path_1, prim_b_path_1),
                ...
            ]
        fov_y_deg: vertical field of view in degrees
        aspect: aspect ratio
        near: near plane
        far: far plane; if None, each pair computes its own far like the working function
        draw_frustums: if True, draw all frustums
        frustum_root_base_path: base USD path for frustum visualization

    Returns:
        {
            "filtered_points_world": np.ndarray (M, 3),
            "mask": np.ndarray (N,) final intersection mask,
            "per_pair_masks": list of np.ndarray (N,),
            "per_pair_results": list of dicts,
        }
    """
    if points_world.ndim != 2 or points_world.shape[1] != 3:
        raise ValueError("points_world must have shape (N, 3).")

    if len(prim_pairs) == 0:
        raise ValueError("prim_pairs is empty.")

    final_mask = np.zeros(points_world.shape[0], dtype=bool)
    per_pair_masks = []
    per_pair_results = []

    for i, (prim_a_path, prim_b_path) in enumerate(prim_pairs):
        frustum_path = f"{frustum_root_base_path}/frustum_{i:03d}"

        result = filter_points_using_two_prims(
            points_world=points_world,
            prim_a_path=prim_a_path,
            prim_b_path=prim_b_path,
            fov_y_deg=fov_y_deg,
            aspect=aspect,
            near=near,
            far=far,
            draw_frustum=draw_frustums,
            frustum_root_path=frustum_path,
        )

        mask_i = result["mask"]
        
        final_mask |= mask_i

        per_pair_masks.append(mask_i)
        per_pair_results.append(result)

    filtered_points_world = points_world[final_mask]

    return {
        "filtered_points_world": filtered_points_world,
        "mask": final_mask,
        "per_pair_masks": per_pair_masks,
        "per_pair_results": per_pair_results,
    }


def filter_points_using_prim(
    points_world: np.ndarray,
    prim_a_path: str,
    fov_y_deg: float,
    aspect: float,
    near: float = 0.1,
    far: float = None,
    draw_frustum: bool = False,
    frustum_root_path: str = "/World/AB_Frustum",
):
    """
    Filters points using the same pose definition as the arrow:
    - camera/frustum origin = bbox center of prim A
    - camera/frustum forward = centerB - centerA
    """
    stage = get_stage()

    cA = get_world_bbox_center(stage, prim_a_path)

    

    # cB = get_world_bbox_center(stage, prim_b_path)

    # forward = normalize_gf(cB - cA)
    # if forward.GetLength() < _EPS:
    #     raise ValueError("The two centers are identical; frustum direction is undefined.")

    dist = 0.5
    if far is None:
        far = max(float(near) + 1e-3, float(dist) * 1.25)

    up_w = get_stage_up_vector(stage)
    # q = look_at_rotation_world(forward, up_w)
    cam_rot = Gf.Rotation(get_prim_world_quat(prim_a_path))
    cam_euler = get_prim_world_euler(prim_a_path)

    filtered_points, mask, basis = filter_points_in_frustum(
        points_world=points_world,
        cam_pos_world=cA,
        cam_rot_world=cam_rot,
        cam_euler_world=cam_euler,
        fov_y_deg=fov_y_deg,
        aspect=aspect,
        near=near,
        far=far,
        forward_axis="+Z",   # important
    )

    if draw_frustum:
        create_or_update_frustum_usd(
            frustum_root_path=frustum_root_path,
            cam_pos_world=cA,
            cam_rot_world=cam_rot,
            fov_y_deg=fov_y_deg,
            aspect=aspect,
            near=near,
            far=far,
            forward_axis="+Z",
        )

    return {
        "filtered_points_world": filtered_points,
        "mask": mask,
        "centerA_world": cA,
        "right_world": basis[0],
        "up_world": basis[1],
        "near": float(near),
        "far": float(far),
    }



import numpy as np


def filter_points_using_multiple_prims_intersection(
    points_world: np.ndarray,
    prims,
    fov_y_deg: float,
    aspect: float,
    near: float = 0.1,
    far: float = None,
    draw_frustums: bool = False,
    frustum_root_base_path: str = "/World/MultiAB_Frustum",
):
    """
    Filters points using the intersection of multiple frustums.

    Each frustum is built using the exact same logic as filter_points_using_two_prims():
      - origin = bbox center of prim A
      - forward = centerB - centerA
      - rotation = look_at_rotation_world(forward, up_w)
      - forward_axis = "+Z"

    Args:
        points_world: np.ndarray of shape (N, 3)
        prim_pairs: list of tuples:
            [
                (prim_a_path_0, prim_b_path_0),
                (prim_a_path_1, prim_b_path_1),
                ...
            ]
        fov_y_deg: vertical field of view in degrees
        aspect: aspect ratio
        near: near plane
        far: far plane; if None, each pair computes its own far like the working function
        draw_frustums: if True, draw all frustums
        frustum_root_base_path: base USD path for frustum visualization

    Returns:
        {
            "filtered_points_world": np.ndarray (M, 3),
            "mask": np.ndarray (N,) final intersection mask,
            "per_pair_masks": list of np.ndarray (N,),
            "per_pair_results": list of dicts,
        }
    """
    if points_world.ndim != 2 or points_world.shape[1] != 3:
        raise ValueError("points_world must have shape (N, 3).")

    if len(prims) == 0:
        raise ValueError("prims is empty.")

    final_mask = np.zeros(points_world.shape[0], dtype=bool)
    per_pair_masks = []
    per_pair_results = []

    for i, prim_a_path in enumerate(prims):
        frustum_path = f"{frustum_root_base_path}/frustum_{i:03d}"

        result = filter_points_using_prim(
            points_world=points_world,
            prim_a_path=prim_a_path,
            fov_y_deg=fov_y_deg,
            aspect=aspect,
            near=near,
            far=far,
            draw_frustum=draw_frustums,
            frustum_root_path=frustum_path,
        )

        mask_i = result["mask"]
        
        final_mask |= mask_i

        per_pair_masks.append(mask_i)
        per_pair_results.append(result)

    filtered_points_world = points_world[final_mask]

    return {
        "filtered_points_world": filtered_points_world,
        "mask": final_mask,
        "per_pair_masks": per_pair_masks,
        "per_pair_results": per_pair_results,
    }

def get_prim_world_rotation(prim_path: str, time=Usd.TimeCode.Default()) -> Gf.Rotation:
    """
    Return the world-space Gf.Rotation for the prim at prim_path.
    Raises RuntimeError if no stage is open or ValueError if the prim path is invalid.
    """
    stage = get_stage()
    return get_world_rotation(stage, prim_path, time=time)

def get_prim_euler_rotation(prim_path: str, time=Usd.TimeCode.Default()) -> Gf.Vec3d:
    """
    Return the world-space Euler angles (in degrees) for the prim at prim_path.
    The Euler angles are returned as a Gf.Vec3d where:
      x = rotation around local X axis (roll)
      y = rotation around local Y axis (pitch)
      z = rotation around local Z axis (yaw)
    The angles are in degrees and follow the XYZ convention.
    """
    rot = get_prim_world_rotation(prim_path, time=time)
    euler = rot.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
    return float(euler[2])

def get_prim_world_quat(prim_path: str, time=Usd.TimeCode.Default()) -> Gf.Quatd:
    """
    Return the world-space quaternion (Gf.Quatd) for the prim at prim_path,
    but force the X Euler angle to 90 degrees before converting back to a quaternion.
    This keeps the output type the same (Gf.Quatd) while applying the requested X rotation tweak.
    """
    rot = get_prim_world_rotation(prim_path, time=time)
    try:
        # Decompose rotation into Euler angles (X, Y, Z) in degrees using principal axes
        euler = rot.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
        # Force X (roll) to 90 degrees, keep Y and Z from original rotation
        x_deg = -90.0
        y_deg = float(euler[1])
        z_deg = float(euler[2])

        # Rebuild rotation with same axis order used in Decompose: X, then Y, then Z
        rot_x = Gf.Rotation(Gf.Vec3d(1, 0, 0), x_deg)
        rot_y = Gf.Rotation(Gf.Vec3d(0, 1, 0), y_deg)
        rot_z = Gf.Rotation(Gf.Vec3d(0, 0, 1), z_deg)

        new_rot = rot_x * rot_y * rot_z
        q = new_rot.GetQuat().GetNormalized()
    except Exception:
        # Fallback: return original quaternion if decomposition/rebuild fails
        q = rot.GetQuat().GetNormalized()

    return q
    
def get_prim_world_euler(prim_path: str, time=Usd.TimeCode.Default()):
    """
    Return the world-space quaternion (Gf.Quatd) for the prim at prim_path,
    but force the X Euler angle to 90 degrees before converting back to a quaternion.
    This keeps the output type the same (Gf.Quatd) while applying the requested X rotation tweak.
    """
    rot = get_prim_world_rotation(prim_path, time=time)
    try:
        # Decompose rotation into Euler angles (X, Y, Z) in degrees using principal axes
        euler = rot.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
        # Force X (roll) to 90 degrees, keep Y and Z from original rotation
        x_deg = -90.0
        y_deg = float(euler[1])
        z_deg = float(euler[2])

        # Rebuild rotation with same axis order used in Decompose: X, then Y, then Z
        rot_x = Gf.Rotation(Gf.Vec3d(1, 0, 0), x_deg)
        rot_y = Gf.Rotation(Gf.Vec3d(0, 1, 0), y_deg)
        rot_z = Gf.Rotation(Gf.Vec3d(0, 0, 1), z_deg)

        new_rot = rot_x * rot_y * rot_z
        q = new_rot.GetQuat().GetNormalized()
    except Exception:
        # Fallback: return original quaternion if decomposition/rebuild fails
        q = rot.GetQuat().GetNormalized()

    return q, [x_deg, y_deg, z_deg]


def get_prim_local_rotation(prim_path: str, time=Usd.TimeCode.Default()) -> Gf.Rotation:
    """
    Return the local (prim-level) rotation extracted from the prim's local transform.
    If the prim has no local transform, returns identity rotation.
    """
    stage = get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Invalid prim path: {prim_path}")

    xform_cache = UsdGeom.XformCache(time)
    local_to_world = xform_cache.GetLocalToWorldTransform(prim)
    # ExtractRotation returns a Gf.Rotation based on the matrix
    return local_to_world.ExtractRotation()

# def filter_cams_in_frustum(
#     points_world: np.ndarray,
#     rotations_world: np.ndarray,
#     cam_pos_world: Gf.Vec3d,
#     cam_rot_world: Gf.Rotation,
#     fov_y_deg: float,
#     aspect: float,
#     near: float,
#     far: float,
#     forward_axis: str = "-Z",
# ):
#     """
#     Filter points by camera frustum and additionally mark points whose local Z axis
#     (from rotations_world) is aligned with the camera forward direction (within 45 deg).

#     Returns (filtered_points_world, mask, (right_w, up_w, fwd_w))
#     """
#     cam_pos_w = gf_to_np(cam_pos_world)
#     right_w, up_w, fwd_w = basis_from_gf_rotation(cam_rot_world, forward_axis=forward_axis)
#     euler2 = rotation_to_euler(cam_rot_world)

#     pc = world_to_camera(points_world, cam_pos_w, right_w, up_w, fwd_w)
#     x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]

#     fov_y = math.radians(float(fov_y_deg))
#     tan_y = math.tan(fov_y * 0.5)
#     tan_x = tan_y * float(aspect)

#     in_depth = (z >= float(near)) & (z <= float(far))
#     in_x = np.abs(x) <= z * tan_x
#     in_y = np.abs(y) <= z * tan_y

#     euler = cam_rot_world.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
#     # euler is a Gf.Vec3d-like (X_angle, Y_angle, Z_angle)
#     z_cam = float(euler[2])  # use Z (yaw) for comparison

#     # compute orientation-based mask using circular angular difference
#     try:
#         orient_diff = angular_diff_deg(z_cam, rotations_world)
#         orient_mask = orient_diff < 45.0
#     except Exception:
#         # fallback to conservative false mask
#         orient_mask = np.zeros(points_world.shape[0], dtype=bool)

#     frustum_mask = in_depth & in_x & in_y

#     # final mask: inside frustum OR oriented within 45 degrees of camera Z (yaw)
#     mask = frustum_mask | orient_mask

#     return points_world[mask], mask, (right_w, up_w, fwd_w)



def filter_cameras_using_multiple_prims_intersection(
    gauge_prims,
    cameras: list,
    fov_y_deg: float,
    aspect: float,
    stage = None,
    near: float = 0.1,
    far: float = None,
    draw_frustums: bool = False,
    frustum_root_base_path: str = "/World/MultiAB_Frustum",
):
    """
    Filters points using the intersection of multiple frustums.

    Each frustum is built using the exact same logic as filter_points_using_two_prims():
      - origin = bbox center of prim A
      - forward = centerB - centerA
      - rotation = look_at_rotation_world(forward, up_w)
      - forward_axis = "+Z"

    Args:
        points_world: np.ndarray of shape (N, 3)
        gauge_prims: list of prims representing the gauge targets
        cameras: list of camera dictionaries with 'position' and 'rotation' keys
        fov_y_deg: vertical field of view in degrees
        aspect: aspect ratio
        near: near plane
        far: far plane; if None, each pair computes its own far like the working function
        draw_frustums: if True, draw all frustums
        frustum_root_base_path: base USD path for frustum visualization

    Returns:
        {
            ]
        fov_y_deg: vertical field of view in degrees
        aspect: aspect ratio
        near: near plane
        far: far plane; if None, each pair computes its own far like the working function
        draw_frustums: if True, draw all frustums
        frustum_root_base_path: base USD path for frustum visualization

    Returns:
        {
            "filtered_points_world": np.ndarray (M, 3),
            "mask": np.ndarray (N,) final intersection mask,
            "per_pair_masks": list of np.ndarray (N,),
            "per_pair_results": list of dicts,
        }
    """

    if len(gauge_prims) == 0:
        raise ValueError("prims is empty.")

    # final_mask = np.zeros(points_world.shape[0], dtype=bool)
    per_pair_masks = []
    per_pair_results = []
    gauge_centers = []  
    gauge_rotations = []

    for p in gauge_prims:
        prim = p if hasattr(p, "IsValid") else stage.GetPrimAtPath(str(p))
        if prim and prim.IsValid():
            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            bbox = bbox_cache.ComputeWorldBound(prim)
            center = bbox.ComputeCentroid()
            gauge_centers.append(center)
            gauge_rot = get_prim_euler_rotation(p)
            gauge_rotations.append(gauge_rot)

    filtered_cams = []

    for i, cam in enumerate(cameras):
        frustum_path = f"{frustum_root_base_path}/frustum_{i:03d}"

        filtered_points, mask, basis = filter_cams_in_frustum(
        points_world=np.array(gauge_centers),
        rotations_world=np.array(gauge_rotations),
        cam_pos_world=cam.get("position"),
        cam_rot_world=cam.get("rotation"),
        cam_euler_world=cam.get("euler"),
        fov_y_deg=fov_y_deg,
        aspect=aspect,
        near=near,
        far=far,
        forward_axis="+Z",   # important
        )

        cam["mask"] = mask

        if sum(mask) > 0:
            filtered_cams.append(cam)

    

    return filtered_cams



# def filter_cameras_facing_gauges(candidate_cameras, gauge_prims, max_angle_deg=45.0):
#     """
#     Filter out candidate cameras that are looking away from all provided gauge prims.

#     Args:
#         candidate_cameras: list of dicts with keys 'position' (Gf.Vec3d) and 'rotation' (Gf.Rotation or similar)
#         gauge_prims: iterable of Usd.Prim or prim-path strings for the gauge targets
#         max_angle_deg: maximum allowed angle (degrees) between camera forward and direction-to-gauge
#                        for the camera to be considered "facing" the gauge.

#     Returns:
#         filtered_cameras: list of candidate_cameras that face at least one gauge within max_angle_deg.
#         mask: numpy boolean array of same length as candidate_cameras (True = kept).
#         per_camera_best_angle: list of best (minimum) angle-to-any-gauge for each input camera (degrees).
#     """
#     import math
#     import numpy as _np
#     from pxr import UsdGeom, Gf
#     import omni.usd

#     if len(candidate_cameras) == 0:
#         return [], _np.zeros(0, dtype=bool), []

#     stage = omni.usd.get_context().get_stage()
#     # resolve gauge prims to Usd.Prim and compute centers
#     gauge_centers = []
#     for p in gauge_prims:
#         prim = p if hasattr(p, "IsValid") else stage.GetPrimAtPath(str(p))
#         if prim and prim.IsValid():
#             bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
#             bbox = bbox_cache.ComputeWorldBound(prim)
#             center = bbox.ComputeCentroid()
#             gauge_centers.append(center)
#     if len(gauge_centers) == 0:
#         # nothing to compare against -> return empty
#         mask = _np.zeros(len(candidate_cameras), dtype=bool)
#         return [], mask, [float("nan")] * len(candidate_cameras)

#     def angle_deg_between(a: Gf.Vec3d, b: Gf.Vec3d) -> float:
#         a_n = Gf.Vec3d(a)
#         b_n = Gf.Vec3d(b)
#         la = a_n.GetLength()
#         lb = b_n.GetLength()
#         if la == 0 or lb == 0:
#             return 180.0
#         a_n.Normalize(); b_n.Normalize()
#         d = max(min(Gf.Dot(a_n, b_n), 1.0), -1.0)
#         return math.degrees(math.acos(d))

#     local_forward = Gf.Vec3d(0, 0, -1)  # camera-local forward used elsewhere in code
#     keep_mask = _np.zeros(len(candidate_cameras), dtype=bool)
#     best_angles = []

#     for i, cam in enumerate(candidate_cameras):
#         cam_pos = cam.get("position")
#         cam_rot = cam.get("rotation")
#         # robustly obtain camera forward direction (world)
#         cam_forward = None
#         try:
#             cam_forward = cam_rot.TransformDir(local_forward)
#         except Exception:
#             try:
#                 quat = cam_rot.GetQuat()
#                 cam_forward = Gf.Rotation(quat).TransformDir(local_forward)
#             except Exception:
#                 # fallback default forward
#                 cam_forward = Gf.Vec3d(0, 0, -1)

#         # compute best (minimum) angle to any gauge center
#         angles = []
#         for center in gauge_centers:
#             dir_to_gauge = Gf.Vec3d(center - cam_pos)
#             a = angle_deg_between(cam_forward, dir_to_gauge)
#             angles.append(a)
#         best = min(angles) if angles else 180.0
#         best_angles.append(best)
#         if best >= float(max_angle_deg):
#             keep_mask[i] = True

#     filtered = [c for i, c in enumerate(candidate_cameras) if keep_mask[i]]
#     return filtered, keep_mask, best_angles

# def filter_cameras_facing_gauges(
#     candidate_cameras,
#     gauge_prims,
#     max_angle_deg=45.0,
#     gauge_fov_y_deg: float = 60.0,
#     gauge_aspect: float = 16.0 / 9.0,
#     gauge_near: float = 0.1,
#     gauge_far: float = None,
# ):
#     """
#     Filter candidate cameras by testing whether they are aligned with (or lie inside)
#     any gauge frustum. Uses each gauge prim's frustum (origin = gauge bbox center,
#     orientation = prim rotation via get_prim_world_quat) instead of just the gauge center.

#     Criteria (per gauge):
#       - angle between candidate camera forward and gauge forward <= max_angle_deg OR
#       - candidate camera position lies inside gauge frustum volume (within fov/near/far)

#     Args:
#         candidate_cameras: list of dicts with keys 'position' (Gf.Vec3d) and 'rotation' (Gf.Rotation/quat-like)
#         gauge_prims: iterable of Usd prims or prim-path strings
#         max_angle_deg: allowed angle (degrees) between camera forward and gauge forward
#         gauge_fov_y_deg, gauge_aspect, gauge_near, gauge_far: frustum params used for gauge frustums

#     Returns:
#         filtered_cameras: list of cameras that pass for at least one gauge
#         mask: boolean numpy array same length as candidate_cameras (True = keep)
#         per_camera_best_angle: list of best (minimum) angle-to-any-gauge for each camera (degrees)
#     """
#     import math
#     import numpy as _np
#     import omni.usd
#     from pxr import Gf, UsdGeom
#     # reuse helper frustum functions from prim_frustum module if available
#     try:
#         import prim_frustum as pf
#     except Exception:
#         pf = None

#     if len(candidate_cameras) == 0:
#         return [], _np.zeros(0, dtype=bool), []

#     stage = omni.usd.get_context().get_stage()

#     # Resolve gauges and build frustum descriptions (origin, rotation, basis)
#     gauges = []
#     for p in gauge_prims:
#         prim = p if hasattr(p, "IsValid") else stage.GetPrimAtPath(str(p))
#         if not prim or not prim.IsValid():
#             continue
#         # origin = bbox center
#         try:
#             if pf is not None:
#                 c = pf.get_world_bbox_center(stage, str(prim.GetPath()))
#             else:
#                 bbox_cache = UsdGeom.BBoxCache(UsdGeom.Tokens.default_, [UsdGeom.Tokens.default_])
#                 bbox = bbox_cache.ComputeWorldBound(prim)
#                 c = bbox.ComputeCentroid()
#         except Exception:
#             # fallback to prim translation
#             try:
#                 xform_cache = UsdGeom.XformCache()
#                 M = xform_cache.GetLocalToWorldTransform(prim)
#                 t = M.ExtractTranslation()
#                 c = Gf.Vec3d(float(t[0]), float(t[1]), float(t[2]))
#             except Exception:
#                 continue

#         # rotation: use prim_frustum helper if available (it applies your X=90 tweak)
#         try:
#             if pf is not None:
#                 quat = pf.get_prim_world_quat(str(prim.GetPath()))
#                 rot = Gf.Rotation(quat)
#             else:
#                 # Try direct world rotation
#                 M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
#                 rot = M.ExtractRotation()
#         except Exception:
#             # final fallback: identity rotation
#             rot = Gf.Rotation(Gf.Quatd(1.0, Gf.Vec3d(0.0, 0.0, 0.0)))

#         # compute basis (right, up, forward) in world using pf.basis_from_gf_rotation if available
#         try:
#             if pf is not None:
#                 r_w, u_w, f_w = pf.basis_from_gf_rotation(rot, forward_axis="+Z")
#             else:
#                 # default: local +Z is forward
#                 r_w = _np.array([rot.TransformDir(Gf.Vec3d(1, 0, 0))[0],
#                                  rot.TransformDir(Gf.Vec3d(1, 0, 0))[1],
#                                  rot.TransformDir(Gf.Vec3d(1, 0, 0))[2]], dtype=float)
#                 u_w = _np.array([rot.TransformDir(Gf.Vec3d(0, 1, 0))[0],
#                                  rot.TransformDir(Gf.Vec3d(0, 1, 0))[1],
#                                  rot.TransformDir(Gf.Vec3d(0, 1, 0))[2]], dtype=float)
#                 f_w = _np.array([rot.TransformDir(Gf.Vec3d(0, 0, 1))[0],
#                                  rot.TransformDir(Gf.Vec3d(0, 0, 1))[1],
#                                  rot.TransformDir(Gf.Vec3d(0, 0, 1))[2]], dtype=float)
#         except Exception:
#             # fallback simple transformdir extraction
#             fwd_g = rot.TransformDir(Gf.Vec3d(0, 0, 1))
#             r_w = _np.array([rot.TransformDir(Gf.Vec3d(1, 0, 0))[0],
#                              rot.TransformDir(Gf.Vec3d(1, 0, 0))[1],
#                              rot.TransformDir(Gf.Vec3d(1, 0, 0))[2]], dtype=float)
#             u_w = _np.array([rot.TransformDir(Gf.Vec3d(0, 1, 0))[0],
#                              rot.TransformDir(Gf.Vec3d(0, 1, 0))[1],
#                              rot.TransformDir(Gf.Vec3d(0, 1, 0))[2]], dtype=float)
#             f_w = _np.array([fwd_g[0], fwd_g[1], fwd_g[2]], dtype=float)

#         # ensure far value
#         if gauge_far is None:
#             # choose reasonable far if not provided
#             gauge_far_val = 5.0
#         else:
#             gauge_far_val = float(gauge_far)

#         gauges.append({
#             "prim": prim,
#             "center": c,
#             "rotation": rot,
#             "right_w": r_w,
#             "up_w": u_w,
#             "fwd_w": f_w,
#             "fov_y_deg": float(gauge_fov_y_deg),
#             "aspect": float(gauge_aspect),
#             "near": float(gauge_near),
#             "far": gauge_far_val,
#         })

#     if len(gauges) == 0:
#         mask = _np.zeros(len(candidate_cameras), dtype=bool)
#         return [], mask, [float("nan")] * len(candidate_cameras)

#     def angle_deg_between_vecs(a_np, b_np):
#         na = a_np / (_np.linalg.norm(a_np) + 1e-12)
#         nb = b_np / (_np.linalg.norm(b_np) + 1e-12)
#         d = max(min(float(_np.dot(na, nb)), 1.0), -1.0)
#         return math.degrees(math.acos(d))

#     local_forward = Gf.Vec3d(0, 0, -1)  # camera-local forward used elsewhere
#     keep_mask = _np.zeros(len(candidate_cameras), dtype=bool)
#     best_angles = []

#     for i, cam in enumerate(candidate_cameras):
#         cam_pos = cam.get("position")
#         cam_rot = cam.get("rotation")
#         # robustly obtain camera forward direction (world) as numpy
#         cam_forward_gf = None
#         try:
#             cam_forward_gf = cam_rot.TransformDir(local_forward)
#             cam_forward_np = _np.array([float(cam_forward_gf[0]), float(cam_forward_gf[1]), float(cam_forward_gf[2])], dtype=float)
#         except Exception:
#             try:
#                 quat = cam_rot.GetQuat()
#                 rotc = Gf.Rotation(quat)
#                 cam_forward_gf = rotc.TransformDir(local_forward)
#                 cam_forward_np = _np.array([float(cam_forward_gf[0]), float(cam_forward_gf[1]), float(cam_forward_gf[2])], dtype=float)
#             except Exception:
#                 cam_forward_np = _np.array([0.0, 0.0, -1.0], dtype=float)

#         # candidate position as numpy
#         try:
#             cam_pos_np = _np.array([float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])], dtype=float)
#         except Exception:
#             cam_pos_np = _np.array([0.0, 0.0, 0.0], dtype=float)

#         angles_to_gauges = []
#         passed = False
#         for g in gauges:
#             # gauge forward as numpy
#             fwd_g_np = _np.array(g["fwd_w"], dtype=float)

#             # angle between candidate camera forward and gauge forward
#             ang = angle_deg_between_vecs(cam_forward_np, fwd_g_np)
#             angles_to_gauges.append(ang)

#             # check if candidate camera position lies inside gauge frustum volume
#             # use prim_frustum.filter_points_in_frustum if available, otherwise manual check
#             inside = False
#             try:
#                 if pf is not None:
#                     pts = _np.atleast_2d(cam_pos_np)
#                     _, mask, _basis = pf.filter_points_in_frustum(
#                         points_world=pts,
#                         cam_pos_world=g["center"],
#                         cam_rot_world=g["rotation"],
#                         fov_y_deg=g["fov_y_deg"],
#                         aspect=g["aspect"],
#                         near=g["near"],
#                         far=g["far"],
#                         forward_axis="+Z",
#                     )
#                     inside = bool(mask[0]) if mask.size > 0 else False
#                 else:
#                     # manual test: project point into gauge camera space
#                     # build basis (right, up, fwd) arrays
#                     rw = _np.array(g["right_w"], dtype=float)
#                     uw = _np.array(g["up_w"], dtype=float)
#                     fw = _np.array(g["fwd_w"], dtype=float)
#                     R_wc = _np.stack([rw, uw, fw], axis=0)
#                     pw = cam_pos_np - _np.array([float(g["center"][0]), float(g["center"][1]), float(g["center"][2])], dtype=float)
#                     pc = (R_wc @ pw.reshape(3, 1)).reshape(3,)
#                     x, y, z = pc[0], pc[1], pc[2]
#                     if z >= g["near"] - 1e-6 and z <= g["far"] + 1e-6:
#                         tan_y = math.tan(math.radians(g["fov_y_deg"]) * 0.5)
#                         tan_x = tan_y * g["aspect"]
#                         if abs(x) <= z * tan_x + 1e-9 and abs(y) <= z * tan_y + 1e-9:
#                             inside = True
#             except Exception:
#                 inside = False

#             # Accept if either alignment or inside frustum
#             if ang <= float(max_angle_deg) or inside:
#                 passed = True
#                 # no need to check other gauges for this camera
#                 break

#         best_angle = min(angles_to_gauges) if angles_to_gauges else 180.0
#         best_angles.append(best_angle)
#         if passed:
#             keep_mask[i] = True

#     filtered = [c for i, c in enumerate(candidate_cameras) if keep_mask[i]]
#     return filtered, keep_mask, best_angles
def rotation_to_euler(cam_rot_world: Gf.Rotation, degrees: bool = True) -> np.ndarray:
    """
    Convert a Gf.Rotation to Euler angles (X, Y, Z) using the principal axes (X then Y then Z).
    Returns a numpy array [x, y, z] in degrees by default. If degrees=False returns radians.
    """
    # Decompose returns a Gf.Vec3d of angles in degrees for the provided axis order
    euler = cam_rot_world.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
    arr_deg = np.array([float(euler[0]), float(euler[1]), float(euler[2])], dtype=float)
    if degrees:
        return arr_deg
    return np.deg2rad(arr_deg)