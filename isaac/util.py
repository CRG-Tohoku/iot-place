import os
import carb
import omni
from omni.usd import get_context
# from isaacsim.sensors.camera import Camera
# from isaacsim.simulation_app import SimulationApp
# from isaacsim.core.utils.stage import is_stage_loading
from omni.isaac.core.utils.prims import create_prim
from omni.isaac.core.utils.stage import is_stage_loading
from pxr import Gf, UsdGeom
import omni.replicator.core as rep
from omni.isaac.sensor import Camera
import numpy as np
from omni.isaac.core.objects import DynamicCuboid
from omni.isaac.sensor import Camera
from omni.isaac.core import World
import omni.isaac.core.utils.numpy.rotations as rot_utils
import omni.replicator.core as rep
import numpy as np
import random
from pxr import Gf, Usd, UsdGeom, UsdShade
from PIL import Image
import math
from scipy.spatial.transform import Rotation as R
from pxr import Gf

from pxr import Usd, UsdGeom, UsdShade, UsdLux, Sdf, Gf, Tf
import math
from pxr import Gf, UsdGeom
import pandas as pd



# _AXIS_ROT = {"X": rot_x, "Y": rot_y, "Z": rot_z}

# def euler_to_rotmat(euler: np.ndarray, order: str = "ZYX", degrees: bool = True) -> np.ndarray:
#     """
#     euler = [roll, pitch, yaw] if you interpret them that way; but what matters is ORDER.
#     This applies rotations in the given order about the CURRENT frame (intrinsic) when you do R = R @ R_axis.
#     Many systems use intrinsic ZYX (yaw-pitch-roll).
#     """
#     a = euler.astype(np.float64).copy()
#     if degrees:
#         a = np.deg2rad(a)
#     R = np.eye(3, dtype=np.float64)
#     # Interpret euler components as angles for X,Y,Z respectively (roll,pitch,yaw)
#     # Map: X->a[0], Y->a[1], Z->a[2]
#     angle_map = {"X": a[0], "Y": a[1], "Z": a[2]}
#     for ax in order:
#         R = R @ _AXIS_ROT[ax](angle_map[ax])
#     return R

# def camera_basis_from_euler(
#     euler_rpy: np.ndarray,
#     order: str = "ZYX",
#     degrees: bool = True,
#     forward_axis: str = "+Z",
# ):
#     """
#     Returns (right_w, up_w, forward_w) from Euler.
#     Assumes R rotates camera-local axes into world axes (camera->world).
#     """
#     R = euler_to_rotmat(euler_rpy, order=order, degrees=degrees)  # camera->world
#     right_w = normalize(R[:, 0])   # local +X
#     up_w    = normalize(R[:, 1])   # local +Y
#     fwd_w   = normalize(R[:, 2])   # local +Z
#     if forward_axis == "-Z":
#         fwd_w = -fwd_w
#     return right_w, up_w, fwd_w

# def world_to_camera(points_w, cam_pos_w, right_w, up_w, fwd_w):
#     """
#     Camera coords: x=right, y=up, z=forward.
#     """
#     # world->cam rotation has rows as basis vectors
#     R_wc = np.stack([right_w, up_w, fwd_w], axis=0)
#     pw = points_w - cam_pos_w.reshape(1, 3)
#     pc = (R_wc @ pw.T).T
#     return pc

# def filter_points_in_frustum(points_world, cam_pos_w, right_w, up_w, fwd_w, fov_y_rad, aspect, near, far):
#     pc = world_to_camera(points_world, cam_pos_w, right_w, up_w, fwd_w)
#     x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]

#     in_depth = (z >= near) & (z <= far)

#     tan_y = math.tan(fov_y_rad * 0.5)
#     fov_x_rad = 2.0 * math.atan(math.tan(fov_y_rad * 0.5) * aspect)
#     tan_x = math.tan(fov_x_rad * 0.5)

#     in_x = np.abs(x) <= z * tan_x
#     in_y = np.abs(y) <= z * tan_y

#     mask = in_depth & in_x & in_y
#     return points_world[mask], mask

# def frustum_corners_world(cam_pos_w, right_w, up_w, fwd_w, fov_y_rad, aspect, near, far):
#     h_near = 2.0 * math.tan(fov_y_rad * 0.5) * near
#     w_near = h_near * aspect
#     h_far  = 2.0 * math.tan(fov_y_rad * 0.5) * far
#     w_far  = h_far * aspect

#     c_near = cam_pos_w + fwd_w * near
#     c_far  = cam_pos_w + fwd_w * far

#     n_tl = c_near + up_w*(h_near*0.5) - right_w*(w_near*0.5)
#     n_tr = c_near + up_w*(h_near*0.5) + right_w*(w_near*0.5)
#     n_br = c_near - up_w*(h_near*0.5) + right_w*(w_near*0.5)
#     n_bl = c_near - up_w*(h_near*0.5) - right_w*(w_near*0.5)

#     f_tl = c_far + up_w*(h_far*0.5) - right_w*(w_far*0.5)
#     f_tr = c_far + up_w*(h_far*0.5) + right_w*(w_far*0.5)
#     f_br = c_far - up_w*(h_far*0.5) + right_w*(w_far*0.5)
#     f_bl = c_far - up_w*(h_far*0.5) - right_w*(w_far*0.5)

#     return np.stack([n_tl, n_tr, n_br, n_bl, f_tl, f_tr, f_br, f_bl], axis=0)

# def draw_frustum(dd, corners_w, thickness=2.0):
#     def line(a, b):
#         dd.draw_line(a.tolist(), b.tolist(), thickness)

#     n0, n1, n2, n3, f0, f1, f2, f3 = corners_w
#     line(n0, n1); line(n1, n2); line(n2, n3); line(n3, n0)
#     line(f0, f1); line(f1, f2); line(f2, f3); line(f3, f0)
#     line(n0, f0); line(n1, f1); line(n2, f2); line(n3, f3)


# def get_camera_frustum(camera, near=0.1, far=10.0, fov=60, aspect_ratio=16/9, grid_size=10):
# # def generate_frustum_points(camera, near, far, fov, aspect_ratio, grid_size):
#     """
#     Generates a dense grid of points within the frustum volume.
#     """
#     fov_rad = math.radians(fov)
#     camera_xform = UsdGeom.Xformable(camera)
#     camera_transform = camera_xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

#     frustum_points_world = []

#     # Number of planes within the frustum volume
#     num_planes = grid_size + 1  # Adjust as needed for density

#     # Generate points on multiple planes between near and far
#     for k in range(num_planes):
#         plane_fraction = k / (num_planes - 1) if num_planes > 1 else 0
#         plane_distance = near + plane_fraction * (far - near)
#         half_height = plane_distance * math.tan(fov_rad / 2)
#         half_width = half_height * aspect_ratio

#         # Create grid points on this plane
#         for i in range(grid_size + 1):
#             for j in range(grid_size + 1):
#                 u = i / grid_size
#                 v = j / grid_size
#                 x = -half_width + 2 * half_width * u
#                 y = -half_height + 2 * half_height * v
#                 z = -plane_distance  # Negative because the camera looks along -Z

#                 # Point in camera space
#                 point_cam_space = Gf.Vec3d(x, y, z)

#                 # Transform to world space
#                 point_world_space = camera_transform.Transform(point_cam_space)

#                 frustum_points_world.append(point_world_space)

#     return frustum_points_world



# import omni.physx as physx
from omni.physx import get_physx_scene_query_interface


def check_occlusions(camera_position, frustum_points_world):
    """
    Perform raycasting from the camera position to points in the frustum to detect occlusions.
    Returns a list indicating whether each frustum point is occluded.
    """
    from omni.physx import get_physx_scene_query_interface

    occluded = []
    physx_query_interface = get_physx_scene_query_interface()

    for idx, point in enumerate(frustum_points_world):
        direction = point - camera_position
        distance = direction.GetLength()
        if distance == 0:
            occluded.append(False)
            continue
        direction /= distance  # Normalize the direction vector

        origin_tuple = (camera_position[0], camera_position[1], camera_position[2])
        dir_tuple = (direction[0], direction[1], direction[2])

        # Perform the raycast with bothSides=True
        hit = physx_query_interface.raycast_closest(
            origin_tuple,
            dir_tuple,
            distance,
            bothSides=True
        )

        if hit['hit']:
            print(f"Ray {idx}: Hit at distance {hit['distance']} with position {hit['position']}")
            occluded.append(True)
        else:
            print(f"Ray {idx}: No hit")
            occluded.append(False)

    return occlusions







def compute_coverage(occlusions):
    """
    Compute the effective coverage percentage based on occlusions.
    """
    total_rays = len(occlusions)
    visible_rays = occlusions.count(False)
    coverage_percentage = (visible_rays / total_rays) * 100
    return coverage_percentage


def euler_to_quaternion_scipy(roll, pitch, yaw, degrees=True):
    """
    Convert Euler angles (roll, pitch, yaw) to a quaternion using scipy.
    
    Parameters:
        roll, pitch, yaw: The Euler angles.
        degrees: If True, input angles are assumed to be in degrees. If False, angles are in radians.
    
    Returns:
        Gf.Quatf: Quaternion representing the rotation.
    """
    # Create a scipy Rotation object from Euler angles
    rotation = R.from_euler('zyx', [yaw, pitch,roll ], degrees=degrees)
    
    # Convert to quaternion (x, y, z, w) and rearrange for Gf.Quatf(w, x, y, z)
    x, y, z, w = rotation.as_quat()
    return Gf.Quatd(w, x, y, z)


def euler_to_quaternion_scipy2(roll, pitch, yaw, degrees=True):
    """
    Convert Euler angles (roll, pitch, yaw) to a quaternion using scipy.
    
    Parameters:
        roll, pitch, yaw: The Euler angles.
        degrees: If True, input angles are assumed to be in degrees. If False, angles are in radians.
    
    Returns:
        Gf.Quatf: Quaternion representing the rotation.
    """
    # Create a scipy Rotation object from Euler angles
    rotation = R.from_euler('zyx', [yaw, pitch,roll ], degrees=degrees)
    
    # Convert to quaternion (x, y, z, w) and rearrange for Gf.Quatf(w, x, y, z)
    x, y, z, w = rotation.as_quat()
    return np.array([ x, y, z,w])

from pxr import Gf, UsdGeom, Usd, Sdf
import omni.usd
import omni.kit.commands

from pxr import Gf, UsdGeom, UsdShade, Sdf
from pxr import UsdShade, Sdf, Gf

def create_shared_material(stage, material_name, color, opacity):
    """
    Creates a material with the specified color and opacity, or retrieves it if it already exists.

    Parameters:
        stage: The USD stage.
        material_name (str): The name for the material prim.
        color (Gf.Vec3f): The diffuse color of the material.
        opacity (float): The opacity of the material.

    Returns:
        UsdShade.Material: The created or existing material.
    """
    material_path = f"/World/FrustumMarkers/Materials/{material_name}"
    material_prim = stage.GetPrimAtPath(material_path)
    if not material_prim or not material_prim.IsValid():
        # Define the material
        material_prim = stage.DefinePrim(material_path, "Material")
        material = UsdShade.Material(material_prim)

        # Define the shader
        shader_path = material_path + "/Shader"
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")

        # Set shader inputs
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)

        # Create the shader's 'surface' output
        shader_output = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)

        # Connect the material's surface output to the shader's surface output
        material_surface_output = material.CreateSurfaceOutput()
        material_surface_output.ConnectToSource(shader_output)
    else:
        material = UsdShade.Material(material_prim)
    return material

from pxr import UsdGeom

def create_marker_with_material(point_world_space, material, index, voxel_size):
    """
    Creates a cube (voxel) marker at the given point in world space using a shared material.

    Parameters:
        point_world_space (Gf.Vec3d): The world space position of the marker.
        material (UsdShade.Material): The material to apply to the marker.
        index (int): A unique index for naming the marker prim.
        voxel_size (float): The size of the voxel cube.
    """
    stage = omni.usd.get_context().get_stage()
    # Define the path for the cube marker
    marker_path = f"/World/FrustumMarkers/Marker_{index}"
    marker_prim = stage.DefinePrim(marker_path, "Cube")

    # Set the cube's position
    xform = UsdGeom.Xformable(marker_prim)
    xform.AddTranslateOp().Set(point_world_space)

    # Set the cube's scale to match the voxel size
    xform.AddScaleOp().Set(Gf.Vec3f(voxel_size, voxel_size, voxel_size))

    # Bind the shared material to the cube
    UsdShade.MaterialBindingAPI(marker_prim).Bind(material)

import numpy as np
from pxr import Gf, UsdGeom, UsdShade, Sdf

def visualize_frustum_points(frustum_points_world, occlusions, grid_size):
    """
    Creates markers at each frustum point to visualize the coverage.

    Parameters:
        frustum_points_world (list of Gf.Vec3d): The list of frustum points in world space.
        occlusions (list of bool): The occlusion status for each point.
        grid_size (int): The size of the grid used in frustum point generation.
    """
    stage = omni.usd.get_context().get_stage()
    grid_size *= 0.8
    # Calculate voxel size based on the average distance between adjacent points
    if len(frustum_points_world) > 1:
        # Assuming uniform grid, calculate voxel size based on grid spacing
        distances = []
        grid_count = grid_size + 1
        for i in range(len(frustum_points_world) - 1):
            # Skip to next row after reaching the end of a row
            if (i + 1) % grid_count == 0:
                continue
            distance = (frustum_points_world[i] - frustum_points_world[i + 1]).GetLength()
            distances.append(distance)
        voxel_size = sum(distances) / len(distances)
    else:
        voxel_size = 0.05  # Default size if only one point

    # Ensure the parent paths exist
    stage.DefinePrim("/World/FrustumMarkers", "Xform")
    stage.DefinePrim("/World/FrustumMarkers/Materials", "Xform")

    # Create shared materials
    materials = {}
    materials['occluded'] = create_shared_material(stage, "OccludedMaterial", Gf.Vec3f(1.0, 0.0, 0.0), 0.1)
    materials['visible'] = create_shared_material(stage, "VisibleMaterial", Gf.Vec3f(0.0, 1.0, 0.0), 0.1)

    # Create markers for each point
    for index, (point, occluded) in enumerate(zip(frustum_points_world, occlusions)):
        material = materials['occluded'] if occluded else materials['visible']
        create_marker_with_material(point, material, index, voxel_size)

def generate_frustum_rays(camera, near, far, fov, aspect_ratio, grid_size):
    """
    Generates rays from the camera through points on the far plane.
    Returns the camera position and a list of direction vectors.
    """
    import math
    from pxr import Gf, UsdGeom

    fov_rad = math.radians(fov)
    camera_xform = UsdGeom.Xformable(camera)
    camera_transform = camera_xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    camera_position = camera_transform.ExtractTranslation()

    # Calculate dimensions of the far plane
    half_height_far = far * math.tan(fov_rad / 2)
    half_width_far = half_height_far * aspect_ratio

    # Generate grid points on the far plane
    frustum_rays = []

    for i in range(grid_size):
        for j in range(grid_size):
            u = (i + 0.5) / grid_size
            v = (j + 0.5) / grid_size
            x = -half_width_far + 2 * half_width_far * u
            y = -half_height_far + 2 * half_height_far * v
            z = -far  # Negative because camera looks along -Z

            # Point on the far plane in camera space
            point_far_cam_space = Gf.Vec3d(x, y, z)

            # Transform to world space
            point_far_world_space = camera_transform.Transform(point_far_cam_space)

            # Direction from camera to point on far plane
            direction = point_far_world_space - camera_position
            direction.Normalize()

            # Store the ray (direction vector)
            frustum_rays.append(direction)

    return camera_position, frustum_rays

def sample_points_along_ray(camera_position, direction, max_distance, voxel_size):
    """
    Samples points along a ray from the camera position in the given direction,
    at intervals of voxel_size, up to max_distance.
    """
    num_samples = int(max_distance / voxel_size)
    sample_points = []
    for s in range(num_samples):
        distance = (s + 0.5) * voxel_size  # Center the voxel along the ray
        if distance > max_distance:
            break
        point = camera_position + direction * distance
        sample_points.append((point, distance))
    return sample_points


def check_occlusions_and_collect_points(camera_position, frustum_rays, max_distance, voxel_size):
    """
    For each ray, sample points along the ray, check for occlusions,
    and collect points for visualization up to the first occlusion.
    Returns a list of tuples: (point, occluded, voxel_size)
    """
    from omni.physx import get_physx_scene_query_interface
    import carb

    physx_query_interface = get_physx_scene_query_interface()
    collected_points = []

    for idx, direction in enumerate(frustum_rays):
        # Perform raycast along the ray using tuple format (more reliable than Float3)
        origin = (camera_position[0], camera_position[1], camera_position[2])
        direction_tuple = (direction[0], direction[1], direction[2])

        hit_info = physx_query_interface.raycast_closest(
            origin,
            direction_tuple,
            max_distance,
            bothSides=True
        )

        if hit_info['hit']:
            hit_distance = hit_info['distance']
            occlusion_occurred = True
        else:
            hit_distance = max_distance
            occlusion_occurred = False

        # Sample points along the ray up to hit_distance
        sample_points = sample_points_along_ray(camera_position, direction, hit_distance, voxel_size)

        for point, distance in sample_points:
            occluded = False
            collected_points.append((point, occluded, voxel_size))

        # Optionally, add the occlusion point
        if occlusion_occurred:
            occluded_point = camera_position + direction * hit_distance
            collected_points.append((occluded_point, True, voxel_size))

    return collected_points


def visualize_collected_points(collected_points):
    """
    Creates markers at each collected point to visualize the coverage.
    """
    from pxr import UsdGeom, UsdShade, Sdf, Gf
    stage = omni.usd.get_context().get_stage()

    # Ensure the parent paths exist
    stage.DefinePrim("/World/FrustumMarkers", "Xform")
    stage.DefinePrim("/World/FrustumMarkers/Materials", "Xform")

    # Create shared materials
    materials = {}
    materials['unoccluded'] = create_shared_material(stage, "UnoccludedMaterial", Gf.Vec3f(0.0, 1.0, 0.0), 0.5)
    materials['occluded'] = create_shared_material(stage, "OccludedMaterial", Gf.Vec3f(1.0, 0.0, 0.0), 0.5)

    # Create markers for each point
    for index, (point, occluded, voxel_size) in enumerate(collected_points):
        material = materials['occluded'] if occluded else materials['unoccluded']
        create_marker_with_material(point, material, index, voxel_size)

def create_shared_material(stage, material_name, color, opacity):
    """
    Creates or retrieves a material with the specified color and opacity.
    """
    material_path = f"/World/FrustumMarkers/Materials/{material_name}"
    material_prim = stage.GetPrimAtPath(material_path)
    if not material_prim or not material_prim.IsValid():
        material_prim = stage.DefinePrim(material_path, "Material")
        material = UsdShade.Material(material_prim)

        # Define the shader
        shader_path = material_path + "/Shader"
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")

        # Set shader inputs
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color)

        # Create the shader's 'surface' output
        shader_output = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)

        # Connect the material's surface output to the shader's surface output
        material.CreateSurfaceOutput().ConnectToSource(shader_output)
    else:
        material = UsdShade.Material(material_prim)
    return material

def create_marker_with_material(point_world_space, material, index, voxel_size,frustum_root_path="/World/FrustumMarkers"):
    """
    Creates a cube marker at the given point in world space using a shared material.
    """
    stage = omni.usd.get_context().get_stage()
    marker_path = f"{frustum_root_path}/Marker_{index}"
    marker_prim = stage.DefinePrim(marker_path, "Cube")

    # Set the cube's position
    xform = UsdGeom.Xformable(marker_prim)
    xform.AddTranslateOp().Set(point_world_space)

    # Set the cube's scale
    xform.AddScaleOp().Set(Gf.Vec3f(voxel_size, voxel_size, voxel_size))

    # Bind the material to the cube
    UsdShade.MaterialBindingAPI(marker_prim).Bind(material)

def mesh_has_semantic_label(prim, target_label, target_type=None):
    semantic_data_label = None
    semantic_type_label = None

    for attr in prim.GetAttributes():
        attr_name = attr.GetName()
        if 'semanticData' in attr_name:
            semantic_data_label = attr.Get()
        elif 'semanticType' in attr_name:
            semantic_type_label = attr.Get()
    
    # print(prim.GetPath(),semantic_data_label)

    if semantic_data_label == target_label:
        if target_type is None or semantic_type_label == target_type:
            print(f"Match found on prim: {prim.GetPath()}")
            return True

    return False



def compute_surface_area_by_semantic_label(prim_path, target_semantic_label, target_type=None):
    from pxr import Usd, UsdGeom, Gf

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"Prim at path {prim_path} is not valid.")
        return []

    total_surface_area = []

    def compute_surface_area(prim):
        nonlocal total_surface_area

        if prim.IsA(UsdGeom.Mesh):
            # Check if the mesh has the target semantic label
            if not mesh_has_semantic_label(prim, target_semantic_label, target_type):
                return  # Skip this mesh

            # Proceed to compute surface area as before
            
            total_surface_area.append(prim)

            # total_surface_area += surface_area

        # Recursively traverse child prims
        for child in prim.GetChildren():
            compute_surface_area(child)

    compute_surface_area(prim)
    return total_surface_area

# Usage in your main code after performing occlusion checks
# Assuming 'frustum_points_world' and 'occlusions' are defined

def add_ambient_light():
    stage = omni.usd.get_context().get_stage()
    light_path = "/World/FrustumMarkers/AmbientLight"
    light_prim = stage.DefinePrim(light_path, "DomeLight")
    light = UsdLux.DomeLight(light_prim)
    light.CreateIntensityAttr(500)  # Adjust intensity as needed


def compute_meshes_by_semantic_label(prim_path, target_semantic_label, target_type=None):
    from pxr import Usd, UsdGeom, Gf

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"Prim at path {prim_path} is not valid.")
        return []

    total_surface_area = []

    def compute_surface_area(prim):
        nonlocal total_surface_area

        if prim.IsA(UsdGeom.Mesh):
            # Check if the mesh has the target semantic label
            if not mesh_has_semantic_label(prim, target_semantic_label, target_type):
                return  # Skip this mesh

            # Proceed to compute surface area as before
            
            total_surface_area.append(prim)

            # total_surface_area += surface_area

        # Recursively traverse child prims
        for child in prim.GetChildren():
            compute_surface_area(child)

    compute_surface_area(prim)
    return total_surface_area

def create_marker_at_position(marker_name, position, index, stage, radius=0.02, color=None):
    """Create a sphere marker at the given position with optional color.
    
    Args:
        marker_name: Name of the marker group
        position: (x, y, z) tuple or Gf.Vec3d
        index: Unique index for this marker
        stage: USD stage
        radius: Size of the sphere
        color: Optional (r, g, b) tuple where r,g,b in [0,1]
    """
    from pxr import Sdf, UsdShade, Gf, UsdGeom, Usd
    
    position = Gf.Vec3d((position[0], position[1], position[2]))  # Ensure position is a Gf.Vec3d
    marker_path = f"/map/{marker_name}/Marker_{index}"
    
    # Remove if it already exists
    stage.RemovePrim(Sdf.Path(marker_path))
    
    # Create sphere prim
    sphere_prim = stage.DefinePrim(marker_path, "Sphere")
    xform = UsdGeom.Xformable(sphere_prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(position)
    UsdGeom.Sphere(sphere_prim).GetRadiusAttr().Set(radius)
    
    # Apply material with color if specified
    if color is not None:
        # Create unique material path
        mat_path = f"/map/{marker_name}/Material_Marker_{index}"
        mat_prim = stage.DefinePrim(mat_path, "Material")
        material = UsdShade.Material(mat_prim)
        
        # Create shader
        shader_path = f"{mat_path}/Shader"
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")
        
        # Set shader inputs
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(color[0], color[1], color[2]))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(color[0], color[1], color[2]))
        shader.CreateInput("emissiveStrength", Sdf.ValueTypeNames.Float).Set(0.5)
        
        # Connect material output
        # material.CreateSurfaceOutput().ConnectToSource(shader, "surface")
        
        # Bind material to sphere
        binding_api = UsdShade.MaterialBindingAPI.Apply(sphere_prim)
        binding_api.Bind(material)

INTRINSICS_CACHE = {}


def get_camera_intrinsics(camera_prim_path, image_width, image_height):
    """Return (fx, fy) focal lengths in pixels for the camera."""
    from pxr import UsdGeom

    key = (camera_prim_path, image_width, image_height)
    if key in INTRINSICS_CACHE:
        return INTRINSICS_CACHE[key]

    stage = omni.usd.get_context().get_stage()
    camera_prim = stage.GetPrimAtPath(camera_prim_path)
    camera = UsdGeom.Camera(camera_prim)

    focal_length = camera.GetFocalLengthAttr().Get()
    horizontal_aperture = camera.GetHorizontalApertureAttr().Get()
    vertical_aperture = camera.GetVerticalApertureAttr().Get()

    fx = (focal_length / horizontal_aperture) * image_width
    fy = (focal_length / vertical_aperture) * image_height
    INTRINSICS_CACHE[key] = (fx, fy)
    return fx, fy


def compute_visible_surface_area(segmentation_image, depth_image, target_id, fx, fy):
    """Return visible surface area of ``target_id`` in square meters."""
    import numpy as np

    mask = segmentation_image == target_id
    if not np.any(mask):
        return 0.0

    depth_vals = depth_image[mask]
    pixel_areas = (depth_vals ** 2) / (fx * fy)
    return float(np.sum(pixel_areas))

def compute_total_surface_area_by_semantic_label(prim_path, target_semantic_label, target_type=None):
    from pxr import Usd, UsdGeom, Gf

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"Prim at path {prim_path} is not valid.")
        return 0.0

    total_surface_area = 0.0

    def compute_surface_area(prim):
        nonlocal total_surface_area

        if prim.IsA(UsdGeom.Mesh):
            # Check if the mesh has the target semantic label
            if not mesh_has_semantic_label(prim, target_semantic_label, target_type):
                return  # Skip this mesh

            # Proceed to compute surface area as before
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            face_vertex_counts = mesh.GetFaceVertexCountsAttr().Get()
            face_vertex_indices = mesh.GetFaceVertexIndicesAttr().Get()

            surface_area = 0.0
            index_offset = 0

            for count in face_vertex_counts:
                indices = face_vertex_indices[index_offset:index_offset + count]
                vertices = [points[i] for i in indices]

                # Triangulate the face if necessary
                if count >= 3:
                    for i in range(1, count - 1):
                        p0 = vertices[0]
                        p1 = vertices[i]
                        p2 = vertices[i + 1]
                        area = Gf.Cross(p1 - p0, p2 - p0).GetLength() * 0.5
                        surface_area += area
                index_offset += count

            total_surface_area += surface_area

        # Recursively traverse child prims
        for child in prim.GetChildren():
            compute_surface_area(child)

    compute_surface_area(prim)
    return total_surface_area

def collect_attachment_meshes(prim):
    """Recursively collect mesh prims under the given prim."""
    meshes = []
    # print(prim.GetPath())
    if prim.IsA(UsdGeom.Mesh):
        meshes.append(prim)
    for child in prim.GetChildren():
        meshes.extend(collect_attachment_meshes(child))
    return meshes

def get_points_around_prim_surface(prim_path, n_points=10, margin=0.1):
    """
    Sample points on the actual surface of a prim's mesh geometry.

    Delegates to ``sample_points_on_mesh`` for real area-weighted, barycentric
    surface sampling instead of the old synthetic bbox-ring approximation
    (which never read the mesh at all -- it rang points around the flat/thin
    axis of the bounding box, and its radius formula placed those points at
    roughly a third of the true surface radius, so most of the real surface,
    especially its outer region, was never sampled regardless of n_points).

    prim_path: USD prim path, e.g. "/World/MyGauge11/Gauge/Center/mesh_Display"
    n_points: number of points to sample on the surface
    margin: unused, kept only so existing call sites need no changes --
        raycasts already overshoot the target distance to avoid self-clipping
        (is_gauge_readable_ray / compute_ray_visibility's overshoot=0.015),
        so no separate "push the target outside the surface" offset is
        needed once points are sampled directly on the mesh.
    """

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)

    if not prim.IsValid():
        raise ValueError(f"Invalid prim path: {prim_path}")

    mesh_prim = prim
    if not mesh_prim.IsA(UsdGeom.Mesh):
        # The old bbox-based version worked on any prim; preserve that
        # leniency by falling back to the first Mesh descendant. No current
        # call site hits this -- all of them pass a ".../mesh_Display" path.
        mesh_children = collect_attachment_meshes(mesh_prim)
        mesh_prim = mesh_children[0] if mesh_children else None

    points = []
    if mesh_prim is not None:
        try:
            points = sample_points_on_mesh(mesh_prim, n_points)
        except Exception as e:
            carb.log_warn(f"sample_points_on_mesh failed on {prim_path}: {e}")
            points = []

    if not points:
        # Degenerate/malformed mesh (zero total area, missing points attr,
        # or points authored without face topology) or no mesh found --
        # fall back to n_points copies of the prim's bbox centroid so callers
        # always get a fixed-length list and downstream code
        # (compute_visibility_ray's sum(mask)/len(mask)) never divides by
        # zero. No real gauge in GaugeRTF.usd hits this path today.
        bbox_cache = UsdGeom.BBoxCache(
            UsdGeom.GetStageMetersPerUnit(stage),
            ["default", "render", "proxy"]
        )
        aligned_bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
        center = (aligned_bbox.GetMin() + aligned_bbox.GetMax()) * 0.5
        points = [Gf.Vec3d(center) for _ in range(n_points)]

    return points

def sample_points_on_mesh(mesh_prim, num_points):
    mesh = UsdGeom.Mesh(mesh_prim)
    # Get face vertex counts and indices
    face_vertex_counts = mesh.GetFaceVertexCountsAttr().Get()
    face_vertex_indices = mesh.GetFaceVertexIndicesAttr().Get()
    points_attr = mesh.GetPointsAttr()
    if not points_attr:
        return []
    points = points_attr.Get()

    # Get the transform of the mesh to world coordinates
    xform = UsdGeom.Xformable(mesh_prim)
    transform = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    # Calculate areas of faces
    face_areas = []
    index_offset = 0
    for count in face_vertex_counts:
        indices = face_vertex_indices[index_offset:index_offset + count]
        face_points = [points[i] for i in indices]
        if count >= 3:
            # Triangulate the face if necessary and compute area
            area = 0.0
            for i in range(1, count - 1):
                p0 = np.array(face_points[0])
                p1 = np.array(face_points[i])
                p2 = np.array(face_points[i + 1])
                triangle_area = np.linalg.norm(np.cross(p1 - p0, p2 - p0)) * 0.5
                area += triangle_area
            face_areas.append((area, indices))
        index_offset += count

    # Normalize areas to create a probability distribution
    total_area = sum([fa[0] for fa in face_areas])
    if total_area == 0:
        return []
    face_probs = [fa[0] / total_area for fa in face_areas]

    # Sample faces based on area
    sampled_points = []
    for _ in range(num_points):
        face = random.choices(face_areas, weights=face_probs, k=1)[0]
        indices = face[1]
        # Randomly sample a point within the face
        if len(indices) < 3:
            continue
        # Barycentric coordinates
        r1 = random.random()
        r2 = random.random()
        sqrt_r1 = np.sqrt(r1)
        u = 1 - sqrt_r1
        v = sqrt_r1 * (1 - r2)
        w = sqrt_r1 * r2
        p0 = np.array(points[indices[0]])
        p1 = np.array(points[indices[1]])
        p2 = np.array(points[indices[2]])
        point = u * p0 + v * p1 + w * p2
        # Convert numpy float32 to Python float for Gf.Vec3f
        point_tuple = tuple(float(x) for x in point)
        world_point = transform.Transform(Gf.Vec3f(*point_tuple))
        sampled_points.append(world_point)
    return sampled_points



def voxel_grid_sampling(points, voxel_size):
    """Downsample ``points`` using a simple voxel grid approach."""

    if len(points) == 0:
        return []

    points_np = np.array([[p[0], p[1], p[2]] for p in points], dtype=float)
    voxel_indices = np.floor(points_np / voxel_size).astype(int)

    voxel_dict = {}
    for idx, point in zip(voxel_indices, points_np):
        voxel_key = tuple(idx)
        if voxel_key not in voxel_dict:
            voxel_dict[voxel_key] = point

    return [voxel_dict[key] for key in voxel_dict]

def sample_points_on_mesh_with_z_constraint(mesh_prim, num_points, z_min, z_max, voxel_size=0.5):
    """Sample ``num_points`` positions from ``mesh_prim`` constrained by ``z`` height."""

    # Generate a dense set of surface points first
    surface_points = sample_points_on_mesh(mesh_prim, num_points * 5)

    # Filter by the z constraint
    valid_points = [p for p in surface_points if z_min <= p[2] <= z_max]

    if voxel_size != -1:
        valid_points = voxel_grid_sampling(valid_points, voxel_size)

    return valid_points



# Collect candidate positions from all attachment meshes
def get_canditate_positions(attachment_mesh_prims, z_min=21.8, z_max=22.2, voxel_size = 0.5):
    """Return a list of candidate camera locations on the surfaces of ``attachment_mesh_prims``."""

    candidate_positions = []
    for mesh_prim in attachment_mesh_prims:
        sampled_points = sample_points_on_mesh_with_z_constraint(
            mesh_prim,
            num_points=10,
            z_min=z_min,
            z_max=z_max,
            voxel_size=voxel_size,
        )
        candidate_positions.extend(sampled_points)

    print("Cadidate poits", len(candidate_positions))
    return np.array([[p[0], p[1], p[2]] for p in candidate_positions])


def _prim_path_key(mesh):
    """Normalise a target to its prim path string.

    ``target_meshes`` is sometimes a list of path strings (gauge_exp_4) and
    sometimes a list of ``Usd.Prim`` (main_cam_select), while
    ``compute_visibility_ray`` always stores ``Usd.Prim`` in ``visible_targets``.
    Keying both sides on the path string is what makes the lookup line up --
    without it the matrix silently comes out all zeros.
    """
    return str(mesh.GetPath()) if hasattr(mesh, "GetPath") else str(mesh)


def build_visibility_matrix(candidate_cameras, target_meshes, visibility_results):
    """Return a binary visibility matrix for candidate cameras and targets."""
    print(len(candidate_cameras), len(target_meshes), len(visibility_results))
    matrix = np.zeros((len(candidate_cameras), len(target_meshes)), dtype=int)
    mesh_to_index = {_prim_path_key(m): i for i, m in enumerate(target_meshes)}
    for idx, cam in enumerate(candidate_cameras):
        vis = visibility_results[idx]
        for mesh in vis["visible_targets"]:
            j = mesh_to_index.get(_prim_path_key(mesh))
            if j is not None:
                matrix[idx, j] = 1
    return matrix


def build_visibility_quality_matrix(candidate_cameras, target_meshes, visibility_results):
    """Return the fractional visibility matrix (how *much* of each gauge is seen).

    Same shape as :func:`build_visibility_matrix` but float32, filled from
    ``visible_targets_prob`` instead of the binarised ``visible_targets``.  This
    is what the placement optimisation actually needs -- a gauge seen at 5% is
    not equivalent to one seen in full.
    """
    matrix = np.zeros((len(candidate_cameras), len(target_meshes)), dtype=np.float32)
    mesh_to_index = {_prim_path_key(m): i for i, m in enumerate(target_meshes)}
    for idx, cam in enumerate(candidate_cameras):
        vis = visibility_results[idx]
        for mesh, fraction in vis.get("visible_targets_prob", ()):
            j = mesh_to_index.get(_prim_path_key(mesh))
            if j is not None:
                matrix[idx, j] = float(fraction)
    return matrix

# cam_rotations = []
# for i in range (4):
# rotation_q = euler_to_quaternion_scipy(-90 ,closest_angle, 180,degrees=True)
# # print(angle,rotation_q)
#     rotation_quat = Gf.Quatd(rotation_q[0],rotation_q[1],rotation_q[2], rotation_q[3] )
#     cam_rotations.append(rotation_q)

def compute_camera_rotation_y_axis_degree(camera_position, yaw_degrees):
    """Camera looking horizontally along ``yaw_degrees``, measured from world +Y.

    Maps camera-local -Z (forward) to world ``(sin yaw, cos yaw, 0)`` and
    camera-local +Y (up) to world +Z.

    This used to go through ``euler_to_quaternion_scipy2(0, yaw_degrees, 90)``,
    which returns scipy's ``[x, y, z, w]``, and then built
    ``Gf.Quatd(rotation[0], Vec3d(rotation[1], rotation[2], rotation[3]))`` --
    i.e. ``Quatd(x, (y, z, w))`` rather than ``Quatd(w, (x, y, z))``.  The result
    was still unit-norm, so it passed silently, but the forward direction it
    produced was the *same* for every yaw: the 18 orientations sampled per
    candidate point were all secretly the same camera.  Fixing only the component
    order is not enough either -- that yields forward (0, 0, -1), straight down.
    Composing the rotation explicitly is unambiguous.
    """
    yaw = float(yaw_degrees)
    rotation = Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0) * Gf.Rotation(Gf.Vec3d(0, 0, 1), -yaw)
    return rotation, [0, yaw, 90]


def compute_camera_rotation_y_axis(camera_position, target_position):
    # Compute direction vector from camera to target
    direction =  camera_position - target_position
    
    # Project onto XZ plane (set Y to zero)
    direction_proj = Gf.Vec3d(direction[0], 0, direction[2])
    direction_proj.Normalize()
    
    # Compute yaw angle (rotation around Y-axis)
    yaw_angle = math.atan2(direction_proj[0], -direction_proj[2])  # Note: -Z is forward in USD
    
    
    # Convert yaw angle to degrees
    yaw_degrees = math.degrees(yaw_angle)
    # print("Yaw degrees:", yaw_degrees)

    rotation = euler_to_quaternion_scipy2(0, yaw_degrees, 90, degrees=True)
    
    # Create rotation around Y-axis
    # rotation = Gf.Rotation(Gf.Vec3d(0, 1, 0), yaw_degrees)
    quat_d = Gf.Quatd(rotation[0], Gf.Vec3d(rotation[1],rotation[2],rotation[3]))
    return Gf.Rotation(Gf.Vec3d(0, 1, 0), yaw_degrees)
    # return Gf.Rotation(quat_d)

def compute_camera_rotation_y_axis2(camera_position, target_position):
    # Compute direction vector from camera to target
    direction = target_position - camera_position
    
    # Project onto XZ plane (set Y to zero for Y-axis rotation calculation)
    direction_proj = Gf.Vec3d(direction[0], 0, direction[2])
    direction_proj.Normalize()
    
    # Compute yaw angle (rotation around Y-axis)
    yaw_angle = math.atan2(direction_proj[0], -direction_proj[2])  # Note: -Z is forward in USD
    yaw_degrees = math.degrees(yaw_angle)
    
    # Create exact rotations for X and Z axes using quaternions
    x_quat = Gf.Quatd(math.radians(-90), Gf.Vec3d(1, 0, 0))  # Fixed -90 degrees on X-axis
    z_quat = Gf.Quatd(math.radians(-180), Gf.Vec3d(0, 0, 1))  # Fixed -180 degrees on Z-axis
    
    # Create the Y-axis rotation quaternion based on the computed yaw angle
    y_quat = Gf.Quatd(math.radians(yaw_degrees), Gf.Vec3d(0, 1, 0))
    
    # Combine the quaternions: X -> Y -> Z
    combined_quat = x_quat * y_quat * z_quat
    
    # Convert the combined quaternion to a rotation
    final_rotation = Gf.Rotation(combined_quat)
    
    return final_rotation

def compute_camera_rotation(camera_position, target_position):
    # Compute direction vector from camera to target
    direction = target_position - camera_position
    
    # Project direction onto XZ plane for Y-axis rotation calculation
    direction_proj = Gf.Vec3d(direction[0], 0, direction[2])
    direction_proj.Normalize()
    
    # Compute yaw angle for the Y-axis rotation
    yaw_angle = math.atan2(direction_proj[0], -direction_proj[2])  # -Z is forward
    yaw_degrees = math.degrees(yaw_angle)
    
    # Define fixed rotations for X and Z axes
    rotation_x = Gf.Rotation(Gf.Vec3d(1, 0, 0), -90)  # Fixed rotation of -90 degrees on X-axis
    rotation_z = Gf.Rotation(Gf.Vec3d(0, 0, 1), -180)  # Fixed rotation of -180 degrees on Z-axis
    
    # Create rotation for Y-axis based on computed yaw angle
    rotation_y = Gf.Rotation(Gf.Vec3d(0, 1, 0), yaw_degrees)
    
    # Combine rotations in the order: X -> Y -> Z
    final_rotation = rotation_x * rotation_y * rotation_z
    
    return final_rotation

def compute_camera_rotation_y_axis2(camera_position, target_position):
    """
    Compute the camera rotation to face the target, rotating around the Y-axis,
    and then apply an additional rotation of -90 degrees around the X-axis.
    """
    # Compute direction vector from camera to target
    direction = target_position - camera_position

    # Project onto XZ plane (set Y to zero)
    direction_proj = Gf.Vec3d(direction[0], 0, direction[2])
    direction_proj.Normalize()

    # Compute yaw angle (rotation around Y-axis)
    yaw_angle = math.atan2(direction_proj[0], -direction_proj[2])  # Note: -Z is forward in USD

    # Convert yaw angle to degrees
    yaw_degrees = math.degrees(yaw_angle)

    # Construct a rotation matrix for yaw around the Y-axis
    yaw_rotation_matrix = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), yaw_degrees))
    
    # Construct a rotation matrix for -90 degrees around the X-axis
    x_offset_rotation_matrix = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), -90))
    
    # Apply the x-axis offset rotation first, then the yaw rotation
    combined_rotation_matrix = yaw_rotation_matrix * x_offset_rotation_matrix

    return combined_rotation_matrix
# candidate_cameras = []

# for point in candidate_positions:
#     point_d = Gf.Vec3d(point)
#     for target_mesh in target_meshes:
#         # Get the bounding box center of the target mesh
#         bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
#         bbox = bbox_cache.ComputeWorldBound(target_mesh)
#         target_center = bbox.ComputeCentroid()

#         # Compute orientation towards the target center
#         # direction = target_center - point_d
#         # direction.Normalize()

#         # rotation = Gf.Rotation()
#         rotation = compute_camera_rotation_y_axis(point_d, target_center)  # Identity rotation (no rotation)
#         # rotation.SetRotateInto(Gf.Vec3d(0, 0, -1), direction)

#         candidate_cameras.append({
#             'position': point_d,
#             'rotation': rotation,
#             'target_mesh': target_mesh,
#             'target_center': target_center
#         })
# print(len(candidate_cameras))
import omni.physics
import carb
from pxr import PhysxSchema
stage = omni.usd.get_context().get_stage()
# Ensure the physics scene is set up
# physx_scene_path = "/World/physicsScene"
# if not stage.GetPrimAtPath(physx_scene_path):
#     omni.kit.commands.execute("AddPhysicsSceneCommand", path=physx_scene_path)



import omni
import omni.physx
from pxr import UsdGeom, Gf, Usd
import math
from concurrent.futures import ThreadPoolExecutor

# Assuming candidate_points and target_meshes are already defined
# Assuming compute_camera_rotation_y_axis is defined as above

# stage = omni.usd.get_context().get_stage()

# Generate candidate cameras with Y-axis rotation
def get_candidate_cameras (candidate_positions, target_meshes):
    candidate_cameras = []
    for point in candidate_positions:
        # print(point)
        point = tuple(point)
        point_d = Gf.Vec3d(point)
        for target_mesh in target_meshes:
            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            bbox = bbox_cache.ComputeWorldBound(target_mesh)
            target_center = bbox.ComputeCentroid()
            rotation = compute_camera_rotation_y_axis(point_d, target_center)  # Identity rotation (no rotation)
            candidate_cameras.append({
                'position': point_d,
                'rotation': rotation
            })
    return candidate_cameras

def get_candidate_cameras_around (candidate_positions):
    candidate_cameras = []
    for point in candidate_positions:
        # print(point)
        point = tuple(point)
        point_d = Gf.Vec3d(point)
        for yaw in range(0,360,20):
            rotation, euler = compute_camera_rotation_y_axis_degree(point_d, yaw)  # Identity rotation (no rotation)
            candidate_cameras.append({
                'position': point_d,
                'rotation': rotation,
                'euler': euler
            })
    return candidate_cameras


# Function to compute visibility for a camera
def compute_visibility(camera, target_meshes):
    # camera, target_meshes = inputs

    # prient(camera)
    
    camera_position = camera['position']
    camera_rotation = camera['rotation']
    visible_targets = set()
    # if not isinstance(target_meshes, list):
    #     target_meshes = [target_meshes]
    # # Ensure target_meshes is a list of valid meshes
    # target_meshes = [mesh for mesh in target_meshes if mesh.IsValid()]
    # print(target_meshes)
    stage = omni.usd.get_context().get_stage()
    for target_mesh_path in target_meshes:
        # Get target center
        # print("Target mesh path:", target_mesh_path)

        target_mesh = stage.GetPrimAtPath(target_mesh_path)
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        bbox = bbox_cache.ComputeWorldBound(target_mesh)
        target_center = bbox.ComputeCentroid()

        # Compute rotation around Y-axis only
        rotation = compute_camera_rotation_y_axis(camera_position, target_center)
        camera['rotation'] = rotation  # Update camera rotation

        # Check if target is visible
        if is_gauge_readable(camera_position, target_center,target_mesh.GetPath(), rotation):
            visible_targets.add(target_mesh)

    return {
        'camera': camera.copy(),
        'visible_targets': visible_targets
    }

# Function to compute visibility for a camera
def compute_visibility_ray(camera, target_meshes, gauge_ray_points, stage):
    # camera, target_meshes = inputs

    # prient(camera)
    
    camera_position = camera['position']
    camera_rotation = camera['rotation']
    visible_targets = set()
    # if not isinstance(target_meshes, list):
    #     target_meshes = [target_meshes]
    # # Ensure target_meshes is a list of valid meshes
    # target_meshes = [mesh for mesh in target_meshes if mesh.IsValid()]
    # print(target_meshes)
    visible_targets_prob = set()
    for i, target_mesh_path in enumerate(target_meshes):
        # Get target center
        target_mesh = target_mesh_path if hasattr(target_mesh_path, "IsValid") else stage.GetPrimAtPath(str(target_mesh_path))
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        bbox = bbox_cache.ComputeWorldBound(target_mesh)
        target_center = bbox.ComputeCentroid()

        # Compute rotation around Y-axis only
        # rotation = compute_camera_rotation_y_axis(camera_position, target_center)
        # camera['rotation'] = rotation  # Update camera rotation
        rotation = camera['rotation']

        # Check if target is visible
        # Enable detailed debug for every ray
        visibility_mask = is_gauge_readable_ray(camera_position, gauge_ray_points[i], target_mesh.GetPath(), rotation, debug=False)
        visibility = np.sum(visibility_mask) / len(visibility_mask)
        
        # Print summary after each gauge visibility computation
        total_points = len(gauge_ray_points[i])
        visible_points = int(np.sum(visibility_mask))
        occluded_points = total_points - visible_points
        if occluded_points > 0:
            print(f"  Gauge {target_mesh.GetPath()}: {visible_points}/{total_points} visible ({occluded_points} occluded)")
        visible_targets_prob.add((str(target_mesh.GetPath()), visibility))
        if visibility > 0:
            visible_targets.add(target_mesh)


    return {
        'camera': camera.copy(),
        'visible_targets': visible_targets,
        'visible_targets_prob': visible_targets_prob
    }


# print("Finsihed Physiscs")
from omni.physx import get_physx_scene_query_interface

def setPositionLookAt(cam, position, rotation_euler):
    """"""
    position = (position[0], position[1], position[2])
    # rotation_euler: (roll, pitch, yaw) in degrees
    try:
        with cam:
            rep.modify.pose(
                position=position,
                rotation=rotation_euler
            )
    except Exception as e:
        print(f"Error during camera modification: {e}")


def change_cam_rotation_position(camera_prim_path, camera_info):

    stage = omni.usd.get_context().get_stage()
    camera_prim = stage.GetPrimAtPath(camera_prim_path)

    # Set camera transform
    xform = UsdGeom.Xformable(camera_prim)
    orient = camera_prim.GetAttribute("xformOp:orient").Get()
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(camera_info['position'])
    rotate_ops = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeOrient]
    rotate_op = rotate_ops[0] if rotate_ops else xform.AddOrientOp()

    rotation = camera_info['rotation']
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
        # rep.create.camera() bakes a rotateXYZ(90, 0, 90) local rotation onto
        # its child Camera prim on Z-up stages (omni.replicator.core create.py
        # _create_prim). This Xform's own orient is set below and composes with
        # that child rotation, so it must pre-cancel it -- otherwise the two
        # rotations combine into a camera pointed nowhere near `rotation`'s
        # intended forward. cam_z_rot is that child rotation's inverse, taken
        # verbatim from omni.replicator.core's own compensation for this same
        # case (functional/modify.py, the "replicatorCameraXform" branch).
        cam_z_rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), -90.0) * Gf.Rotation(Gf.Vec3d(1, 0, 0), -90.0)
        rotation = cam_z_rot * rotation

    quat_d = rotation.GetQuat()

    real_part = quat_d.GetReal()
    imaginary_part = Gf.Vec3f(quat_d.GetImaginary())

    # # Create the Gf.Quatf with the converted components
    quat_f = Gf.Quatf(real_part, imaginary_part)

    # Set the orientation with the correctly formatted quaternion
    rotate_op.Set(quat_f)

def change_cam_nonRep_rotation_position(camera_prim_path, camera_info):

    stage = omni.usd.get_context().get_stage()
    camera_prim = stage.GetPrimAtPath(camera_prim_path)

    # Set camera transform
    xform = UsdGeom.Xformable(camera_prim)
    # Clear existing ops and set translation
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(camera_info['position'])
    rotate_ops = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeOrient]
    rotate_op = rotate_ops[0] if rotate_ops else xform.AddOrientOp()

    # Original rotation provided (expected Gf.Rotation)
    try:
        quat_d = camera_info['rotation'].GetQuat()
    except Exception:
        # Fallback: if rotation already a quaternion-like object
        try:
            quat_d = camera_info['rotation']
        except Exception:
            quat_d = None

    # Build a rotation that uses Y as the yaw axis and fixes X = 90 degrees.
    # Strategy:
    #  - decompose incoming rotation to get yaw (angle around Y)
    #  - create a rotation of +90 deg around X and yaw around Y
    #  - combine and set as the orient op
    try:
        if quat_d is not None:
            # Create a Gf.Rotation from the incoming quaternion
            base_rot = Gf.Rotation(quat_d)

            # Decompose to Euler angles (X, Y, Z) in degrees using principle axes
            euler = base_rot.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
            # euler is a Gf.Vec3d-like (X_angle, Y_angle, Z_angle)
            yaw_deg = float(euler[2])

            # Construct new rotations: X = +90 deg, Y = yaw_deg
            rot_x = Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0)
            rot_y = Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg)

            # Combine: first apply X then Y (order can be adjusted if needed)
            final_rot = rot_x * rot_y

            # Convert to quaternion and set orient
            quat_d_final = final_rot.GetQuat()
            real_part = quat_d_final.GetReal()
            imaginary_part = Gf.Vec3f(quat_d_final.GetImaginary())
            quat_f = Gf.Quatf(real_part, imaginary_part)
            rotate_op.Set(quat_f)
        else:
            # If no valid input rotation, set fixed X=90 deg (identity yaw)
            final_rot = Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0)
            quat_d_final = final_rot.GetQuat()
            real_part = quat_d_final.GetReal()
            imaginary_part = Gf.Vec3f(quat_d_final.GetImaginary())
            quat_f = Gf.Quatf(real_part, imaginary_part)
            rotate_op.Set(quat_f)
    except Exception as e:
        # Fallback: attempt to set the incoming quaternion directly as before
        try:
            if quat_d is not None:
                real_part = quat_d.GetReal()
                imaginary_part = Gf.Vec3f(quat_d.GetImaginary())
                quat_f = Gf.Quatf(real_part, imaginary_part)
                rotate_op.Set(quat_f)
        except Exception:
            # last resort: leave orientation unchanged
            pass

def calculate_fov(sensor_size, focal_length):
    """Calculate the FOV given the sensor size and focal length."""
    return 2 * math.degrees(math.atan(sensor_size / (2 * focal_length)))

# Function to check visibility (includes FOV)
def is_target_visible(camera_position,
                      target_center,
                      target_mesh_path,
                      camera_rotation,
                      sensor_width=36,
                      sensor_height=24,
                      focal_length=20):
    # 1) Compute horizontal & vertical FOV (in degrees)
    hfov = 120

    # Convert HFOV to radians
    hfov_rad = math.radians(hfov)

    # Calculate the focal length
    focal_length = (sensor_width / 2) / math.tan(hfov_rad / 2)
    horizontal_fov = calculate_fov(sensor_width, focal_length)
    vertical_fov   = calculate_fov(sensor_height, focal_length)

    # 2) Compute world‐space forward direction of the camera
    local_forward = Gf.Vec3d(0, 0, -1)
    camera_forward = camera_rotation.TransformDir(local_forward)

    # 3) Vector from camera to target; preserve distance BEFORE normalizing
    vec_to_target = target_center - camera_position
    distance = vec_to_target.GetLength()
    if distance <= 0:
        return False  # degenerate case

    direction = Gf.Vec3d(vec_to_target)
    direction.Normalize()

    # 4) Horizontal‐plane projection (XY)
    cam_h = Gf.Vec3d(camera_forward[0], camera_forward[1], 0)
    if cam_h.GetLength() > 0:
        cam_h.Normalize()

    dir_h = Gf.Vec3d(direction[0], direction[1], 0)
    if dir_h.GetLength() > 0:
        dir_h.Normalize()

    h_dot = Gf.Dot(cam_h, dir_h)
    h_dot = max(min(h_dot, 1.0), -1.0)
    horizontal_angle = math.degrees(math.acos(h_dot))

    # 5) Vertical‐plane projection (YZ)
    cam_v = Gf.Vec3d(0, camera_forward[1], camera_forward[2])
    if cam_v.GetLength() > 0:
        cam_v.Normalize()

    dir_v = Gf.Vec3d(0, direction[1], direction[2])
    if dir_v.GetLength() > 0:
        dir_v.Normalize()

    v_dot = Gf.Dot(cam_v, dir_v)
    v_dot = max(min(v_dot, 1.0), -1.0)
    vertical_angle = math.degrees(math.acos(v_dot))

    # 6) Check against half‐angles of the sensor FOV
    if horizontal_angle > (horizontal_fov / 2.0) or vertical_angle > (vertical_fov / 2.0):
        return False

    # 7) Ray-cast to see if anything occludes the view
    physx = get_physx_scene_query_interface()
    ray_distance = max(distance - 0.0015, 0.0)
    hit = physx.raycast_closest(
        origin=camera_position,
        dir=direction,
        distance=ray_distance,
        bothSides=True
    )

    if hit.get('hit', False):
        # Only count it visible if the first hit is exactly our target mesh
        return (hit.get('rigidBody') == str(target_mesh_path))
    else:
        # No hit → nothing blocks the view
        return True
import re

s = "/World/MyGauge11/Gauge/mesh_IndustrialValveHandle"

result = re.match(r"^(/World/[^/]+)", s).group(1)
print(result)  # /World/MyGauge11

def compute_ray_visibility(camera_position, gauge_center, gauge_root_path, overshoot=0.015, debug=False):
    """Single center-ray occlusion test: can the camera see ``gauge_center`` at all?

    Extracted from ``is_gauge_readable_ray``'s raycast tail (below) so it can
    be called independently of that function's FOV/frustum pre-check -- the
    readability matrix needs ``ray_visible`` even for gauges outside the
    frustum, to distinguish "occluded" from "out of frame". Uses the exact
    same hit-matching convention as ``is_gauge_readable_ray``: a hit only
    counts as "visible" if it lands exactly on the gauge's own display or
    pointer mesh; no hit, or a hit on anything else, means occluded. This is
    the opposite of the no-hit convention in the legacy/unused
    ``is_gauge_readable`` and ``is_gauge_readable_ray_debug`` -- do not mix
    the two.

    Args:
        camera_position: ``Gf.Vec3d`` world position of the camera.
        gauge_center: world XYZ of the point to test (e.g. a gauge's bbox
            centroid, or one of its ring sample points).
        gauge_root_path: the gauge's ROOT prim path (e.g.
            ``/World/Meshes/MyGauge5``), not the display sub-path -- the hit
            match appends ``/Gauge/Center/mesh_Display``/``mesh_Pointer``.
        overshoot: extra raycast distance past the true target distance, to
            avoid self-clipping at the target surface (matches
            ``is_gauge_readable_ray``'s ``+0.015``).

    Returns:
        bool -- True only if the ray's first hit is the gauge's own display
        or pointer mesh.
    """
    target = Gf.Vec3d(gauge_center[0], gauge_center[1], gauge_center[2])
    vec_to_target = target - camera_position
    distance = vec_to_target.GetLength()
    if distance <= 0:
        return False

    direction = Gf.Vec3d(vec_to_target)
    direction.Normalize()

    try:
        physx = get_physx_scene_query_interface()
        if physx is None:
            print("WARNING: PhysX query interface is None!")
            return False

        max_dist = max(distance + overshoot, 0.0)
        origin = (camera_position[0], camera_position[1], camera_position[2])
        direction_tuple = (direction[0], direction[1], direction[2])

        if debug:
            print(f"Raycasting from {camera_position} to {gauge_center} with max distance {max_dist:.6f}")

        hit = physx.raycast_closest(origin=origin, dir=direction_tuple, distance=max_dist, bothSides=True)

        if not hit.get('hit', False):
            return False

        hit_rigid_body = hit.get('rigidBody')
        target_str = str(gauge_root_path)
        return hit_rigid_body in (target_str + "/Gauge/Center/mesh_Display",
                                   target_str + "/Gauge/Center/mesh_Pointer")
    except Exception as e:
        print(f"Raycast error: {e}")
        return False


def is_gauge_readable_ray(camera_position,
                      targets_center,
                      target_mesh_path,
                      camera_rotation,
                      fov_y_deg=60.0,
                      aspect=16.0 / 9.0,
                      near=0.1,
                      far=2.0,
                      debug=False):
    """Which of ``targets_center`` this camera can actually read.

    A point counts only if it is inside the view frustum *and* unoccluded.  The
    frustum defaults match the one gauge_exp_4 filters candidates with
    (60 deg vertical, 16:9, 0.1-2.0 m).

    The frustum test used to be missing entirely: ``camera_forward`` was computed
    and then never used, so this returned pure line-of-sight.  A gauge directly
    behind the camera scored as fully visible, and since the test ignored
    orientation, all 18 yaws sampled at a candidate point produced identical
    results.  Pass ``far=None`` to keep the old unbounded-range behaviour.
    """
    # 2) Camera basis in world space
    camera_forward = camera_rotation.TransformDir(Gf.Vec3d(0, 0, -1))
    camera_up = camera_rotation.TransformDir(Gf.Vec3d(0, 1, 0))
    camera_right = camera_rotation.TransformDir(Gf.Vec3d(1, 0, 0))

    tan_y = math.tan(math.radians(float(fov_y_deg)) * 0.5)
    tan_x = tan_y * float(aspect)

    targets_mask = np.zeros(len(targets_center), dtype=bool)

    for i, target_center in enumerate(targets_center):

        # 3) Vector to target & true distance
        vec_to_target = Gf.Vec3d(target_center[0], target_center[1], target_center[2]) - camera_position
        distance = vec_to_target.GetLength()
        if distance <= 0:
            targets_mask[i] = False
            continue

        # 3b) Frustum test -- reject anything out of frame before raycasting
        depth = Gf.Dot(vec_to_target, camera_forward)
        horiz = Gf.Dot(vec_to_target, camera_right)
        vert = Gf.Dot(vec_to_target, camera_up)
        if depth < float(near) or (far is not None and depth > float(far)):
            targets_mask[i] = False
            continue
        if abs(horiz) > depth * tan_x or abs(vert) > depth * tan_y:
            if debug:
                print(f"  [Ray {i}] outside FOV (depth={depth:.3f}, x={horiz:.3f}, y={vert:.3f})")
            targets_mask[i] = False
            continue

        direction = Gf.Vec3d(vec_to_target)
        direction.Normalize()

        # 7) Occlusion test via PhysX raycast
        try:
            physx = get_physx_scene_query_interface()
            if physx is None:
                print(f"WARNING: PhysX query interface is None!")
                targets_mask[i] = True
                continue
                
            max_dist = max(distance + 0.015, 0.0)
            if debug:
                print(f"Raycasting from {camera_position} to {target_center} with max distance {max_dist:.6f}")

            # Use tuple format for PhysX raycast (more reliable than Float3 in some versions)
            origin = (camera_position[0], camera_position[1], camera_position[2])
            direction_tuple = (direction[0], direction[1], direction[2])

            if debug:
                print(f"\n=== RAYCAST DEBUG [Ray {i}] ===")
                print(f"  Camera pos:        ({camera_position[0]:.6f}, {camera_position[1]:.6f}, {camera_position[2]:.6f})")
                print(f"  Target center:     ({target_center[0]:.6f}, {target_center[1]:.6f}, {target_center[2]:.6f})")
                print(f"  Direction:         ({direction[0]:.6f}, {direction[1]:.6f}, {direction[2]:.6f})")
                print(f"  Ray length:        {distance:.6f}")
                print(f"  Max raycast dist:  {max_dist:.6f}")
                print(f"  Target mesh path:  {target_mesh_path}")

            hit = physx.raycast_closest(
                origin=origin,
                dir=direction_tuple,
                distance=max_dist,
                bothSides=True
            )
            
            if debug:
                print(f"  Raycast result:    {hit}")
            
            if hit.get('hit', False):
                # Hit something - check if it's our target
                hit_rigid_body = hit.get('rigidBody')
                hit_distance = hit.get('distance')
                hit_position = hit.get('position')
                target_str = str(target_mesh_path)

                # hit_rigid_body = re.match(r"^(/World/[^/]+)", hit_rigid_body).group(1)
                

                if debug:
                    print(f"  HIT DETECTED!")
                    print(f"    Hit object:    {hit_rigid_body}")
                    print(f"    Hit distance:  {hit_distance:.6f}")
                    if hit_position:
                        print(f"    Hit position:  ({hit_position[0]:.6f}, {hit_position[1]:.6f}, {hit_position[2]:.6f})")
                    print(f"    Target:        {target_str}")
                    print(f"    Match:         {hit_rigid_body == target_str}")
                

                if hit_rigid_body == target_str+"/Gauge/Center/mesh_Display" or hit_rigid_body == target_str+"/Gauge/Center/mesh_Pointer":
                    targets_mask[i] = True
                    # print(f"  RESULT: Hit on gauge (visible)")
                else:
                    targets_mask[i] = False
                    if  debug:
                        print(f"    Hit object:    {hit_rigid_body}")
                        print(f"    Hit distance:  {hit_distance:.6f}")
                        print(f"    Target:        {target_str}")
                        print(f"    Match:         {hit_rigid_body == target_str}")
                

                    # print(f"  RESULT: Hit on other geometry (occluded)")
            else:
                # No hit means the ray didn't hit the target (occluded or missed)
                if debug:
                    print(f"  NO HIT - Ray missed target or occluded")
                targets_mask[i] = False
                # print(f"  RESULT: No hit (ray passed target or out of frustum)")
        except Exception as e:
            print(f"Raycast error: {e}")
            import traceback
            traceback.print_exc()
            targets_mask[i] = False

    return targets_mask

def is_gauge_readable(camera_position,
                      target_center,
                      target_mesh_path,
                      camera_rotation,
                      sensor_width=36,
                      sensor_height=24,
                      focal_length=20,
                      image_width_px=1920,
                      image_height_px=1080,
                      text_world_height=0.02,
                      min_text_pixel_size=8):
    # 1) Compute half‐FOV angles
    horizontal_fov = calculate_fov(sensor_width, focal_length)
    vertical_fov   = calculate_fov(sensor_height, focal_length)

    # 2) Camera forward in world space
    local_forward   = Gf.Vec3d(0, 0, -1)
    camera_forward = camera_rotation.TransformDir(local_forward)

    # 3) Vector to target & true distance
    vec_to_target = target_center - camera_position
    distance = vec_to_target.GetLength()
    if distance <= 0:
        return False

    direction = Gf.Vec3d(vec_to_target)
    direction.Normalize()

    # 4) FOV check (horizontal)
    cam_h = Gf.Vec3d(camera_forward[0], camera_forward[1], 0)
    if cam_h.GetLength() > 0:
        cam_h.Normalize()
    dir_h = Gf.Vec3d(direction[0], direction[1], 0)
    if dir_h.GetLength() > 0:
        dir_h.Normalize()
    h_dot = max(min(Gf.Dot(cam_h, dir_h), 1.0), -1.0)
    hor_angle = math.degrees(math.acos(h_dot))
    if hor_angle > (horizontal_fov / 2.0):
        return False

    # 5) FOV check (vertical)
    cam_v = Gf.Vec3d(0, camera_forward[1], camera_forward[2])
    if cam_v.GetLength() > 0:
        cam_v.Normalize()
    dir_v = Gf.Vec3d(0, direction[1], direction[2])
    if dir_v.GetLength() > 0:
        dir_v.Normalize()
    v_dot = max(min(Gf.Dot(cam_v, dir_v), 1.0), -1.0)
    vert_angle = math.degrees(math.acos(v_dot))
    if vert_angle > (vertical_fov / 2.0):
        return False

    # 6) Readability check: project text_world_height onto sensor, convert to pixels
    #    sensor_text_size_mm = (text_height_world * focal_length) / distance
    sensor_text_mm = (text_world_height * focal_length) / distance
    #    px_per_mm = image_height_px / sensor_height
    px_per_mm = image_height_px / sensor_height
    text_pixel_size = sensor_text_mm * px_per_mm
    if text_pixel_size < min_text_pixel_size:
        return False

    # 7) Occlusion test via PhysX raycast
    physx = get_physx_scene_query_interface()
    max_dist = max(distance - 0.0015, 0.0)

    # Use tuple format for PhysX raycast (more reliable than Float3)
    origin = (camera_position[0], camera_position[1], camera_position[2])
    direction_tuple = (direction[0], direction[1], direction[2])

    hit = physx.raycast_closest(
        origin=origin,
        dir=direction_tuple,
        distance=max_dist,
        bothSides=True
    )
    if hit.get('hit', False):
        return (hit.get('rigidBody') == str(target_mesh_path))
    else:
        return True

def distance_between_points(p1, p2):
    return (p1 - p2).GetLength()
# for idx, camera_info in enumerate(visibility_results):
#     camera = camera_info['camera']
#     camera_position = camera['position']
#     for target_mesh in camera_info['visible_targets']:
#         bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
#         bbox = bbox_cache.ComputeWorldBound(target_mesh)
#         target_center = bbox.ComputeCentroid()

#         direction = target_center - camera_position
#         distance = direction.GetLength()
#         direction.Normalize()
#         # print("Create ray")
#         # create_ray_marker(camera_position, direction, distance)

# Define a helper function to get the position of a camera
def get_camera_position(camera_dict):
    return camera_dict['camera']['position']


def place_cams(selected_cameras, stage):
    for idx, camera_info in enumerate(selected_cameras):
        camera_info = camera_info['camera']
        camera_name = f"Camera_{idx}"
        camera_path = f"/World/{camera_name}"
        camera_prim = stage.DefinePrim(camera_path, 'Camera')

        # Set camera transform
        xform = UsdGeom.Xformable(camera_prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(camera_info['position'])
        rotate_ops = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeOrient]
        rotate_op = rotate_ops[0] if rotate_ops else xform.AddOrientOp()

        quat_d = camera_info['rotation'].GetQuat()
        # print(camera_info['rotation'], quat_d)

        # Convert Gf.Vec3d to Gf.Vec3f for compatibility with Gf.Quatf
        real_part = quat_d.GetReal()
        imaginary_part = Gf.Vec3f(quat_d.GetImaginary())

        # Create the Gf.Quatf with the converted components
        quat_f = Gf.Quatf(real_part, imaginary_part)

        # Set the orientation with the correctly formatted quaternion
        rotate_op.Set(quat_f)
        # Attach the camera to the mesh (if applicable)
        # camera_prim.SetParent(camera_info['attached_mesh'])  # Uncomment if you have an attached mesh

        # Set camera parameters as needed
        usd_camera = UsdGeom.Camera(camera_prim)
        usd_camera.GetFocalLengthAttr().Set(10.5)  # Example focal length in mm
        usd_camera.GetClippingRangeAttr().Set((0.1, 1000.0))  # Near and far clipping planes


import asyncio


def writeRgb(data, path):
    """"""
    rgb_img = Image.fromarray(data, mode="RGBA")
    print(rgb_img)
    rgb_img.save(path + ".png")

def rotation_to_euler_angles(rotation):
    # Converts Gf.Rotation to Euler angles (roll, pitch, yaw) in degrees
    # USD uses intrinsic XYZ order (roll=X, pitch=Y, yaw=Z)
    # We'll use the Decompose method for a robust conversion
    # Returns (roll, pitch, yaw)
    quat_d = rotation.GetQuat()
    # print(camera_info['rotation'], quat_d)

    # Convert Gf.Vec3d to Gf.Vec3f for compatibility with Gf.Quatf
    real_part = quat_d.GetReal()
    imaginary_part = Gf.Vec3f(quat_d.GetImaginary())

    # Create the Gf.Quatf with the converted components
    quat_f = Gf.Quatf(real_part, imaginary_part)


    # Step 1: Convert the quaternion to a rotation object
    rotation = Gf.Rotation()
    rotation.SetQuat(quat_f)
    print("Rotation", rotation)
    # euler = rotation.GetRotation().GetEuler()
    euler = rotation.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
    return (float(euler[0]), float(euler[2]), float(euler[1]))

def save_camera_images(selected_cameras, method_name, base_dir, cam, kit, rep):
    """Save RGB, depth, and semantic segmentation images for each camera using Replicator's writer."""
    method_dir = os.path.join(base_dir, method_name)
    os.makedirs(method_dir, exist_ok=True)

    for idx, camera_info in enumerate(selected_cameras):
        # Set camera pose
        # rot_euler = rotation_to_euler_angles(camera_info["camera"]["rotation"])
        # setPositionLookAt(cam, camera_info["camera"]["position"], rot_euler)
        camera_prim_path = "/Replicator/Camera_Xform"
        change_cam_rotation_position(camera_prim_path, camera_info["camera"])
        for _ in range(5):
            kit.update()
        
        rp = rep.create.render_product(cam, (1920, 1080))
        rgb_cam = rep.AnnotatorRegistry.get_annotator("LdrColor")
        
        rgb_cam.attach(rp)
    
        # Evaluate the graph
        rep.orchestrator.preview()
        # Optionally, set camera parameters here if needed
        rep.orchestrator.step()
        image_data = rgb_cam.get_data()
        writeRgb(image_data, method_dir + f"/camera_{idx}")


# --- Serialization helpers for Gf.Rotation ---
def serialize_rotation(rot):
    # Returns (real, x, y, z)
    quat = rot.GetQuat()
    return (quat.GetReal(),) + tuple(quat.GetImaginary())

def deserialize_rotation(data):
    real, x, y, z = data
    from pxr import Gf
    quat = Gf.Quatd(real, Gf.Vec3d(x, y, z))
    return Gf.Rotation(quat)

def serialize_visibility_results(results):
    # Recursively convert all Gf.Rotation objects to tuples and Usd.Prim to paths
    serialized = []
    for entry in results:
        entry_copy = dict(entry)
        cam = dict(entry_copy['camera'])
        if isinstance(cam['rotation'], Gf.Rotation):
            cam['rotation'] = serialize_rotation(cam['rotation'])
        entry_copy['camera'] = cam
        # Convert visible_targets set of Usd.Prim to set of paths (strings)
        entry_copy['visible_targets'] = set(str(prim.GetPath()) for prim in entry_copy['visible_targets'])
        serialized.append(entry_copy)
    return serialized

def deserialize_visibility_results(results):
    # Recursively convert all rotation tuples back to Gf.Rotation and visible_targets back to Usd.Prim
    deserialized = []
    stage = omni.usd.get_context().get_stage()
    for entry in results:
        entry_copy = dict(entry)
        cam = dict(entry_copy['camera'])
        if isinstance(cam['rotation'], (tuple, list)) and len(cam['rotation']) == 4:
            cam['rotation'] = deserialize_rotation(cam['rotation'])
        entry_copy['camera'] = cam
        # Convert set of paths back to set of Usd.Prim
        entry_copy['visible_targets'] = set(
            stage.GetPrimAtPath(path) for path in entry_copy['visible_targets']
        )
        deserialized.append(entry_copy)
    return deserialized


def save_coverage_to_csv(method_coverage_data, total_area, total_targets, filename="coverage_results.csv"):
    data = []

    for method_name, coverage in method_coverage_data.items():
        # Retrieve coverage values, duration, and calculate percentages
        covered_area = coverage["total_covered_area"]
        covered_targets = len(coverage["total_covered_targets"])
        area_percentage = (covered_area / total_area) * 100
        target_percentage = (covered_targets / total_targets) * 100
        duration_time = coverage["duration_time"]  # Duration in seconds or minutes, as recorded

        # Append data for each method
        data.append({
            "Method": method_name,
            "Covered Area": covered_area,
            "Total Area": total_area,
            "Area Percentage (%)": area_percentage,
            "Covered Targets": covered_targets,
            "Total Targets": total_targets,
            "Target Percentage (%)": target_percentage,
            "Duration (s)": duration_time
        })

    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    
    df.to_csv(file_path+filename, index=False)
    print(f"Coverage results saved to {filename}")

# Function to save each trial's data
def save_trial_data(trial_data, filename="trial_coverage_results.csv"):
    df = pd.DataFrame(trial_data)
    df.to_csv(filename, index=False)
    print(f"Trial coverage results saved to {filename}")

# Function to compute average and standard deviation for each max camera and save it
def save_summary_data(trial_data, filename="summary_coverage_results.csv"):
    df = pd.DataFrame(trial_data)

    # Group by Method and Max Cameras, then compute mean and std deviation
    summary = df.groupby(['Method', 'Max Cameras']).agg(
        Avg_Area_Percentage=('Area Percentage (%)', 'mean'),
        Std_Area_Percentage=('Area Percentage (%)', 'std'),
        Avg_Target_Percentage=('Target Percentage (%)', 'mean'),
        Std_Target_Percentage=('Target Percentage (%)', 'std'),
        Avg_Duration=('Duration (s)', 'mean'),
        Std_Duration=('Duration (s)', 'std'),
        Avg_Iter_Time=('Iter Time (s)', 'mean'),
        Std_Iter_Time=('Iter Time (s)', 'std'),
        Avg_Coverage_Rate=('Coverage Rate (%)', 'mean'),
        Std_Coverage_Rate=('Coverage Rate (%)', 'std'),
        Avg_Redundancy=('Redundancy Index', 'mean'),
        Std_Redundancy=('Redundancy Index', 'std'),
        Avg_Resolution=('Resolution Adequacy', 'mean'),
        Std_Resolution=('Resolution Adequacy', 'std'),
        Avg_Robustness=('Robustness', 'mean'),
        Std_Robustness=('Robustness', 'std')
    ).reset_index()

    summary.to_csv(filename, index=False)
    print(f"Summary coverage results saved to {filename}")



# def show_frustums_for_cameras(
#     cameras,
#     fov_y_deg: float = 60.0,
#     aspect: float = 16.0 / 9.0,
#     near: float = 0.1,
#     far: float = 2.0,
#     base_path: str = "/World/FilteredCameraFrustums",
#     marker_size: float = 0.02,
#     edge_samples: int = 8,
# ):
#     """
#     Visualize frustums for a list of camera dicts (each {'position': Gf.Vec3d, 'rotation': Gf.Rotation}).

#     This creates a prim hierarchy under `base_path` and places small cube markers at the frustum
#     corners and along frustum edges so you can inspect camera viewing volumes in USD viewport.

#     Args:
#         cameras: iterable of camera dicts with 'position' and 'rotation'.
#         fov_y_deg: vertical FOV in degrees.
#         aspect: aspect ratio (width / height).
#         near: near plane distance.
#         far: far plane distance.
#         base_path: USD path root to place visualization prims.
#         marker_size: cube marker size (world units).
#         edge_samples: number of samples per frustum edge (including endpoints).
#     """
#     import math
#     from pxr import Gf, Usd, UsdGeom, Sdf

#     stage = omni.usd.get_context().get_stage()
#     if stage is None:
#         raise RuntimeError("No USD stage available.")

#     # Ensure root exists
#     stage.DefinePrim(base_path, "Xform")
#     # create materials
#     mat_vis = create_shared_material(stage, "FrustumVisible", Gf.Vec3f(0.0, 0.8, 1.0), 1.0)
#     mat_corner = create_shared_material(stage, "FrustumCorner", Gf.Vec3f(1.0, 0.6, 0.0), 1.0)

#     local_forward = Gf.Vec3d(0, 0, -1)
#     local_right = Gf.Vec3d(1, 0, 0)
#     local_up = Gf.Vec3d(0, 1, 0)

#     half_fov_rad = math.radians(fov_y_deg) / 2.0

#     for i, cam in enumerate(cameras):
#         cam_pos = cam.get("position")
#         cam_rot = cam.get("rotation")

#         # robustly convert rotation to Gf.Rotation if needed
#         try:
#             # if cam_rot is already Gf.Rotation it should have TransformDir
#             right_w = cam_rot.TransformDir(local_right)
#             up_w = cam_rot.TransformDir(local_up)
#             fwd_w = cam_rot.TransformDir(local_forward)
#         except Exception:
#             try:
#                 quat = cam_rot.GetQuat()
#                 rot = Gf.Rotation(quat)
#                 right_w = rot.TransformDir(local_right)
#                 up_w = rot.TransformDir(local_up)
#                 fwd_w = rot.TransformDir(local_forward)
#             except Exception:
#                 # fallback defaults
#                 right_w = Gf.Vec3d(1, 0, 0)
#                 up_w = Gf.Vec3d(0, 1, 0)
#                 fwd_w = Gf.Vec3d(0, 0, -1)

#         # compute half widths/heights at near and far
#         half_h_near = math.tan(half_fov_rad) * near
#         half_w_near = half_h_near * aspect
#         half_h_far = math.tan(half_fov_rad) * far
#         half_w_far = half_h_far * aspect

#         # centers of planes
#         near_c = cam_pos + fwd_w * near
#         far_c = cam_pos + fwd_w * far

#         # corners: near TL, TR, BR, BL ; far TL, TR, BR, BL
#         n_tl = near_c + up_w * half_h_near - right_w * half_w_near
#         n_tr = near_c + up_w * half_h_near + right_w * half_w_near
#         n_br = near_c - up_w * half_h_near + right_w * half_w_near
#         n_bl = near_c - up_w * half_h_near - right_w * half_w_near

#         f_tl = far_c + up_w * half_h_far - right_w * half_w_far
#         f_tr = far_c + up_w * half_h_far + right_w * half_w_far
#         f_br = far_c - up_w * half_h_far + right_w * half_w_far
#         f_bl = far_c - up_w * half_h_far - right_w * half_w_far

#         corners = [n_tl, n_tr, n_br, n_bl, f_tl, f_tr, f_br, f_bl]

#         # Ensure a group for this camera
#         cam_group = f"{base_path}/frustum_{i:04d}"
#         stage.DefinePrim(cam_group, "Xform")

#         # create markers at corners
#         for j, c in enumerate(corners):
#             # unique index to avoid name collisions
#             marker_index = i * 1000 + j
#             create_marker_with_material(c, mat_corner, marker_index, marker_size, frustum_root_path=cam_group)

#         # sample points along edges and place markers (to simulate lines)
#         edges = [
#             (n_tl, n_tr), (n_tr, n_br), (n_br, n_bl), (n_bl, n_tl),  # near plane
#             (f_tl, f_tr), (f_tr, f_br), (f_br, f_bl), (f_bl, f_tl),  # far plane
#             (n_tl, f_tl), (n_tr, f_tr), (n_br, f_br), (n_bl, f_bl),  # connect near->far
#         ]
#         sample_idx = 0
#         for a, b in edges:
#             for s in range(edge_samples):
#                 t = s / max(edge_samples - 1, 1)
#                 p = a * (1.0 - t) + b * t
#                 marker_index = i * 10000 + sample_idx
#                 create_marker_with_material(p, mat_vis, marker_index, marker_size * 0.6, frustum_root_path=cam_group)
#                 sample_idx += 1

#     # done
#     return None

# =============================================================================
# Raycast Debug Helper Functions
# =============================================================================

def is_gauge_readable_ray_debug(camera_position,
                       targets_center,
                       target_mesh_path,
                       camera_rotation,
                       debug=False,
                       create_visual_marker=True,
                       marker_root="/World/RaycastDebug"):
    """
    Enhanced version of is_gauge_readable_ray with comprehensive debug output
    and optional visual markers.
    
    Args:
        camera_position: Gf.Vec3d camera position in world coordinates
        targets_center: List of target center points [Gf.Vec3d, ...]
        target_mesh_path: USD path to the target mesh prim
        camera_rotation: Gf.Rotation object for camera orientation
        debug: Print detailed raycast info if True
        create_visual_marker: Create visual debug markers in USD if True
        marker_root: USD path root for debug markers
    
    Returns:
        targets_mask: numpy bool array indicating which targets are visible
    """
    import carb
    from pxr import Gf, UsdGeom, Usd
    from omni.physx import get_physx_scene_query_interface
    from omni.isaac.core.utils.stage import create_prim
    
    # 2) Camera forward in world space
    local_forward   = Gf.Vec3d(0, 0, -1)
    camera_forward = camera_rotation.TransformDir(local_forward)

    targets_mask = np.zeros(len(targets_center), dtype=bool)

    for i, target_center in enumerate(targets_center):
        # 3) Vector to target & true distance
        vec_to_target = Gf.Vec3d(target_center[0], target_center[1], target_center[2]) - camera_position
        distance = vec_to_target.GetLength() + 3.0
        if distance <= 0:
            targets_mask[i] = False
            if debug:
                print(f"  [Ray {i}] Invalid distance (<=0), marking as occluded")
            continue

        direction = Gf.Vec3d(vec_to_target)
        direction.Normalize()

        # 7) Occlusion test via PhysX raycast
        try:
            physx = get_physx_scene_query_interface()
            if physx is None:
                print(f"WARNING: PhysX query interface is None!")
                targets_mask[i] = True
                continue
                
            max_dist = max(distance - 0.0015, 0.0)

            # Use tuple format for PhysX raycast (more reliable than Float3)
            origin = (camera_position[0], camera_position[1], camera_position[2])
            direction_tuple = (direction[0], direction[1], direction[2])

            if debug:
                print(f"\n=== RAYCAST DEBUG [Ray {i}] ===")
                print(f"  Ray Origin:    ({camera_position[0]:.6f}, {camera_position[1]:.6f}, {camera_position[2]:.6f})")
                print(f"  Ray Direction: ({direction[0]:.6f}, {direction[1]:.6f}, {direction[2]:.6f})")
                print(f"  Ray Length:    {distance:.6f}")
                print(f"  Max Distance:  {max_dist:.6f}")
                print(f"  Target Path:   {target_mesh_path}")

            hit = physx.raycast_closest(
                origin=origin,
                dir=direction_tuple,
                distance=max_dist,
                bothSides=True
            )
            
            if debug:
                print(f"  Raycast Result: {hit}")
            
            if hit.get('hit', False):
                # Hit something - check if it's our target
                hit_rigid_body = hit.get('rigidBody')
                hit_distance = hit.get('distance')
                hit_position = hit.get('position')
                target_str = str(target_mesh_path)
                
                if debug:
                    print(f"  HIT DETECTED!")
                    print(f"    Hit Object:    {hit_rigid_body}")
                    print(f"    Hit Distance:  {hit_distance:.6f}")
                    print(f"    Hit Position:  ({hit_position[0]:.6f}, {hit_position[1]:.6f}, {hit_position[2]:.6f})")
                    print(f"    Target:        {target_str}")
                    print(f"    Match:         {hit_rigid_body == target_str}")
                
                is_hit_target = (hit_rigid_body == target_str)
                targets_mask[i] = is_hit_target
                
                # Create visual marker at hit position if requested
                if create_visual_marker and hit_position:
                    marker_path = f"{marker_root}/Hit_Ray{i}"
                    try:
                        # Create a small cube at hit position
                        from pxr import Gf, UsdGeom
                        create_prim(
                            prim_type="Cube",
                            prim_path=marker_path,
                            position=(hit_position[0], hit_position[1], hit_position[2]),
                            scale=(0.05, 0.05, 0.05)
                        )
                        print(f"    Created hit marker at: {marker_path}")
                    except Exception as e:
                        print(f"    Warning: Could not create hit marker: {e}")
            else:
                # No hit means line of sight is clear (nothing blocking it)
                if debug:
                    print(f"  NO HIT - Line of sight is clear")
                targets_mask[i] = True
                
                # Create visual marker showing ray reached target
                if create_visual_marker:
                    target_pos = Gf.Vec3d(target_center[0], target_center[1], target_center[2])
                    marker_path = f"{marker_root}/Target_Ray{i}"
                    try:
                        create_prim(
                            prim_type="Cube",
                            prim_path=marker_path,
                            position=(target_pos[0], target_pos[1], target_pos[2]),
                            scale=(0.05, 0.05, 0.05)
                        )
                        print(f"    Created target marker at: {marker_path}")
                    except Exception as e:
                        print(f"    Warning: Could not create target marker: {e}")
        except Exception as e:
            print(f"  Raycast error: {e}")
            import traceback
            traceback.print_exc()
            targets_mask[i] = False

    return targets_mask


def setup_raycast_debug_markers(root_path="/World/RaycastDebug"):
    """Set up a namespace for raycast debug markers."""
    stage = omni.usd.get_context().get_stage()
    if stage:
        stage.DefinePrim(root_path, "Xform")
        print(f"Raycast debug marker namespace: {root_path}")

from prim_frustum import create_or_update_line_segment

def plot_camera_raycast(camera, target_meshes, gauge_ray_points, stage, 
                        marker_root="/World/RaycastDebug", draw_lines=True):
    """
    Plot raycast visualization from camera to all targets.
    
    Creates:
    - Ray origin marker (camera position)
    - Target markers (at target centers)
    - Line/marker visualization along each ray path
    
    Args:
        camera: Dictionary with 'position' (Gf.Vec3d) and 'rotation' (Gf.Rotation)
        target_meshes: List of target mesh prims
        gauge_ray_points: List of points per target (from get_canditate_positions)
        stage: USD stage
        marker_root: USD path root for markers
        draw_lines: If True, draw lines from camera to target via markers
    
    Returns:
        Dictionary with visualization info
    """
    import math
    
    camera_position = camera['position']
    camera_rotation = camera['rotation']
    
    # Create marker namespace
    setup_raycast_debug_markers(marker_root)
    
    results = {
        'camera_position': camera_position,
        'num_targets': len(target_meshes),
        'rays': []
    }
    
    # Ray origin marker (camera) - ensure marker_name doesn't contain leading slash
    marker_name_clean = marker_root.lstrip('/')
    create_marker_at_position(
        marker_name=f"{marker_name_clean}/Origin",
        position=(camera_position[0], camera_position[1], camera_position[2]),
        index=0,
        stage=stage,
        radius=0.05,
        color=(1.0, 0.0, 0.0)  # Red for camera
    )
    
    # Get camera forward direction for display
    local_forward = Gf.Vec3d(0, 0, -1)
    camera_forward = camera_rotation.TransformDir(local_forward)
    
    for i, gauge_ray_point in enumerate(gauge_ray_points[0]):
        # Get target center
        # target_mesh = target_mesh_path if hasattr(target_mesh_path, "IsValid") else stage.GetPrimAtPath(str(target_mesh_path))
        # bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        # bbox = bbox_cache.ComputeWorldBound(target_mesh)
        # target_center = bbox.ComputeCentroid()
        target_center = Gf.Vec3d(gauge_ray_point[0], gauge_ray_point[1], gauge_ray_point[2])
        
        # Vector from camera to target
        vec_to_target = target_center - camera_position
        distance = vec_to_target.GetLength()
        
        if distance <= 0:
            continue
            
        direction = vec_to_target / distance  # Normalize
        
        # Create target marker
        marker_name_clean = marker_root.lstrip('/')
        create_marker_at_position(
            marker_name=f"{marker_name_clean}/Target_{i}",
            position=(target_center[0], target_center[1], target_center[2]),
            index=i,
            stage=stage,
            radius=0.005,
            color=(0.0, 1.0, 0.0)  # Green for target
        )
        
        # Store ray info
        results['rays'].append({
            'index': i,
            'target_path': str(target_meshes[i]),
            'target_center': (target_center[0], target_center[1], target_center[2]),
            'direction': (direction[0], direction[1], direction[2]),
            'distance': distance,
            'visible': False,  # Will be updated by raycast
            'hit_object': None,
            'hit_distance': None
        })
        
        # Create markers along ray path if draw_lines is True
        if draw_lines:
            # num_markers = max(10, int(distance / 0.1))  # One marker per 0.1 units

            create_or_update_line_segment(stage, f"/{marker_name_clean}/edge_{i}", camera_position, target_center, width=0.002)

            # for j in range(num_markers):
            #     t = j / num_markers
            #     ray_point = camera_position + direction * (distance * t)
            #     marker_name_clean = marker_root.lstrip('/')
                
            #     create_marker_at_position(
            #         marker_name=f"{marker_name_clean}/Ray_{i}_Point_{j}",
            #         position=(ray_point[0], ray_point[1], ray_point[2]),
            #         index=j,
            #         stage=stage,
            #         radius=0.005,
            #         color=(0.0, 0.0, 1.0)  # Blue for ray
            #     )
    
    print(f"\n=== Raycast Visualization ===")
    print(f"Camera position: ({camera_position[0]:.3f}, {camera_position[1]:.3f}, {camera_position[2]:.3f})")
    print(f"Camera forward:  ({camera_forward[0]:.3f}, {camera_forward[1]:.3f}, {camera_forward[2]:.3f})")
    print(f"Number of targets: {len(target_meshes)}")
    print(f"Visualization root: {marker_root}")
    
    return results

