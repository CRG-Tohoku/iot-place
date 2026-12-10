from pxr import UsdGeom, Usd
import numpy as np

def ComputeBBoxDimensions(prim: Usd.Prim):
    """Returns the BBox dimensions given a prim"""
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bbox = bbox_cache.ComputeWorldBound(prim)
    x, y, z  = bbox.ComputeAlignedRange().GetSize()
    return x, y, z

def ComputeBBoxPosition(prim: Usd.Prim):
    """Returns the BBox midpoint"""
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bbox = bbox_cache.ComputeWorldBound(prim)
    midpoint = bbox.ComputeCentroid()
    return midpoint[0],midpoint[1],midpoint[2]

def ComputeBBox(prim: Usd.Prim):
    """Returns the maximal and minimal point of prim BBox"""
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
    (x,y,z) = bbox.GetMin()
    (x2,y2,z2) = bbox.GetMax()
    return ((x,y,z),(x2,y2,z2))

def GetBBox(prim: Usd.Prim):
    """Returns the maximal and minimal point of prim BBox"""
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return bbox

from pxr import Gf
def UnionBBox(bbox: tuple, bbox2: tuple):
    """"""
    maxx = max(bbox[1][0], bbox2[1][0])
    maxy = max(bbox[1][1], bbox2[1][1])
    maxz = max(bbox[1][2], bbox2[1][2])
    minx = max(bbox[0][0], bbox2[0][0])
    miny = max(bbox[0][1], bbox2[0][1])
    minz = max(bbox[0][2], bbox2[0][2])
    return (minx,miny,minz),(maxx,maxy,maxz)


def ComputeMinimalDistance(box1, box2):
    """Calculate minimal distances along each axis"""
    dx = max(0, box2.min[0] - box1.max[0], box1.min[0] - box2.max[0])
    dy = max(0, box2.min[1] - box1.max[1], box1.min[1] - box2.max[1])
    dz = max(0, box2.min[2] - box1.max[2], box1.min[2] - box2.max[2])
    return np.sqrt(dx**2 + dy**2 + dz**2)

def ComputeMinimalDistance2(box1: tuple, box2: tuple):
    """Calculate minimal distances along each axis"""
    box1min, box1max = box1
    box2min, box2max = box2
    dx = max(0, box2min[0] - box1max[0], box1min[0] - box2max[0])
    dy = max(0, box2min[1] - box1max[1], box1min[1] - box2max[1])
    dz = max(0, box2min[2] - box1max[2], box1min[2] - box2max[2])
    return np.sqrt(dx**2 + dy**2 + dz**2)

def ComputeShapeProximity(box1, box2):
    # Calculate overlap in each dimension
    overlap_x = max(0, min(box1.max[0], box2.max[0]) - max(box1.min[0], box2.min[0]))
    overlap_y = max(0, min(box1.max[1], box2.max[1]) - max(box1.min[1], box2.min[1]))
    overlap_z = max(0, min(box1.max[2], box2.max[2]) - max(box1.min[2], box2.min[2]))
    # Compute the overlap volume
    overlap_volume = overlap_x * overlap_y * overlap_z
    # Compute the volumes of the individual boxes
    volume1 = (box1.max[0] - box1.min[0]) * (box1.max[1] - box1.min[1]) * (box1.max[2] - box1.min[2])
    volume2 = (box2.max[0] - box2.min[0]) * (box2.max[1] - box2.min[1]) * (box2.max[2] - box2.min[2])
    # Compute the shape proximity (intersection over union)
    proximity = overlap_volume / (volume1 + volume2 - overlap_volume)
    return proximity

def ComputeBBoxDistance(prim: Usd.Prim,prim2: Usd.Prim):
    """Returns the maximal and minimal point of prim BBox"""
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
    bbox2 = bbox_cache.ComputeWorldBound(prim2).ComputeAlignedRange()
    return (ComputeMinimalDistance(bbox,bbox2),ComputeShapeProximity(bbox,bbox2))

def CollectAttachmentMeshes(prim: Usd.Prim) -> list[UsdGeom.Mesh]:
    """Recursively collect visible mesh prims under the given prim."""
    meshes = []
    if prim.IsValid() and prim.GetAttribute("visibility").Get() != "invisible":
        if prim.IsA(UsdGeom.Mesh):
            meshes.append(prim)
        for child in prim.GetChildren():
            meshes.extend(CollectAttachmentMeshes(child))
    return meshes

def getWorldPositionMeshAll(prim: Usd.Prim):
    """ Returnbs all mesh points of a mesh.
        Take from https://forum.aousd.org/t/how-to-get-a-meshs-points-in-world-space/712 """
    try:
        mesh = UsdGeom.Mesh(prim)
        local_points = mesh.GetPointsAttr().Get()
        matrix = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        np_matrix = np.matrix(matrix)
        np_local_points = np.array(local_points)
        np_world_points = np_local_points.dot(np_matrix[:3, :3]) + np_matrix[3, :3]
        return np_world_points
    except:
        prim_meshes = CollectAttachmentMeshes(prim)
        bbox = ComputeBBox(prim_meshes[0])
        for prim_i in prim_meshes:
            bbox = UnionBBox(bbox, ComputeBBox(prim_i))
        min, max =bbox
        return getAllCornersBBox(min, max)

def getAllCornersBBox(bbox_min, bbox_max):
    x_min, y_min, z_min = bbox_min
    x_max, y_max, z_max = bbox_max
    corners = [
        [x_min, y_min, z_min],
        [x_min, y_min, z_max],
        [x_min, y_max, z_min],
        [x_min, y_max, z_max],
        [x_max, y_min, z_min],
        [x_max, y_min, z_max],
        [x_max, y_max, z_min],
        [x_max, y_max, z_max], #Extras follwing
        [(x_min+x_max)/2, (y_min+y_max)/2, z_max],
        [(x_min+x_max)/2, (y_min+y_max)/2, z_min],
    ]
    return corners

import typing
def get_world_transform_xform(prim: Usd.Prim) -> typing.Tuple[Gf.Vec3d, Gf.Rotation, Gf.Vec3d]:
    """
    Get the local transformation of a prim using Xformable.
    See https://openusd.org/release/api/class_usd_geom_xformable.html
    Args:
        prim: The prim to calculate the world transformation.
    Returns:
        A tuple of:
        - Translation vector.
        - Rotation quaternion, i.e. 3d vector plus angle.
        - Scale vector.
    """
    xform = UsdGeom.Xformable(prim)
    time = Usd.TimeCode.Default() # The time at which we compute the bounding box
    world_transform: Gf.Matrix4d = xform.ComputeLocalToWorldTransform(time)
    translation: Gf.Vec3d = world_transform.ExtractTranslation()
    rotation: Gf.Rotation = world_transform.ExtractRotation()
    scale: Gf.Vec3d = Gf.Vec3d(*(v.GetLength() for v in world_transform.ExtractRotationMatrix()))
    return translation, rotation, scale