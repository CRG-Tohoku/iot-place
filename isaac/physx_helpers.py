"""PhysX helper functions for spawning rigid objects with collision geometry.

This module provides utilities for creating PhysX-enabled primitives (cubes and spheres)
with proper collision geometry and rigid body properties for Isaac Sim 2.1.0.

NOTE: PhysX raycast queries require the collision geometry to be registered with PhysX.
USD Physics schemas alone don't automatically trigger PhysX to cook collision data.

The key steps for PhysX raycast detection are:
1. Create USD primitives with proper USD schemas (UsdGeom.Cube/Sphere.Define)
2. Apply USD Physics APIs (RigidBodyAPI, CollisionAPI with CollisionEnabled=True)
3. Attach the USD stage to PhysX simulation using UsdUtils.StageCache to register geometry
4. Call kit.update() multiple times to let PhysX process the scene
"""
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Sdf, Gf, Tf, UsdUtils
import omni.usd
import omni.kit


def spawn_physx_cube(name, position, size=2.0, color=None, mass=1.0):
    """Create a PhysX-enabled cube with collision geometry.
    
    Args:
        name: Name for the cube prim (will be placed at /World/{name})
        position: Gf.Vec3d or tuple (x, y, z) for world position
        size: Size of the cube edge length (default: 2.0)
        color: Optional RGB color tuple (r, g, b) with values in [0, 1] for material
        mass: Mass of the rigid body (default: 1.0)
    
    Returns:
        Usd.Prim: The created cube prim with PhysX APIs applied
    """
    stage = omni.usd.get_context().get_stage()
    
    if not isinstance(position, Gf.Vec3d):
        position = Gf.Vec3d(position[0], position[1], position[2])
    
    cube_path = f"/World/{name}"
    cube = UsdGeom.Cube.Define(stage, cube_path)
    cube.CreateSizeAttr(size)
    cube.CreateExtentAttr([(-size/2, -size/2, -size/2), (size/2, size/2, size/2)])
    cube_prim = cube.GetPrim()
    
    xform = UsdGeom.Xformable(cube_prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(position)
    
    rigid_body = UsdPhysics.RigidBodyAPI.Apply(cube_prim)
    
    collision = UsdPhysics.CollisionAPI.Apply(cube_prim)
    collision.CreateCollisionEnabledAttr(True)
    
    try:
        physx_rigidbody = PhysxSchema.PhysxRigidBodyAPI.Apply(cube_prim)
    except Exception:
        pass
    
    try:
        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(cube_prim)
    except Exception:
        pass
    
    if color is not None:
        mat_path = f"{cube_path}_Material"
        mat_prim = stage.DefinePrim(mat_path, "Material")
        material = UsdShade.Material(mat_prim)
        
        shader_path = mat_path + "/Shader"
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")
        
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(color[0], color[1], color[2])
        )
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.GetOutput("surface"))
        
        UsdShade.MaterialBindingAPI.Apply(cube_prim).Bind(material)
    
    try:
        from omni.physx import get_physx_simulation_interface
        sim_interface = get_physx_simulation_interface()
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        if sim_interface.get_attached_stage() != stage_id:
            sim_interface.attach_stage(stage_id)
    except Exception as e:
        pass
    
    kit = omni.kit.app.get_app()
    for _ in range(10):
        kit.update()
    
    return cube_prim


def spawn_physx_sphere(name, position, radius=1.0, color=None, mass=1.0):
    """Create a PhysX-enabled sphere with collision geometry.
    
    Args:
        name: Name for the sphere prim (will be placed at /World/{name})
        position: Gf.Vec3d or tuple (x, y, z) for world position
        radius: Radius of the sphere (default: 1.0)
        color: Optional RGB color tuple (r, g, b) with values in [0, 1] for material
        mass: Mass of the rigid body (default: 1.0)
    
    Returns:
        Usd.Prim: The created sphere prim with PhysX APIs applied
    """
    stage = omni.usd.get_context().get_stage()
    
    if not isinstance(position, Gf.Vec3d):
        position = Gf.Vec3d(position[0], position[1], position[2])
    
    sphere_path = f"/World/{name}"
    sphere = UsdGeom.Sphere.Define(stage, sphere_path)
    sphere.CreateRadiusAttr(radius)
    sphere.CreateExtentAttr([(-radius, -radius, -radius), (radius, radius, radius)])
    sphere_prim = sphere.GetPrim()
    
    xform = UsdGeom.Xformable(sphere_prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(position)
    
    rigid_body = UsdPhysics.RigidBodyAPI.Apply(sphere_prim)
    
    collision = UsdPhysics.CollisionAPI.Apply(sphere_prim)
    collision.CreateCollisionEnabledAttr(True)
    
    try:
        physx_rigidbody = PhysxSchema.PhysxRigidBodyAPI.Apply(sphere_prim)
    except Exception:
        pass
    
    try:
        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(sphere_prim)
    except Exception:
        pass
    
    if color is not None:
        mat_path = f"{sphere_path}_Material"
        mat_prim = stage.DefinePrim(mat_path, "Material")
        material = UsdShade.Material(mat_prim)
        
        shader_path = mat_path + "/Shader"
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")
        
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(color[0], color[1], color[2])
        )
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.GetOutput("surface"))
        
        UsdShade.MaterialBindingAPI.Apply(sphere_prim).Bind(material)
    
    try:
        from omni.physx import get_physx_simulation_interface
        sim_interface = get_physx_simulation_interface()
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        if sim_interface.get_attached_stage() != stage_id:
            sim_interface.attach_stage(stage_id)
    except Exception as e:
        pass
    
    kit = omni.kit.app.get_app()
    for _ in range(10):
        kit.update()
    
    return sphere_prim


def spawn_physx_box_from_mesh(name, mesh_path, position, color=None):
    """Create a PhysX-enabled object from an existing USD mesh prim.
    
    This function takes an existing USD mesh prim and applies PhysX collision
    and rigid body APIs to it, making it detectable by raycast queries.
    
    Args:
        name: Name for the PhysX object prim (will be placed at /World/{name})
        mesh_path: Path to the existing USD mesh prim
        position: Gf.Vec3d or tuple (x, y, z) for world position
        color: Optional RGB color tuple (r, g, b) with values in [0, 1] for material
    
    Returns:
        Usd.Prim: The PhysX-enabled prim with collision geometry
    """
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(mesh_path)
    
    if not prim.IsValid():
        raise ValueError(f"Prim at {mesh_path} does not exist")
    
    size = 2.0
    original_cube = UsdGeom.Cube(prim)
    if original_cube:
        try:
            size = original_cube.GetSizeAttr().Get()
        except Exception:
            pass
    
    physx_path = f"/World/{name}"
    cube = UsdGeom.Cube.Define(stage, physx_path)
    cube.CreateSizeAttr(size)
    cube.CreateExtentAttr([(-size/2, -size/2, -size/2), (size/2, size/2, size/2)])
    cube_prim = cube.GetPrim()
    
    if position is not None:
        if not isinstance(position, Gf.Vec3d):
            position = Gf.Vec3d(position[0], position[1], position[2])
        xform = UsdGeom.Xformable(cube_prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(position)
    
    rigid_body = UsdPhysics.RigidBodyAPI.Apply(cube_prim)
    
    collision = UsdPhysics.CollisionAPI.Apply(cube_prim)
    collision.CreateCollisionEnabledAttr(True)
    
    try:
        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(cube_prim)
    except Exception:
        pass
    
    if color is not None:
        mat_path = f"{physx_path}_Material"
        mat_prim = stage.DefinePrim(mat_path, "Material")
        material = UsdShade.Material(mat_prim)
        
        shader_path = mat_path + "/Shader"
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")
        
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(color[0], color[1], color[2])
        )
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.GetOutput("surface"))
        
        UsdShade.MaterialBindingAPI.Apply(cube_prim).Bind(material)
    
    kit = omni.kit.app.get_app()
    for _ in range(10):
        kit.update()
    
    return cube_prim
