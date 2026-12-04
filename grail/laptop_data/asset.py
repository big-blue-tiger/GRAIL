"""Build portable Isaac articulations from the original laptop USDZ packages.

The base link is expressed at the table surface, with +X away from the
operator. Both the hinge frame and the closed lid use the same orientation.
All visual and convex collision meshes reference their original packages.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


ROOT = Path(__file__).resolve().parents[2]
ASSET_IDS = ("00006", "00014", "00015")
BASE_MASS = 2.4
LID_MASS = 0.24
STATIC_FRICTION = 1.15
DYNAMIC_FRICTION = 0.95
HINGE_STATIC = 0.30  # Nm; exceeds the largest lid gravity torque at rest
HINGE_DYNAMIC = 0.19
TASK_FROM_SOURCE = Gf.Rotation(Gf.Vec3d(0, 0, 1), -90)


def rotate(vector):
    return TASK_FROM_SOURCE.TransformDir(Gf.Vec3d(*vector))


def reference(prim, package, source_path):
    prim.GetReferences().AddReference(package, source_path)


def bind_visuals(src_mesh, dst_mesh):
    for prim in Usd.PrimRange(src_mesh):
        rel = prim.GetRelationship("material:binding")
        if not rel or not rel.GetTargets():
            continue
        path = prim.GetPath().ReplacePrefix(src_mesh.GetPath(), dst_mesh.GetPath())
        dst = dst_mesh.GetStage().OverridePrim(path)
        target = rel.GetTargets()[0].ReplacePrefix("/Asset/_materials", "/Laptop/Looks")
        dst.CreateRelationship("material:binding").SetTargets([target])


def make_link(stage, source, package, name, link, body_pos, geo_shift, mass, material):
    body = UsdGeom.Xform.Define(stage, f"/Laptop/{name}")
    body.AddTranslateOp().Set(Gf.Vec3d(*body_pos))
    prim = body.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    src = source.GetPrimAtPath("/Asset/" + link)
    old_mass = UsdPhysics.MassAPI(src)
    props = UsdPhysics.MassAPI.Apply(prim)
    props.CreateMassAttr(mass)
    props.CreateCenterOfMassAttr(Gf.Vec3f(rotate(old_mass.GetCenterOfMassAttr().Get()) + geo_shift))
    scale = mass / old_mass.GetMassAttr().Get()
    props.CreateDiagonalInertiaAttr(old_mass.GetDiagonalInertiaAttr().Get() * scale)
    orientation = Gf.Quatf(TASK_FROM_SOURCE.GetQuat()) * old_mass.GetPrincipalAxesAttr().Get()
    props.CreatePrincipalAxesAttr(orientation)
    geo = UsdGeom.Xform.Define(stage, body.GetPath().AppendChild("shape"))
    geo.AddTranslateOp().Set(geo_shift)
    geo.AddRotateZOp().Set(-90.)
    visual = stage.DefinePrim(geo.GetPath().AppendChild("visual"))
    source_visual = src.GetChild(link)
    reference(visual, package, source_visual.GetPath())
    bind_visuals(source_visual, visual)
    colliders = src.GetChild("Colliders").GetChildren()
    if len(colliders) != 20:
        raise ValueError(f"Unexpected collision hull count on {src.GetPath()}")
    for hull in colliders:
        collider = stage.DefinePrim(geo.GetPath().AppendChild(hull.GetName()))
        reference(collider, package, hull.GetPath())
        UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, materialPurpose="physics")
        collider.AddAppliedSchema("PhysxCollisionAPI")
        collider.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False).Set(.001)
        collider.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False).Set(0.)
    return prim


def build(asset_dir, out, *, scale_source_friction=True):
    meta = json.loads((asset_dir / "articulation.json").read_text())
    package_path = asset_dir / "object.usdz"
    source = Usd.Stage.Open(str(package_path))
    package = os.path.relpath(package_path.resolve(), out.parent.resolve())
    source_joint, = [UsdPhysics.RevoluteJoint(p) for p in source.Traverse()
                     if p.IsA(UsdPhysics.RevoluteJoint)]
    base, lid = [meta["links"][i] for i in range(2)]
    assert base["name"] == meta["root_link"]
    floor = base["bbox_world"]["min"][2]
    base_shift, hinge = [rotate(np.asarray(link["world_from_link_at_rest"])[:3, 3])
                         - Gf.Vec3d(0., 0., floor) for link in (base, lid)]
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/Laptop")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    # Anchor relative mesh references at their final destination during assembly.
    stage.GetRootLayer().Export(str(out))
    stage = Usd.Stage.Open(str(out))
    reference(stage.DefinePrim("/Laptop/Looks"), package, Sdf.Path("/Asset/_materials"))
    material = UsdShade.Material.Define(stage, "/Laptop/Surface")
    surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    surface.CreateStaticFrictionAttr(STATIC_FRICTION)
    surface.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    surface.CreateRestitutionAttr(0.)
    base_prim = make_link(stage, source, package, "base", base["name"], (0.,)*3,
                          base_shift, BASE_MASS, material)
    lid_prim = make_link(stage, source, package, "lid", lid["name"], hinge,
                         Gf.Vec3d(0.), LID_MASS, material)
    UsdPhysics.ArticulationRootAPI.Apply(base_prim)
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Laptop/hinge")
    joint.CreateBody0Rel().SetTargets([base_prim.GetPath()])
    joint.CreateBody1Rel().SetTargets([lid_prim.GetPath()])
    joint.CreateAxisAttr("Y")
    joint.CreateLocalPos0Attr(Gf.Vec3f(hinge))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateLowerLimitAttr(0.)
    joint.CreateUpperLimitAttr(source_joint.GetUpperLimitAttr().Get())
    joint.CreateCollisionEnabledAttr(False)
    joint.GetPrim().AddAppliedSchema("PhysxJointAxisAPI:angular")
    static, dynamic = HINGE_STATIC, HINGE_DYNAMIC
    if scale_source_friction:
        source_lid = source.GetPrimAtPath("/Asset/"+lid["name"])
        ratio = LID_MASS / UsdPhysics.MassAPI(source_lid).GetMassAttr().Get()
        static, dynamic = [ratio*source_joint.GetPrim().GetAttribute("physxJointAxis:angular:"+attr).Get()
                           for attr in ("staticFrictionEffort","dynamicFrictionEffort")]
    for attr, value in (("staticFrictionEffort", static),
                        ("dynamicFrictionEffort", dynamic),
                        ("viscousFrictionCoefficient", .015)):
        joint.GetPrim().CreateAttribute("physxJointAxis:angular:" + attr,
                                        Sdf.ValueTypeNames.Float, custom=False).Set(value)
    stage.GetRootLayer().Save()
    return list(hinge)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/laptop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale-source-friction", action=argparse.BooleanOptionalAction, default=True,
                        help="Scale each source hinge's friction torques by the imported lid mass ratio")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for asset_id in ASSET_IDS:
        src, = args.source.glob("*--" + asset_id)
        print(asset_id, build(src, args.out / (asset_id + ".usda"), scale_source_friction=args.scale_source_friction))
