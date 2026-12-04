"""Render a feet-visible 10 Hz review of G1 walking poses on the CPU."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from grail.laptop_data.reference import G1


STL_FACES = np.dtype([("normal","<f4",(3,)),("vertices","<f4",(3,3)),("attribute","<u2")])
WIDTH, HEIGHT = 600, 460
SCALE = 210.


def mesh_hull(path):
    raw = path.read_bytes()
    count, = struct.unpack_from("<I",raw,80)
    faces = np.frombuffer(raw,dtype=STL_FACES,count=count,offset=84)
    vertices = np.unique(faces["vertices"].reshape(-1,3),axis=0)
    hull = ConvexHull(vertices)
    return vertices[hull.simplices], hull.equations[:,:3]


def robot_meshes(kimodo):
    xml = kimodo/"kimodo/assets/skeletons/g1skel34/xml/g1.xml"
    scene = ET.parse(xml)
    meshdir = xml.parent/scene.find("compiler").get("meshdir")
    paths = {mesh.get("name"):meshdir/mesh.get("file") for mesh in scene.findall("asset/mesh")}
    bodies = scene.find("worldbody/body[@name='pelvis']")
    assets = {}
    for body in bodies.iter("body"):
        name = body.get("name")
        visuals = body.findall("geom[@class='visual'][@mesh]")
        if visuals:
            shapes = [mesh_hull(paths[child.get("mesh")]) for child in visuals]
            assets[name] = tuple(np.concatenate(items) for items in zip(*shapes))
    return bodies,assets


def fixed_child(parent_xyz,parent_rot,body):
    shift = np.fromstring(body.get("pos","0 0 0"),sep=" ")
    wxyz = np.fromstring(body.get("quat","1 0 0 0"),sep=" ")
    rotation = Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix()
    return parent_xyz+parent_rot@shift,parent_rot@rotation


def world_meshes(robot,body,assets,pose,parent=None):
    name = body.get("name")
    xyz,rot = robot.fk(pose,name) if name in robot.chains else fixed_child(*parent,body)
    if name in assets:
        mesh,normals = assets[name]
        color = (167,147,117) if name.startswith("left_") else (127,137,172)
        if name.endswith("ankle_roll_link"):
            color = (165,124,56) if name.startswith("left_") else (86,97,183)
        yield mesh@rot.T+xyz,normals@rot.T,np.broadcast_to(color,(len(mesh),3))
    for child in body.findall("body"):
        yield from world_meshes(robot,child,assets,pose,(xyz,rot))


def render_frame(meshes,pose,direction,sec,speed):
    lateral = np.array([-direction[1],direction[0]])
    forward = np.r_[.22*direction+.976*lateral,.10]
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0.,0.,1.])
    right /= np.linalg.norm(right)
    up = np.cross(right,forward)
    origin = np.r_[pose[:2],0.]
    def project(values):
        delta = values-origin
        return np.column_stack([WIDTH/2+SCALE*(delta@right),HEIGHT-63-SCALE*(delta@up)])

    canvas = np.full((HEIGHT,WIDTH,3),243,dtype=np.uint8)
    origin_progress = float(pose[:2]@direction)
    for tick in range(int((origin_progress-1.4)*4)-1,int((origin_progress+1.4)*4)+2):
        xy = pose[:2]+(tick*.25-origin_progress)*direction
        mark = np.r_[xy,0.]
        cross = np.r_[lateral*.13,0.]
        line = project(np.stack([mark-cross,mark+cross])).astype(int)
        cv2.line(canvas,tuple(line[0]),tuple(line[1]),(168,169,172),1,cv2.LINE_AA)
    axis = project(origin+np.array([[-2.*direction[0],-2.*direction[1],0.],
                                          [2.*direction[0],2.*direction[1],0.]])).astype(int)
    cv2.line(canvas,tuple(axis[0]),tuple(axis[1]),(162,163,166),1,cv2.LINE_AA)
    verts,normals,colors = map(np.concatenate,zip(*meshes))
    visible = normals@forward < 0.
    verts,normals,colors = verts[visible],normals[visible],colors[visible]
    order = np.argsort(verts.mean(1)@forward)[::-1]
    polygons = project(verts.reshape(-1,3)).reshape(-1,3,2).astype(np.int32)
    light = np.array([-.4,-.3,.86])
    shade = .70+.29*np.maximum(0.,normals@light)
    paint = (colors*shade[:,None]).astype(int)
    for i in order:
        cv2.fillConvexPoly(canvas,polygons[i],tuple(paint[i].tolist()),cv2.LINE_AA)
    cv2.rectangle(canvas,(0,0),(WIDTH,34),(29,31,35),-1)
    cv2.putText(canvas,f"{sec:4.1f}s   {speed:.2f} m/s   G1 side view",(11,24),
                cv2.FONT_HERSHEY_SIMPLEX,.6,(240,241,244),1,cv2.LINE_AA)
    return canvas


def preview(trial, kimodo):
    meta = json.loads((trial/"template.json").read_text())
    with np.load(trial/"reference.npz",allow_pickle=False) as motion:
        poses = np.c_[motion["root_trans_offset"],motion["root_rot"],motion["dof"]]
        times = motion["timestamps"]
        fps = float(motion["fps"])
    stop = meta["walk_approach"]["stop_frame"]/fps
    clock = np.arange(0.,stop,.1)
    ids = np.abs(times[:,None]-clock).argmin(axis=0)
    xy = gaussian_filter1d(poses[:,:2],.05*fps,axis=0)
    speed = np.linalg.norm(np.gradient(xy,times,axis=0),axis=1)
    direction = np.subtract(meta["stance_xy"],meta["start_xy"])
    direction /= np.linalg.norm(direction)
    robot = G1(kimodo)
    body,mesh = robot_meshes(kimodo)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    tiles = []
    with tempfile.TemporaryDirectory(dir=trial,prefix=".walk-video-") as scratch:
        video = Path(scratch)/"walk_side_10hz.mp4"
        command = [
            ffmpeg, "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "10", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-profile:v", "baseline", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video),
        ]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
            for i,sec in zip(ids,clock):
                frame = render_frame(world_meshes(robot,body,mesh,poses[i]),poses[i],direction,sec,speed[i])
                encoder.stdin.write(frame.tobytes())
                tiles.append(cv2.resize(frame,(300,230),interpolation=cv2.INTER_AREA))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Could not encode the 10 Hz walking review")
        video.replace(trial/video.name)
    for start in range(0,len(tiles),10):
        row = tiles[start:start+10]
        row.extend([np.zeros_like(row[0])]*(10-len(row)))
        sheet = np.vstack([np.hstack(row[:5]),np.hstack(row[5:])])
        if not cv2.imwrite(str(trial/f"walk_side_review_10hz_{start//10}s.jpg"),sheet):
            raise RuntimeError("Could not save the 10 Hz review sheet")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",type=Path)
    p.add_argument("--kimodo",type=Path,required=True)
    args = p.parse_args()
    preview(args.trial,args.kimodo)
