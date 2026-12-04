"""Instantiate the G1 laptop interaction template and align a Kimodo sample.

Run from the GRAIL root with python -m grail.laptop_data.reference.
World axes are forward, left, up. All stored quaternions are xyzw.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, LinearConstraint, minimize
from scipy.spatial.transform import Rotation, Slerp

from grail.walk_data_tool.export_kimodo_end_frame import load_kinematics
from grail.laptop_data import reuse_walk


class ReferenceQualityError(ValueError):
    """A generated motion cannot be joined without sliding the planted feet."""


# While approaching, bring the upper arm beside the ribs and keep the bent
# forearm at waist height. Joint order follows G1.arm, using radians.
WALK_CARRY = np.deg2rad([18.,-8.,-5.,-14.,0.,-12.,4.])
WALK_PROMPT = ("Walk to the table with natural alternating steps and a small arm swing, "
               "keep the right upper arm close to the ribs and elbow bent with the hand "
               "beside the waist throughout the turn, finish the last step and plant "
               "both feet, pause, then raise the right hand from outside the table edge "
               "to the starting pose while standing still")
PACE_WALK_PROMPT = (
    "Walk toward the table at an unhurried steady pace with equal length left and right steps, "
    "lift each swing foot clearly with a smooth heel-to-toe step, keep the torso upright and the right "
    "forearm beside the waist with a small natural arm swing, make one smooth turn into the stance "
    "with the final steps, settle both feet flat at hip width, then raise the open right hand "
    "from outside the table edge while standing steadily on both feet"
)
STABLE_FRONT_VERSION = "v20-stable-front"
WALK_VERSIONS = {
    "v14": "v14-bounded-raise",
    "v15": "v15-planted-feet",
    "v16": "v16-reference-pace",
    "v17": "v17-grail-guided-strides",
    "v19": "v19-front-facing",
    "v20": STABLE_FRONT_VERSION,
}
FRONT_VERSIONS = {"v19", "v20"}
GUIDED_WALKS = {"v17", *FRONT_VERSIONS}
FRONT_PRESS_YAW_ADJUST_DEG = 15.
LID_EXTENTS = {
    "00006": ((-.220,-.165,-.0046),(.0033,.165,.0046)),
    "00014": ((-.195,-.160,0.),(0.,.160,.008)),
    "00015": ((-.223,-.162,-.007),(.0043,.162,.007)),
}


# base-to-hinge and hinge-to-pinch in the closed lid's frame, metres
ASSETS = {
    "00006": ((.110, 0, .01685), (-.203, -.075, .00220)),
    "00014": ((.0975, 0, .01260), (-.178, -.075, .00254)),
    "00015": ((.110, 0, .01785), (-.206, -.075, .00155)),
}
# On the actual SONIC USD, the index and middle distal hulls have identical
# geometry, 57 mm apart. The support plane passes across both pads.
PAD_CONTACT = {
    "00006": (.712868, [.10954103,.06098924,-.00060334], [.14429804,.07614873,.02912650]),
    "00014": (.707230, [.10934612,.06125779,-.00060334], [.14518321,.07608246,.02912650]),
    "00015": (.716915, [.10967984,.06079592,-.00060334], [.14372127,.07622355,.02940869]),
}
PAIR_HALF_WIDTH = np.array([0.,0.,.0285])
PINCH_NORMAL = np.array([.5,-.866025403784,0.])
# Keep the index pad inboard of the free rim as its two joints curl.
# The middle and index contacts were 38 mm and 0.1 mm inside in v11.
FIRST_GRASP_INSET = {"00006":.007,"00014":.009,"00015":.008}
FIRST_GRASP_YAW = 36.
FIRST_GRASP_ROLL = -1.
FIRST_GRASP_STAGES = frozenset(("walk","pregrasp","preshape","align","engage",
                                "pinch","settle","rotate","low","release"))
# First-support travel and actual wrist-frame material points. Independently
# solve each distal USD hull against the asset's finite convex lid surface.
# The 0.22 mm display clearance allows for FK and mesh rounding.
FIRST_PAD_SUPPORT = {
    "00006": ((.7105120,[.1094598,.0611016,.0005067]),
              (.7146522,[.1441743,.0762538,.0274160]),
              (.7032085,[.1448497,.0754652,-.0310142])),
    "00014": ((.7033184,[.1092098,.0614436,.0005067]),
              (.7093586,[.1440310,.0756073,.0257798]),
              (.6963485,[.1459186,.0753767,-.0310142])),
    "00015": ((.7127712,[.1095377,.0609939,.0005067]),
              (.7198697,[.1433550,.0763041,.0274160]),
              (.7083780,[.1441838,.0755974,-.0312202])),
}
# Support point between the two fully extended fingers, on the dorsal faces
# of the runtime USD convex hulls; the palmar (+Y) side is up on the return.
PRESS_NORMAL = np.array([-.309016994375, .951056516295, 0.])
PRESS = np.array([.21658207,-.00888253,.00214591])
# Dorsal support vertices of the SONIC distal hull in distal-link coordinates.
# Support-height error against the full collider is below 0.09 mm over the
# pitch/roll range of this press, including measured finger deflection.
DORSAL_SURFACE = .001*np.array([
    [-1.216,-6.894,12.900],[51.604,-4.274,1.058],[23.363,-8.775,.050],
    [40.022,-6.305,10.204],[9.887,-8.702,.050],[49.069,-4.841,7.533],
    [26.527,-7.937,8.784],[38.556,-7.180,.050],[51.059,-4.415,5.300],
    [17.403,-8.538,5.787],[32.002,-7.949,4.391],[42.718,-6.292,6.610],
    [46.446,-5.686,.050],[17.071,-8.911,1.160],[32.436,-7.581,8.231],
    [12.257,-8.660,3.500],[24.648,-8.522,4.564],[44.958,-5.584,9.208],
    [29.414,-8.344,.050],[37.499,-7.054,7.571],[47.495,-5.408,4.840],
    [48.586,-5.201,.050]])
FINGER_NAMES = [f"right_hand_{s}_joint" for s in
                ("index_0","index_1","middle_0","middle_1","thumb_0","thumb_1","thumb_2")]
PRESS_LOAD = {"drive":.42,"lower":.67,"finish":.90,"closed":1.,"hold":1.,"lift":.15}
HUMAN_REFERENCE = {
    "filename": "00821581203755e24f5118bd8e80c30c.mp4",
    "sha256": "149c8a79ed2bab5da75121e44d61be30385df5edfff479de335478bb8620c5b0",
    "fps": 30., "frame_count": 288,
    "timing_note": "Representative frames of the two separate contacts. The residual "
                   "angle is a robot clearance target, not a monocular angle measurement.",
    "stage_times_s": dict(pregrasp=0.,preshape=.93,align=1.40,engage=1.60,
        pinch=1.97,settle=2.23,rotate=2.83,low=3.53,release=4.47,withdraw=4.97,
        clear=5.40,turn=6.30,turned=6.95,above=7.33,brush=7.48,outside=7.60,
        load=7.72,drive=7.90,lower=7.96,finish=8.02,closed=8.07,
        hold=8.23,lift=8.57,leave=9.57),
}
ALTERNATE_REFERENCE = {
    "filename": "97d6af1ad0acb1682fe7219dfae41032.mp4",
    "sha256": "717b75d1cd43de6e1aa67faf8ffb83bbddbccac36134356f0263fcf875aa2cf3",
    "fps": 30., "frame_count": 613,
    "timing_note": "Longer demonstration of the same release, unloaded palm-up turn, "
                   "and separate two-finger press. Times identify representative frames.",
    "stage_times_s": dict(pregrasp=0.,preshape=1.97,align=2.83,engage=3.43,
        pinch=4.00,settle=4.73,rotate=5.97,low=8.33,release=11.17,withdraw=11.73,
        clear=13.03,turn=14.77,turned=15.93,above=16.83,brush=17.03,outside=17.23,
        load=17.43,drive=18.00,lower=18.18,finish=18.37,
        closed=18.53,hold=18.77,lift=19.10,leave=20.40),
}
RELEASE_PHASE = {"turn": .5, "turned": 1., "above": 1., "brush": 1., "outside": 1.,
                 "load": 1., "drive": 1., "lower":1., "finish":1.,
                 "closed": 1., "hold": 1., "lift": 1., "leave": 1.}
PROMPT = ("The robot stands at the table, spreads its right thumb, index and middle "
          "fingers, and grasps the free upper rim of the laptop with the thumb inside "
          "and two fingers outside. It lowers the lid partway, stops and holds it ajar. "
          "The right hand opens and pulls completely away. With daylight between the "
          "hand and the cover, it turns the palm up. The extended index and middle "
          "fingers return together, settle both fingertips before pushing, and press the lid fully shut with the "
          "backs of the fingers, then lift off.")

EASY_PROMPT = ("Stand centered and balanced with both feet planted and the left hand relaxed. "
               "Reach forward with the open right hand, wrap the thumb inside the screen rim "
               "and close the index and middle fingers on the cover outside. "
               "Keeping the same grip, lower the screen in one smooth stroke, following its "
               "arc with the wrist and elbow. Pause with the lid nearly shut. Draw the thumb "
               "out toward the body as the outside fingers finish lowering the rim, "
               "pull the hand clear and only then spread the fingers in the air.")
INTERACTION_PROFILES = ("legacy", "easy_v1", "easy_v2", "easy_v3", "easy_v6")
EASY_PHASES = ("approach", "pinch", "downstroke", "near_closed_hold", "withdrawal", "air_open")
EASY_HUMAN = dict(filename="34e9869543125c04a445770e4efc3c13.mp4",
    sha256="f9e76df57d625713368a31d8b514d502c6e4ff489706228f76cc4105dcb49935",
    fps=30.,frame_count=198,
    stage_times_s=dict(pregrasp=0.,preshape=1.13,align=1.60,engage=1.73,pinch=2.,
        settle=2.17,rotate=2.80,low=3.27,near_closed_hold=3.80,withdraw=4.73,
        thumb_clear=5.03,closed=5.13,clear=5.33,air_open=5.47,leave=6.40))
EASY_HUMAN_ALT = dict(filename="a86941c45ce5003309bc009cc71c014a.mp4",
    sha256="df1f03f3bc921293898ff6f134c77fbb8ab7693798730ba64c4041703ce3a64e",
    fps=30.,frame_count=183,
    stage_times_s=dict(pregrasp=0.,preshape=1.67,align=2.27,engage=2.53,pinch=2.87,
        settle=3.,rotate=3.43,low=3.67,near_closed_hold=3.93,withdraw=4.60,
        thumb_clear=4.80,closed=4.93,clear=5.,air_open=5.13,leave=5.93))


def easy_stages(theta, travel, interaction):
    # All offsets are in the rotating lid frame. Negative x goes toward the
    # operator. Once the thumb slides beyond the edge, the farther-inboard
    # middle pad can finish the stroke without returning the hand.
    near = np.deg2rad(8.)
    straight = [0.,0.,0.]
    rows = [
        ("pregrasp",theta,[-.060,-.035,.040],0.,0),
        ("preshape",theta,[-.048,-.010,.014],0.,0),
        ("align",theta,[-.008,0.,.002],0.,0),
        ("engage",theta,straight,0.,0),
        ("pinch",theta,straight,travel,1),
        ("settle",theta,straight,travel,1),
        ("rotate",theta*.59,straight,travel,1),
        ("low",np.deg2rad(21.),straight,travel,1),
        ("near_closed_hold",near,straight,travel,1),
        ("withdraw",near,straight,travel,1),
        ("thumb_clear",np.deg2rad(3.),[-.026,-.003,0.],travel,1),
        ("closed",0.,[-.039,-.005,0.],travel,1),
        ("clear",0.,[-.066,-.010,.012],travel,0),
        ("air_open",0.,[-.091,-.015,.030],travel,0),
        ("spread",0.,[-.127,-.029,.071],0.,0),
        ("leave",0.,[-.134,-.034,.080],0.,0),
    ]
    times = dict(EASY_HUMAN["stage_times_s"],thumb_clear=5.04,closed=5.23,clear=5.42,air_open=5.57,spread=6.12)
    if interaction in ("easy_v2","easy_v3"):
        times.update(rotate=2.65, low=2.98, near_closed_hold=3.40, withdraw=4.10,
                     thumb_clear=4.40, closed=4.60, clear=4.80, air_open=4.97, spread=5.50, leave=5.80)
    if interaction in ("easy_v3","easy_v6"):
        # A shorter, slightly outboard air retreat accommodates a flexed
        # elbow while keeping every digit clear of the rim when it opens.
        rows[-2] = ("spread",0.,[-.106,-.041,.081],0.,0)
        rows[-1] = ("leave",0.,[-.111,-.049,.095],0.,0)
        times.update(rotate=2.70, low=3.07, near_closed_hold=3.53, withdraw=4.18,
                     thumb_clear=4.48, closed=4.68, clear=4.88, air_open=5.05, spread=5.58, leave=5.88)
    if interaction == "easy_v6":
        # Slide out nearly parallel to the closed base before lifting or
        # opening. Keep the middle pad loaded through the closed keyframe.
        rows[-4:] = [
            ("clear",0.,[-.089,-.012,.004],travel,0),
            ("air_open",0.,[-.112,-.023,.017],travel,0),
            ("spread",0.,[-.124,-.041,.066],0.,0),
            ("leave",0.,[-.130,-.047,.080],0.,0),
        ]
        times.update(preshape=1.03, align=1.51, engage=1.68, pinch=1.96, settle=2.15,
                     rotate=2.90, low=3.40, near_closed_hold=3.85, withdraw=4.42,
                     thumb_clear=4.80, closed=5.02, clear=5.34, air_open=5.53,
                     spread=6.03, leave=6.24)
    return [(s,times[s],a,p,c,h) for s,a,p,c,h in rows], times


def easy_hand_goal(asset, free_pitch=0.):
    orient, pad, normal, pair = hand_goal(asset,0.,first_grasp=1.)
    return Rotation.from_euler("y",free_pitch,degrees=True).as_matrix()@orient, pad, normal, pair


def free_wrist_pitch(stage, interaction):
    if interaction == "easy_v6":
        return {"air_open":3., "spread":13., "leave":16.}.get(stage,0.)
    if interaction == "easy_v3":
        return {"air_open":8., "spread":20., "leave":24.}.get(stage,0.)
    if interaction == "easy_v2":
        return {"air_open":7., "spread":16., "leave":18.}.get(stage,0.)
    return 0.


PRESS_PROFILES = {
    # First touch and moving press roll (degrees); extra shared inset (m).
    "balanced": (3.0,4.0,.0004),
    "shallow": (2.2,3.0,.0002),
    "steeper": (3.9,5.0,.0006),
}


def press_roll(stage, profile):
    seat, drive, _ = PRESS_PROFILES[profile]
    if stage in ("drive","lower","finish","closed","hold","lift","leave"):
        return drive+2.5*PRESS_LOAD.get(stage,0.)
    return seat


def dorsal_support(normal, proximal, distal, side):
    joint = np.array([.1192,-.0046,side*.0285])
    joint += Rotation.from_euler("z",proximal).apply([.0458,0.,0.])
    bend = Rotation.from_euler("z",proximal+distal)
    idx = np.argmin(DORSAL_SURFACE@bend.inv().apply(normal))
    return joint+bend.apply(DORSAL_SURFACE[idx])


def loaded_fingers(load):
    # Open motor target; the v9 source-friction fixture still measured
    # significant flexion at low angles, especially at the index knuckle.
    return np.array([.182*load,.035*np.sqrt(load),.135*load,.038*np.sqrt(load)])


def hand_goal(asset, phase, roll_degrees=0., load=0., first_grasp=0., press_yaw_adjust=0.):
    _, thumb, index = PAD_CONTACT[asset]
    pair = np.array(index)-PAIR_HALF_WIDTH
    pinch = .5*(np.array(thumb)+pair)
    def frame(normal, edge, yaw):
        return Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ np.stack(
            [np.cross(edge,normal),edge,normal])
    edge = np.array([0.,0.,1.])
    tip_roll = np.deg2rad(FIRST_GRASP_ROLL*first_grasp)
    pinch_normal = np.cos(tip_roll)*PINCH_NORMAL-np.sin(tip_roll)*edge
    grasp_edge = edge-(edge@pinch_normal)*pinch_normal
    grasp_edge /= np.linalg.norm(grasp_edge)
    grasp = frame(pinch_normal,grasp_edge,48.+first_grasp*(FIRST_GRASP_YAW-48.))
    roll = np.deg2rad(roll_degrees)
    pitch = np.deg2rad(18.+12.*load)
    press_normal = np.cos(roll)*np.array([-np.sin(pitch),np.cos(pitch),0.])-np.sin(roll)*edge
    press_edge = -edge + press_normal*press_normal[2]
    press_edge /= np.linalg.norm(press_edge)
    press = frame(press_normal,press_edge,40.)
    if phase==0.:
        return grasp,pinch,pinch_normal,pair
    twist = Rotation.from_euler("z",press_yaw_adjust*phase,degrees=True).as_matrix()
    if phase==1.:
        effective = PRESS.copy()
        if load>0.:
            i0,i1,m0,m1 = loaded_fingers(load)
            points = [dorsal_support(press_normal,i0,i1,1),dorsal_support(press_normal,m0,m1,-1)]
            # Adjust only the normal coordinate. This preserves the target
            # patch when the supporting point moves across a mesh facet.
            effective += press_normal*((np.mean(points,axis=0)-PRESS)@press_normal)
        return twist@press,effective,press_normal,effective
    # Retain the demonstrated direction of the unloaded turnover. Selecting
    # a shortest arc directly to a biased near-half-turn can flip its sign.
    neutral = frame(PRESS_NORMAL,-edge,40.)
    turn = Slerp([0.,1.],Rotation.from_matrix([grasp,neutral]))(phase)
    bias = Rotation.from_rotvec(phase*Rotation.from_matrix(neutral.T@press).as_rotvec())
    rot = (turn*bias).as_matrix()
    # No object contact while interpolating between these wrist frames.
    return twist@rot,(1.-phase)*pinch+phase*PRESS,rot[2],(1.-phase)*pair+phase*PRESS


def operating_stance(robot, asset, hinge, grip, stages, profile, vary, front=False, interaction="legacy"):
    targets = []
    checked = {"preshape", "pinch", "rotate", "low", "above", "outside", "closed"}
    if front:
        checked.update(("withdraw","turn","turned"))
    if interaction != "legacy":
        checked.update(("near_closed_hold","air_open","leave"))
    for name, _, angle, offset, _, _ in stages:
        if name not in checked:
            continue
        if interaction != "legacy":
            orient, pad, _, _ = easy_hand_goal(asset,free_wrist_pitch(name,interaction))
        else:
            orient, pad, _, _ = hand_goal(asset,RELEASE_PHASE.get(name,0.),press_roll(name,profile),
                                          PRESS_LOAD.get(name,0.),float(name in FIRST_GRASP_STAGES),
                                          FRONT_PRESS_YAW_ADJUST_DEG if front else 0.)
        lid = Rotation.from_euler("y",angle)
        targets.append((hinge+lid.apply(grip+offset), lid.as_matrix()@orient, pad))
    candidates = [(-.49,-.31,35),(-.52,-.31,40),(-.47,-.36,45),(-.46,-.31,20),
                  (-.49,-.26,25),(-.51,-.36,45),(-.46,-.36,35),(-.46,-.42,60),
                  (-.46,-.25,20),(-.49,-.30,40),(-.50,-.27,30),(-.45,-.33,30)]
    if front:
        # Adjust reach depth for desk height and hinge angle. The pelvis
        # remains centered on the laptop and faces straight into the table.
        candidates = [(x,0.,0.) for x in (-.55,-.57,-.53,-.59,-.51,-.61,-.49)]
    best = None
    for x, y, heading in candidates if vary or front else candidates[:1]:
        xy = hinge[:2]+[x, y]
        yaw = np.deg2rad(heading)
        q = robot.standing(xy, yaw)
        errors = []
        for point, target, pad in targets:
            q = robot.reach(q, point, target, pad)
            if front:
                q = robot.reach(q, point, target, pad)
            pos, rot = robot.fk(q, "right_wrist_yaw_link")
            errors.append((np.linalg.norm(pos+rot@pad-point),
                           Rotation.from_matrix(target.T@rot).magnitude()))
        position, angle = np.max(errors, axis=0)
        score = position + .08*angle
        if best is None or score < best[0]:
            best = score, xy, yaw, [float(position), float(angle)]
        if score < .0015:
            break
    return best[1:]


def distal_point(point, at_contact, travel, thumb):
    """Track a material point on the moving USD distal convex collider."""
    first, last = (-.7, -.7) if thumb else (1., 1.5)
    origin = np.array([.0645, .0163, 0.] if thumb else [.1192, -.0046, .0285])
    knuckle = np.array([0., .0458, 0.] if thumb else [.0458, 0., 0.])
    joint = lambda c: origin + Rotation.from_euler("z", first*c).apply(knuckle)
    at_rest = Rotation.from_euler("z", -(first+last)*at_contact).apply(point-joint(at_contact))
    return joint(travel) + Rotation.from_euler("z", (first+last)*travel).apply(at_rest)


class G1:
    """Read the official G1 kinematic chains and joint limits from Kimodo MJCF."""

    def __init__(self, repo, interaction="legacy"):
        xml = ET.parse(repo / "kimodo/assets/skeletons/g1skel34/xml/g1.xml")
        classes = {node.get("class"): node.find("joint") for node in
                   xml.findall(".//default[@class]") if node.find("joint") is not None}
        self.chains = {"pelvis": []}
        pelvis = xml.find(".//worldbody/body[@name='pelvis']")
        self.names = [j.get("name") for j in pelvis.iter("joint")]
        self.bounds = [None] * len(self.names)
        for body in pelvis.iter("body"):
            for child in body.findall("body"):
                joint = child.find("joint")
                if joint is None:
                    continue
                defaults = classes.get(joint.get("class"))
                attrs = {} if defaults is None else dict(defaults.attrib)
                attrs.update(joint.attrib)
                axis = np.fromstring(attrs["axis"], sep=" ")
                pos = np.fromstring(child.get("pos", "0 0 0"), sep=" ")
                quat = np.fromstring(child.get("quat", "1 0 0 0"), sep=" ")
                rot = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
                index = self.names.index(joint.get("name"))
                self.bounds[index] = np.fromstring(attrs["range"], sep=" ")
                self.chains[child.get("name")] = self.chains[body.get("name")] + [
                    (index, pos, rot, axis)]
        if len(self.names) != 29:
            raise ValueError("Expected the G1 29-DoF model")
        self.arm = [i for i, name in enumerate(self.names)
                    if name.startswith("right_") and any(
                        part in name for part in ("shoulder", "elbow", "wrist"))]
        self.waist = [self.names.index(f"waist_{axis}_joint") for axis in ("yaw","roll","pitch")]
        self.upper = self.arm+self.waist
        self.upper_limits = np.array(self.bounds)[self.upper].T
        self.upper_limits[:,3:] = np.deg2rad([[5.,-65.,-55.,-55.,-25.,-15.,-8.],
                                              [115.,65.,55.,55.,25.,15.,25.]])
        if interaction in ("easy_v3","easy_v6"):
            self.upper_limits[0,3] = np.deg2rad(20.)

    def fk(self, q, link):
        pos = q[:3].copy()
        rot = Rotation.from_quat(q[3:7]).as_matrix()
        for i, offset, rest, axis in self.chains[link]:
            pos += rot @ offset
            rot = rot @ rest @ Rotation.from_rotvec(axis * q[7 + i]).as_matrix()
        return pos, rot

    def standing(self, xy, yaw=0.):
        q = np.zeros(36)
        q[:2] = xy
        q[3:7] = Rotation.from_euler("z", yaw).as_quat()
        for side in ("left", "right"):
            for joint, angle in (("hip_pitch", -.22), ("knee", .44),
                                 ("ankle_pitch", -.22), ("elbow", .60),
                                 ("shoulder_roll", .14 if side == "left" else -.14)):
                q[7 + self.names.index(f"{side}_{joint}_joint")] = angle
        q[7 + self.names.index("waist_pitch_joint")] = .13
        q[7 + self.names.index("left_shoulder_pitch_joint")] = .26
        q[2] = .035 - self.fk(q, "left_ankle_roll_link")[0][2]
        return q

    def reach(self, q, point, orient, pad, motion_bounds=None, waist_reference=(0.,0.,.13)):
        indices = 7 + np.array(self.upper)
        initial = q[indices].copy()
        rest = np.deg2rad([-35., -12., 10., 55., 0., 0., 0.])

        def residual(angles):
            q[indices] = angles
            pos, rot = self.fk(q, "right_wrist_yaw_link")
            return np.r_[pos + rot @ pad - point,
                         .083 * Rotation.from_matrix(orient.T @ rot).as_rotvec(),
                         .003 * (angles[:7] - rest), .009*(angles[7:]-waist_reference),
                         .002 * (angles - initial)]

        bounds = self.upper_limits.copy()
        if motion_bounds is not None:
            bounds[0] = np.maximum(bounds[0],motion_bounds[0])
            bounds[1] = np.minimum(bounds[1],motion_bounds[1])
        result = least_squares(residual, np.clip(initial, *bounds), bounds=bounds, max_nfev=100)
        q[indices] = result.x
        return q


def _capsule(start, end, radius):
    count = max(2, int(np.ceil(np.linalg.norm(np.subtract(end,start))/.012))+1)
    return np.linspace(start,end,count), np.full(count,radius+.006)


_open_capsules = [
    _capsule([.005,-.003,0.],[.125,-.003,0.],.049),
    _capsule([.065,.011,0.],[.065,.114,0.],.016),
    *[_capsule([.119,-.005,z],[.217,-.005,z],.017) for z in [-.0285,.0285]],
]
OPEN_HAND_POINTS, OPEN_HAND_RADII = [np.concatenate(part) for part in zip(*_open_capsules)]


def walk_scene(meta):
    low, high = np.array(LID_EXTENTS[meta["asset"]])
    height = meta["base"][2]
    return (np.array(meta["hinge"]), Rotation.from_euler("y",meta["angles"][0]).as_matrix(),
            low, high, np.array([-.16,-.65,height-.04]), np.array([.44,.65,height]))


def walk_clearances(robot, poses, scene):
    """Metres of conservative open-hand/forearm clearance to desk and lid."""
    hinge,lid,lo,hi,table_lo,table_hi = scene
    wrist=poses[:,:3].copy()
    rot=Rotation.from_quat(poses[:,3:7]).as_matrix()
    for i,offset,rest,axis in robot.chains["right_wrist_yaw_link"]:
        wrist += rot@offset
        rot = rot@rest@Rotation.from_rotvec(poses[:,7+i,None]*axis).as_matrix()
        if i==robot.arm[3]:
            elbow=wrist.copy()
    forearm = np.linspace(elbow,wrist,18,axis=1)
    points = np.concatenate([OPEN_HAND_POINTS@rot.transpose(0,2,1)+wrist[:,None,:],forearm],axis=1)
    radii = np.r_[OPEN_HAND_RADII,np.full(18,.038)]
    def distance(p,low,high):
        outside = np.maximum(low-p,p-high)
        signed = np.linalg.norm(np.maximum(outside,0.),axis=2)+np.minimum(outside.max(axis=2),0.)
        return (signed-radii).min(axis=1)
    return np.column_stack([distance(points,table_lo,table_hi),distance((points-hinge)@lid,lo,hi)])


def walk_plan(robot, meta, ready):
    """Author the planted arm raise and choose its outboard intermediate pose."""
    pre = meta["frames"][meta["stages"].index("pregrasp")]
    stop = pre-round(1.4*meta["fps"])
    mid = (stop+pre)//2
    arm = 7+np.array(robot.arm)
    carry = robot.standing(meta["stance_xy"],meta["stance_yaw"])
    carry[arm] = WALK_CARRY
    scene = walk_scene(meta)
    best = None
    # These offsets move the elbow outboard before the open hand crosses the
    # near desk edge. Evaluate each route at this desk height and lid angle.
    for degrees in [(10,-16,-24,-13),(4,-14,-30,4),(10,-24,-36,-10),
                    (0,-16,-24,0),(6,-28,-35,-10),(10,-30,-24,-13)]:
        middle = .5*(carry+ready)
        middle[arm[:4]] += np.deg2rad(degrees)
        route = PchipInterpolator([stop-1,stop,mid,pre,pre+1],
                                  [carry,carry,middle,ready,ready],axis=0)
        poses = route(np.linspace(stop,pre,23))
        gap = walk_clearances(robot,poses,scene).min()
        score = min(gap,.055)-.00009*np.linalg.norm(degrees)
        if best is None or score>best[0]:
            best = score,middle,gap
    return dict(stop_frame=stop, raise_mid_frame=mid, pregrasp_frame=pre,
                carry_qpos=carry.tolist(), raise_mid_qpos=best[1].tolist(),
                raise_proxy_clearance_m=float(best[2]))


def read_walk_guide(path):
    with np.load(path, allow_pickle=False) as data:
        poses, times = data["qpos_xyzw"], data["timestamps"]
        if (poses.shape != (len(times), 36) or len(times) < 8 or times[0] != 0.
                or not np.isfinite(poses).all() or not np.all(np.diff(times) > 0)):
            raise ValueError(f"Invalid GRAIL walking guide at {path}")
        distance = np.linalg.norm(poses[-1, :2]-poses[0, :2])
        if distance < .5:
            raise ValueError(f"GRAIL walking guide is too short at {path}")
        meta = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    motion=str(data["source_motion"]), source_sha256=str(data["motion_sha256"]),
                    distance_m=float(distance), duration_s=float(times[-1]))
    return poses, times, meta


def select_walk_guide(path, distance, turn):
    path = path.resolve()
    if path.suffix != ".json":
        return read_walk_guide(path)[2]
    contents = path.read_bytes()
    library = json.loads(contents)["guides"]
    if not library:
        raise ValueError(f"Empty GRAIL walk guide library at {path}")

    def score(entry):
        turn_error = (entry["turn_deg"]-turn+180.)%360.-180.
        error = ((entry["distance_m"]-distance)/.50)**2 + (turn_error/45.)**2
        return error,entry["file"]

    chosen = min(library,key=score)
    _,_, guide = read_walk_guide(path.parent/chosen["file"])
    if guide["sha256"] != chosen["sha256"]:
        raise ValueError(f"GRAIL guide changed since library export: {guide['path']}")
    guide.update(library_sha256=hashlib.sha256(contents).hexdigest(),library_entry=chosen["file"])
    return guide


def guided_walk_keyframes(robot, meta, start, carry, last_walk):
    source, clock, _ = read_walk_guide(Path(meta["grail_walk_guide"]["path"]))
    source_delta = source[-1, :2]-source[0, :2]
    target_delta = carry[:2]-start[:2]
    turn = np.arctan2(target_delta[1],target_delta[0])-np.arctan2(source_delta[1],source_delta[0])
    rotate = Rotation.from_euler("z", turn)
    scale = np.linalg.norm(target_delta)/np.linalg.norm(source_delta)
    frames = np.arange(round(.28*meta["fps"]), last_walk-round(.15*meta["fps"]),
                       max(1,round(.31*meta["fps"])))
    u = frames/meta["walk_approach"]["stop_frame"]
    times = u*clock[-1]
    guide = PchipInterpolator(clock, source[:, 7:], axis=0)(times)
    positions = PchipInterpolator(clock, source[:, :3], axis=0)(times)
    positions[:, :2] = start[:2] + scale*rotate.apply(
        np.c_[positions[:, :2]-source[0, :2], np.zeros(len(positions))])[:, :2]
    # Fit the change in heading relative to the source around the same
    # sampled path. Preserve the source roll and pitch in between.
    rotation = rotate*Rotation.from_quat(source[:, 3:7])
    yaw = rotation.as_euler("xyz")[:, 2]
    corrections = np.unwrap([meta["start_yaw"]-yaw[0], meta["stance_yaw"]-yaw[-1]])
    ease = u*u*(3.-2.*u)
    offset = corrections[0]+ease*(corrections[1]-corrections[0])
    corrected = Rotation.from_euler("z",offset)*Slerp(clock,rotation)(times)
    positions[:, 2] += (1.-ease)*(start[2]-source[0,2])+ease*(carry[2]-source[-1,2])
    # Keep the recorded arm swing until the approach enters the desk area.
    # The native Kimodo raised hand constraints take over after standing.
    fade = np.clip((u-.62)/.29,0.,1.)
    fade *= fade*(3.-2.*fade)
    arm = np.array(robot.arm)
    guide[:, arm] += fade[:, None]*(carry[7+arm]-guide[:, arm])
    return np.column_stack([positions, corrected.as_quat(), guide]), frames.tolist()


def walk_arm_constraints(robot, meta, start_pose, ready):
    plan = meta["walk_approach"]
    stop, mid, pre = [plan[k] for k in ("stop_frame","raise_mid_frame","pregrasp_frame")]
    carry = np.array(plan["carry_qpos"])
    middle = np.array(plan["raise_mid_qpos"])
    n = meta["overlap_frames"]
    full_frames = [0,stop-n,stop,mid,pre,pre+n-1]
    full_poses = np.stack([start_pose,carry,carry,middle,ready,ready])
    if "grail_walk_guide" in meta:
        guide, guide_frames = guided_walk_keyframes(robot,meta,start_pose,carry,stop-n)
        full_poses = np.vstack([full_poses[:1],guide,full_poses[1:]])
        full_frames = [0,*guide_frames,*full_frames[1:]]
        meta["walk_approach"]["grail_guide_frames"] = guide_frames
    # Kimodo's right-hand mask constrains the wrist rotation and both G1
    # hand-chain positions. Its implicit root/heading samples must follow
    # the actual fan approach, in the walk-start frame after conversion.
    start = np.array(meta["start_xy"])
    path = np.array(meta["stance_xy"])-start
    turn = np.arctan2(np.sin(meta["stance_yaw"]-meta["start_yaw"]),
                      np.cos(meta["stance_yaw"]-meta["start_yaw"]))
    arm = 7+np.array(robot.arm)
    ee_frames, ee_poses = [], []
    walk_hand_guides = [] if "grail_walk_guide" in meta else [
        (.32,[7,-9,0,35,0,-3,0]),(.56,[13,-9,-5,12,0,-8,2]),
        (.74,[18,-8,-5,-8,0,-12,4]),(.90,np.rad2deg(WALK_CARRY))]
    for u, angles in walk_hand_guides:
        progress = u*u*(3.-2.*u)
        blend = np.clip((u-.40)/.60,0.,1.)
        yaw = meta["start_yaw"]+turn*blend*blend*(3.-2.*blend)
        pose = robot.standing(start+progress*path,yaw)
        pose[arm] = np.deg2rad(angles)
        ee_frames.append(round(u*(stop-n)))
        ee_poses.append(pose)
    # Hand-only guides on either side of the midpoint keep the lift clear
    # while Kimodo supplies the natural shoulder, torso and planted feet.
    route = PchipInterpolator([stop-1,stop,mid,pre,pre+1],
                              [carry,carry,middle,ready,ready],axis=0)
    for frame in [(stop+mid)//2,(mid+pre)//2]:
        ee_frames.append(frame)
        ee_poses.append(route(frame))
    return full_poses, full_frames, np.stack(ee_poses), ee_frames


def template(args, g1):
    rng = np.random.default_rng(args.seed)
    walk = args.mode == "walk_close"
    walk_version = getattr(args, "walk_version", "v14")
    front = walk_version in FRONT_VERSIONS
    interaction = getattr(args,"interaction_profile","legacy")
    easy = interaction != "legacy"
    press_yaw_adjust = FRONT_PRESS_YAW_ADJUST_DEG if front else 0.
    base = np.r_[rng.uniform(-.05, .05, 2), rng.uniform(.70, .80)] if walk else np.array([0., 0., .75])
    theta = np.deg2rad(rng.uniform(60, 90) if walk else 75.)
    hinge = base + ASSETS[args.asset][0]
    inset = np.array([FIRST_GRASP_INSET[args.asset],0.,0.])
    grip = np.array(ASSETS[args.asset][1])
    travel, thumb, index = PAD_CONTACT[args.asset]
    walk_sec = 0.
    low = np.deg2rad(20.)
    center = [0.,0.,0.]
    surface = {"00006":.00213,"00014":.00254,"00015":.00183}[args.asset]
    # Both pads land inside the free rim on the second press. A millimetre
    # of normal allowance unloads the pads on the closed hard stop.
    profile = os.environ.get("LAPTOP_PRESS_PROFILE","balanced")
    if profile not in PRESS_PROFILES:
        raise ValueError(f"Unknown LAPTOP_PRESS_PROFILE {profile}")
    seat_roll, drive_roll, extra = PRESS_PROFILES[profile]
    # Rotate about the middle pad. This lowers the index by 57*sin(roll) mm
    # relative to it, compensating the measured load imbalance on a free lid.
    seat_inset = PAIR_HALF_WIDTH[2]*np.sin(np.deg2rad(seat_roll))+extra
    rest = [.036,.022,surface-.00065]
    source_times = HUMAN_REFERENCE["stage_times_s"]
    robot_times = dict(source_times,drive=7.94,lower=8.17,finish=8.43,closed=8.67,
                       hold=9.00,lift=9.38,leave=9.93)
    poses_by_stage = [
        ("pregrasp",theta,[-.060,-.035,.040],0.,0),
        ("preshape",theta,[-.048,-.010,.014],0.,0),
        ("align",theta,[-.008,0.,.002],0.,0),
        ("engage",theta,center,0.,0),
        ("pinch",theta,center,travel,1),
        ("settle",theta,center,travel,1),
        ("rotate",theta*.60,center,travel,1),
        ("low",low,center,travel,1),
        ("release",low,center,travel,0),
        ("withdraw",low,[-.060,-.020,.008],travel*.12,0),
        ("clear",low,[-.085,-.045,.032],0.,0),
        ("turn",low,[-.060,-.068,.075],0.,0),
        ("turned",low,[-.032,-.020,.055],0.,0),
        ("above",low,[.036,.022,surface+.010],0.,0),
        ("brush",low,[.036,.022,surface+.0045],0.,0),
        ("outside",low,[.036,.022,surface-seat_inset*.35],0.,1),
        ("load",np.deg2rad(18.),[.036,.022,surface-seat_inset],0.,1),
        ("drive",np.deg2rad(10.),[.036,.022,surface-.00040],0.,1),
        ("lower",np.deg2rad(6.),[.036,.022,surface-.00050],0.,1),
        ("finish",np.deg2rad(2.),[.036,.022,surface-.00065],0.,1),
        ("closed",0.,rest,0.,1),
        ("hold",0.,rest,0.,1),
        ("lift",0.,[.020,-.002,.040],0.,0),
        ("leave",0.,[-.060,-.075,.070],0.,0),
    ]
    # The second press and the free turnover use the established world
    # contact patch. Undo the first-stage inset after pulling out the thumb.
    stages = [(s,robot_times[s],angle,(np.array(offset)-inset*int(s not in FIRST_GRASP_STAGES)).tolist(),opening,contact)
              for s,angle,offset,opening,contact in poses_by_stage]
    if easy:
        stages,robot_times = easy_stages(theta,travel,interaction)
    frames, poses, labels, angles, offsets, fingers, contacts = [], [], [], [], [], [], []
    reused = getattr(args,"reused_walk",None)
    if reused:
        old = reuse_walk.check_scene(reused,args.asset,args.seed,base,theta,args.fps)
        stance = np.asarray(old["stance_xy"])
        final_yaw = old["stance_yaw"]
        stance_error = [0.,0.]
    else:
        stance, final_yaw, stance_error = operating_stance(g1,args.asset,hinge,grip,stages,profile,walk,front,interaction)
    start = stance.copy()
    yaw = final_yaw
    if reused:
        start, yaw = np.asarray(old["start_xy"]), old["start_yaw"]
        walk_sec = old["walk_approach"]["pregrasp_frame"]/args.fps
        walk_guide = old["grail_walk_guide"]
        nominal_pace = old["walk_approach"]["nominal_pace_m_s"]
    elif walk:
        distance = np.sqrt(rng.uniform(1., 4.))
        direction = np.deg2rad(rng.uniform(-75, 75))
        start -= distance * np.array([np.cos(direction), np.sin(direction)])
        yaw = direction + np.deg2rad(rng.uniform(-6, 6))
        # The 300 GRAIL walks have a median moving pelvis speed of .484 m/s.
        # The v14 native samples averaged .668 m/s on the first ten paired seeds.
        nominal_pace = .46 if walk_version in {"v16",*GUIDED_WALKS} else .64
        travel_s = distance / nominal_pace + .55
        if walk_version in GUIDED_WALKS:
            walk_guide = select_walk_guide(args.walk_guide,distance,np.rad2deg(final_yaw-yaw))
            travel_s = max(travel_s, walk_guide["duration_s"]*distance/walk_guide["distance_m"])
        walk_sec = travel_s + round(1.4*args.fps)/args.fps
    q = g1.standing(stance, final_yaw)
    if interaction == "easy_v6":
        # Bring the unloaded hand towards the hip and clear of the desk as
        # the waist follows the opposite shoulder into the loaded stroke.
        q[7+g1.names.index("left_shoulder_pitch_joint")] = np.deg2rad(37.)
    for name, sec, angle, offset, finger, contact in stages:
        lid = Rotation.from_euler("y", angle).as_matrix()
        if easy:
            orient, pad, _, _ = easy_hand_goal(args.asset,free_wrist_pitch(name,interaction))
        else:
            orient, pad, _, _ = hand_goal(args.asset,RELEASE_PHASE.get(name,0.),press_roll(name,profile),
                                          PRESS_LOAD.get(name,0.),float(name in FIRST_GRASP_STAGES),press_yaw_adjust)
        target = lid@orient
        for _ in range(4):
            q = g1.reach(q.copy(),hinge+lid@(grip+offset),target,pad)
        if reused:
            p,r = g1.fk(q,"right_wrist_yaw_link")
            stance_error = np.maximum(stance_error,[np.linalg.norm(p+r@pad-hinge-lid@(grip+offset)),
                Rotation.from_matrix(target.T@r).magnitude()]).tolist()
        frames.append(round((sec + walk_sec) * args.fps))
        poses.append(q.copy())
        labels.append(name)
        angles.append(angle)
        fingers.append(finger)
        contacts.append(contact)
        offsets.append(offset)
    arm = 7 + np.array(g1.arm)
    # Begin with the three fingers visibly spread and the hand already above
    # the tabletop. Swing in from outboard, clear of the screen.
    poses[0] = poses[labels.index("preshape")].copy()
    poses[0][arm[:3]] += np.deg2rad([12.,-24.,-12.])
    poses[0][arm[4:]] *= .50
    if walk:
        frames.insert(0, 0)
        poses.insert(0, g1.standing(start, yaw))
        labels.insert(0, "walk")
        angles.insert(0, theta)
        fingers.insert(0, 0.)
        contacts.insert(0, 0)
        offsets.insert(0, offsets[0])
    commands = [int(s in ("engage","pinch","settle","rotate","low")) for s in labels]
    if easy:
        commands = [int(labels.index("engage")<=i<labels.index("air_open")) for i in range(len(labels))]
    meta = dict(version=WALK_VERSIONS[walk_version], asset=args.asset, mode=args.mode, seed=args.seed,
        frames=frames, stages=labels, angles=angles, offsets=offsets,
        fingers=fingers, finger_commands=commands, contacts=contacts, hinge=hinge.tolist(), grip=grip.tolist(),
        pad_contact_fraction=travel, thumb_pad_wrist=thumb, index_pad_wrist=index,
        middle_pad_wrist=(np.array(index)-2*PAIR_HALF_WIDTH).tolist(),
        pad_normal_wrist=hand_goal(args.asset,0.,first_grasp=1.)[2].tolist(), human_reference=HUMAN_REFERENCE,
        first_grasp=dict(inset_m=FIRST_GRASP_INSET[args.asset],in_plane_yaw_deg=FIRST_GRASP_YAW,
                         cross_pad_roll_deg=FIRST_GRASP_ROLL,
                         distal_support=dict(zip(("thumb","index","middle"),FIRST_PAD_SUPPORT[args.asset]))),
        human_reference_alternates=[ALTERNATE_REFERENCE], residual_angle_rad=low,
        second_press=dict(profile=profile,seat_roll_deg=seat_roll,drive_roll_deg=drive_roll,
                          seat_inset_m=seat_inset,terminal_roll_deg=drive_roll+2.5,
                          terminal_inset_m=.00065,terminal_pitch_deg=30.,yaw_adjust_deg=press_yaw_adjust,
                          loaded_joints_rad=loaded_fingers(1.).tolist()),
        operation_stage_times_s=robot_times,
        free_motion=dict(turn_filter_s=.12,turn_blend_s=.30,terminal_hold_s=.17),
        base=base.tolist(), start_xy=start.tolist(), start_yaw=yaw, fps=args.fps,
        stance_xy=stance.tolist(), stance_offset_xy=(stance-hinge[:2]).tolist(),
        stance_yaw=final_yaw, stance_error_m_rad=stance_error, stance_alignment="front" if front else "oblique")
    if easy:
        del meta["second_press"], meta["free_motion"], meta["residual_angle_rad"]
        meta.update(interaction_profile=interaction,human_reference=EASY_HUMAN,
            human_reference_alternates=[EASY_HUMAN_ALT],interaction_phase_names=EASY_PHASES,
            interaction_phase_starts=["pregrasp","pinch","settle","near_closed_hold","withdraw","air_open"],
            near_closed_hold_rad=np.deg2rad(8.), goal_angle_rad=0.)
    if walk:
        meta["overlap_frames"] = max(3,round(.25*args.fps))
        meta["walk_approach"] = old["walk_approach"] if reused else walk_plan(g1,meta,poses[labels.index("pregrasp")])
        meta["walk_approach"]["nominal_pace_m_s"] = nominal_pace
        if walk_version in GUIDED_WALKS:
            meta["grail_walk_guide"] = walk_guide
        if reused:
            meta["reused_walk"] = reused
            meta["walk_grounding"] = old.get("walk_grounding",{})
    return np.array(poses),meta


def prepare(args):
    g1 = G1(args.kimodo,getattr(args,"interaction_profile","legacy"))
    q, meta = template(args, g1)
    skeleton, converter, axis_angle, _ = load_kinematics(args.kimodo)
    from kimodo.constraints import load_constraints_lst
    meta["kimodo_root"] = str(args.kimodo)
    meta["segments"] = []

    def segment(name, directory, poses, indices, xy, yaw, prompt, seed, right_hand=None):
        target = args.out/directory
        target.mkdir(parents=True, exist_ok=True)
        basis = Rotation.from_euler("z", yaw)
        def constraint(kind, world_poses, frame_indices):
            canonical = world_poses.copy()
            canonical[:,:3] = basis.inv().apply(world_poses[:,:3]-np.r_[xy,0.])
            canonical[:,3:7] = (basis.inv()*Rotation.from_quat(world_poses[:,3:7])).as_quat()
            # Kimodo computes a trajectory smoother even for sparse key lists.
            padded = np.pad(canonical,((4,4),(0,0)),mode="edge")
            motion = converter.qpos_to_motion_dict(padded.astype(np.float32),
                source_fps=args.fps,root_quat_w_first=False)
            return dict(type=kind,frame_indices=list(map(int,frame_indices)),
                        local_joints_rot=axis_angle(motion["local_rot_mats"][4:-4]).tolist(),
                        root_positions=motion["root_positions"][4:-4].tolist())
        constraints = [constraint("fullbody",poses,indices)]
        if right_hand is not None:
            constraints.append(constraint("right-hand",*right_hand))
        if name == "operate" and meta.get("interaction_profile") == "easy_v6":
            # Guide the free hand between its wide-spaced endpoint poses.
            # The grip and the loaded arc keep their exact full-body anchors.
            stages = meta["stages"][-len(poses):]
            starts = [stages.index(s) for s in ("pregrasp","preshape","clear","air_open")]
            middle = [(indices[i]+indices[i+1])//2 for i in starts]
            hand_poses = PchipInterpolator(indices,poses,axis=0)(middle)
            constraints.append(constraint("right-hand",hand_poses,middle))
            meta["operation_hand_guide_frames"] = list(map(int,middle))
        load_constraints_lst(constraints, skeleton)
        (target/"constraints.json").write_text(json.dumps(constraints, allow_nan=False))
        count = int(indices[-1])+1
        # Kimodo assigns a full duration to every period-delimited text.
        # One authored keyframe segment must receive exactly one text.
        segment_text = ", ".join(s.strip() for s in prompt.split(".") if s.strip()) + "."
        command = [sys.executable, "-m", "kimodo.scripts.generate", segment_text,
            "--model", "Kimodo-G1-RP-v1", "--duration", str((count+.001)/args.fps),
            "--seed", str(seed), "--constraints", str(target/"constraints.json"),
            "--output", str(target/"sample"), "--save_example_dir"]
        meta["segments"].append(dict(name=name, directory=directory, command=command,
            seed=seed, expected_frames=count, fps=args.fps))

    indices = np.array(meta["frames"])
    prompt = EASY_PROMPT if meta.get("interaction_profile") else PROMPT
    if meta.get("interaction_profile") in ("easy_v2","easy_v3"):
        prompt += " Keep a brisk, even stroke, pause briefly and relax the wrist as the fingers spread away from the rim."
    if meta.get("interaction_profile") == "easy_v3":
        prompt += " Keep a soft bend in the right elbow as the hand withdraws slightly out to the right."
    if meta.get("interaction_profile") == "easy_v6":
        prompt += (" Rest the left hand beside the left hip with the elbow loosely bent, "
                   "keep it behind the desk edge throughout, allow the right elbow and wrist "
                   "to follow the lid together, slide the closed fingers clear of the rim "
                   "before gently lifting and spreading them.")
    if args.mode == "walk_close":
        pre = meta["stages"].index("pregrasp")
        operate_start = indices[pre]
        if "reused_walk" in meta:
            parked = q[pre,7+g1.names.index("left_shoulder_pitch_joint")]
            reuse_walk.write_segment(args.out,meta,g1,q[pre])
            if meta.get("interaction_profile") == "easy_v6":
                q[pre,7+g1.names.index("left_shoulder_pitch_joint")] = parked
        else:
            full,full_at,hands,hands_at = walk_arm_constraints(g1,meta,q[0],q[pre])
            meta["walk_approach"]["right_hand_frames"] = hands_at
            paced_versions = {WALK_VERSIONS[v] for v in {"v16",*GUIDED_WALKS}}
            walk_prompt = PACE_WALK_PROMPT if meta["version"] in paced_versions else WALK_PROMPT
            segment("walk", "segments/walk",full,full_at,meta["start_xy"],meta["start_yaw"],
                    walk_prompt,args.seed,right_hand=(hands,hands_at))
        segment("operate", "segments/operate", q[pre:], indices[pre:]-operate_start,
                meta["stance_xy"], meta["stance_yaw"], prompt, args.seed+1)
    else:
        segment("operate", ".", q, indices, meta["start_xy"], meta["start_yaw"], prompt, args.seed)
        meta["command"] = meta["segments"][0]["command"]
    meta["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta["code_sha"] = os.environ.get("LAPTOP_CODE_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True).strip()
    (args.out / "template.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    np.savez(args.out / "keyframes.npz", qpos_xyzw=q, frames=meta["frames"])
    if args.run:
        for spec in meta["segments"]:
            if spec.get("command"):
                subprocess.run(spec["command"], cwd=args.kimodo, check=True)
        join_walk_samples(args.out)
        align(args)


def join_walk_samples(out):
    """Assemble native segment samples in the canonical frame of the walk start."""
    out = Path(out)
    path = out/"template.json"
    meta = json.loads(path.read_text())
    samples = []
    for spec in meta["segments"]:
        folder = out/spec["directory"]
        raw = np.loadtxt(folder/"sample.csv", delimiter=",", ndmin=2)
        duration = json.loads((folder/"sample_example/meta.json").read_text())["duration"]
        if (raw.shape != (spec["expected_frames"],36) or not np.isfinite(raw).all()
                or not np.isclose(len(raw)/duration, spec["fps"])):
            raise ValueError(f"Invalid native sample or timeline in {folder}")
        spec["actual_frames"] = len(raw)
        spec["actual_duration"] = duration
        samples.append(raw)
    if meta["mode"] != "walk_close":
        path.write_text(json.dumps(meta, indent=2, allow_nan=False))
        return

    walk, op = samples
    n = meta["overlap_frames"]
    pre = len(walk)-n
    robot = G1(Path(meta["kimodo_root"]))
    start = Rotation.from_euler("z", meta["start_yaw"])
    nominal = start.inv().apply(np.r_[np.array(meta["stance_xy"])-meta["start_xy"], 0.])
    def rotate(q, yaw, center, delta):
        basis = Rotation.from_euler("z", yaw)
        q[:, :3] = basis.apply(q[:, :3]-center)+center+delta
        q[:, 3:7] = (basis*Rotation.from_quat(q[:, [4,5,6,3]])).as_quat()[:,[3,0,1,2]]
    rotate(op, meta["stance_yaw"]-meta["start_yaw"], np.zeros(3), nominal)

    def ankles(part):
        return np.array([[robot.fk(np.r_[p[:3],p[[4,5,6,3]],p[7:]], f"{s}_ankle_roll_link")[0]
                          for s in ("left","right")] for p in part])
    wa, oa = ankles(walk[-n:]), ankles(op[:n])
    w, o = np.mean(wa,axis=0), np.mean(oa,axis=0)
    wc, oc = w.mean(0), o.mean(0)
    heading = lambda feet: np.arctan2(*(feet[0]-feet[1])[[1,0]])
    turn = np.arctan2(np.sin(heading(o)-heading(w)), np.cos(heading(o)-heading(w)))
    shift = oc-wc
    plant_drift = np.linalg.norm(wa-wa[0],axis=2).max()
    if plant_drift > .025 or np.linalg.norm(shift) > .15 or abs(turn)>np.deg2rad(24):
        raise ReferenceQualityError(f"Unsettled walk endpoint: ankle drift {plant_drift:.3f} m, "
                         f"correction {np.linalg.norm(shift):.3f} m, heading {np.rad2deg(turn):.1f} deg")
    # Preserve the sampled start. Apply landing corrections across the final
    # strides and finish them before the stationary window. Only a small
    # residual moves the operation relative to its table-centred origin.
    residual = shift * min(1., .010/max(np.linalg.norm(shift),1.e-9))
    residual_yaw = np.clip(turn, -.025, .025)
    if "reused_walk" in meta:
        residual, residual_yaw = shift, turn
    end = meta["walk_approach"]["stop_frame"]-n
    ramp = np.clip((np.arange(len(walk))-max(0,end-round(meta["fps"]))) /
                   max(1,min(end,round(meta["fps"]))), 0., 1.)
    ramp *= ramp*(3.-2.*ramp)
    rotate(walk, ramp*(turn-residual_yaw), wc, ramp[:,None]*(shift-residual))
    rotate(op, -residual_yaw, oc, -residual)
    blend = np.linspace(0., 1., n)
    blend *= blend*(3.-2.*blend)
    overlap = (1.-blend[:,None])*walk[-n:] + blend[:,None]*op[:n]
    left = Rotation.from_quat(walk[-n:, [4,5,6,3]])
    right = Rotation.from_quat(op[:n, [4,5,6,3]])
    overlap[:,3:7] = (left*Rotation.from_rotvec(
        (left.inv()*right).as_rotvec()*blend[:,None])).as_quat()[:,[3,0,1,2]]
    joined = np.vstack([walk[:pre], overlap, op[n:]])
    if len(joined) != meta["frames"][-1]+1:
        raise ValueError("Joined timeline differs from authored keyframes")
    after = ankles(walk[-n:])-ankles(op[:n])
    after_rms = np.sqrt(np.mean(np.sum(after**2,axis=2),axis=0))
    authored = np.load(out/"keyframes.npz")["qpos_xyzw"][meta["stages"].index("pregrasp")]
    root_error = start.apply(op[0,:3]-nominal-np.array([0.,0.,authored[2]]))
    overlap_feet = ankles(overlap)
    joined_drift = np.linalg.norm(overlap_feet-overlap_feet[0],axis=2).max()
    if np.max(after_rms)>.030 or joined_drift>.030 or np.linalg.norm(root_error[:2])>.050:
        raise ReferenceQualityError(f"Incompatible operation landing: ankle RMS {after_rms}, "
                         f"overlap drift {joined_drift:.3f} m, root offset {root_error}")
    np.savetxt(out/"sample.csv", joined, delimiter=",", fmt="%.10g")
    example = out/"sample_example"
    example.mkdir(exist_ok=True)
    (example/"meta.json").write_text(json.dumps(dict(duration=len(joined)/meta["fps"],
        num_samples=1, seed=meta["seed"], source="joined Kimodo walk and operation segments")))
    meta["join"] = dict(overlap_start=pre, overlap_frames=n, walk_plant_drift_m=float(plant_drift),
        correction_frame="walk_start", overlap_ankle_drift_m=float(joined_drift),
        before_ankle_rms_m=np.sqrt(np.mean(np.sum((wa-oa)**2,axis=2),axis=0)).tolist(),
        after_ankle_rms_m=after_rms.tolist(),
        walk_correction_xyz=(shift-residual).tolist(), walk_correction_yaw_rad=float(turn-residual_yaw),
        operate_correction_xyz=(-residual).tolist(), operate_correction_yaw_rad=float(-residual_yaw),
        stance_root_error_world=root_error.tolist())
    planted = ankles(walk[meta["walk_approach"]["stop_frame"]:pre+1])
    meta["join"]["walk_raise_ankle_drift_m"] = float(np.linalg.norm(planted-planted[0],axis=2).max())
    path.write_text(json.dumps(meta, indent=2, allow_nan=False))


def guard_walk_arm(q, robot, meta, ready):
    """Repair a missed native hand guide on the sampled pelvis and torso."""
    plan = meta["walk_approach"]
    stop,mid,pre = [plan[k] for k in ("stop_frame","raise_mid_frame","pregrasp_frame")]
    arm = 7+np.array(robot.arm)
    scene = walk_scene(meta)
    carry = np.array(plan["carry_qpos"])[arm]
    lifted = np.array(plan["raise_mid_qpos"])[arm]
    route = PchipInterpolator([stop-1,stop,mid,pre,pre+1],[carry,carry,lifted,ready[arm],ready[arm]],axis=0)
    target = route(np.maximum(np.arange(pre),stop))
    original = q[:pre,arm].copy()
    raw_gap = walk_clearances(robot,q[:pre],scene)
    margin = np.array([.015,.025])
    bad = np.flatnonzero(np.min(raw_gap-margin,axis=1)<0.)
    final_gap = raw_gap.copy()
    if not len(bad):
        return np.zeros_like(original),raw_gap,final_gap

    # Find one small correction per continuous near-contact sweep. Searching
    # in the real scene frame also handles leftward and rightward approaches
    # without hard-coding a side or a seed. No component may change by more
    # than 14 degrees; large changes belong in native hand constraints.
    width = max(3,round(.40*meta["fps"]))
    groups = np.split(bad,np.flatnonzero(np.diff(bad)>2*width)+1)
    directions = [np.r_[v,np.zeros(3)] for v in (
        [-1,0,0,0], [0,-1,0,0], [0,0,-1,0], [0,0,0,-1],
        [-1,-.5,0,0], [-1,0,-.5,0], [0,-1,-.5,0],
        [-1,-.6,-.6,0], [-1,0,0,-.5], [0,-1,0,-.5])]
    directions.extend(np.array(v) for v in (
        [-1,0,1,-1,0,0,0], [-1,-.5,1,-1,0,-1,1],
        [-1,-.5,1,-1,-.7,-1,1], [-1,.5,-1,-1,.7,-1,-1]))
    for group in groups:
        ids = np.arange(max(0,group[0]-width),min(pre,group[-1]+width+1))
        distance = np.maximum(np.maximum(group[0]-ids,ids-group[-1]),0)
        u = np.clip(1.-distance/width,0.,1.)
        taper = (u*u*(3.-2.*u))[:,None]
        # Keep the measured start and pregrasp boundary continuous.
        taper *= np.clip(np.minimum(ids,pre-ids)[:,None]/width,0.,1.)
        source = q[ids].copy()
        baseline = np.min(final_gap[ids]-margin)
        best_score,best_arm,best_gap = baseline,None,None
        for degrees in (5.,9.,14.):
            amplitude = np.deg2rad(degrees)
            guided = np.clip(target[ids]-original[ids],-amplitude,amplitude)
            alternatives = [guided]
            for direction in directions:
                delta = amplitude*direction
                alternatives.extend((delta,-delta))
            for delta in alternatives:
                trial = source.copy()
                trial[:,arm] = np.clip(original[ids]+taper*delta,
                                       np.array(robot.bounds)[robot.arm,0],
                                       np.array(robot.bounds)[robot.arm,1])
                gaps = walk_clearances(robot,trial,scene)
                score = np.min(gaps-margin)
                if score>best_score:
                    best_score,best_arm,best_gap = score,trial[:,arm],gaps
                if score>=0.:
                    break
            if best_score>=0.:
                break
        if best_arm is not None:
            q[np.ix_(ids,arm)] = best_arm
            final_gap[ids] = best_gap
    return q[:pre,arm]-original,raw_gap,final_gap


def smooth_planted_raise(q, robot, meta, fps):
    """Fit offending arm joints between the anchored stop and pregrasp poses."""
    stop = meta["walk_approach"]["stop_frame"]
    pre = meta["walk_approach"]["pregrasp_frame"]
    joints = robot.arm+[robot.names.index(robot.names[j].replace("right_","left_",1)) for j in robot.arm]
    arm = 7+np.asarray(joints)
    frames = np.arange(stop-1,pre+2)
    source = q[np.ix_(frames,arm)].copy()
    # Fix two samples on each side, so the velocity on entry and exit is
    # included in the acceleration constraints. Units are radians/sample.
    identity = np.eye(len(frames))
    velocity = np.diff(identity,axis=0)[1:-1]
    accel = np.diff(identity,n=2,axis=0)
    matrix = np.vstack([velocity,accel])
    limits = np.r_[np.full(len(velocity),np.deg2rad(150.)/fps),
                   np.full(len(accel),np.deg2rad(900.)/fps**2)]
    fixed = source.copy()
    fixed[2:-2] = 0.
    bias = matrix@fixed
    linear = matrix[:,2:-2]
    curvature = accel[:,2:-2]
    hessian = np.eye(len(frames)-4)+8.*curvature.T@curvature
    rhs = source[2:-2]-8.*curvature.T@(accel@fixed)
    for j,idx in enumerate(arm):
        if np.all(abs(matrix@source[:,j])<=limits+1.e-9):
            continue
        lo,hi = robot.bounds[joints[j]]
        candidate = np.linalg.solve(hessian,rhs[:,j])
        if (np.any(abs(linear@candidate+bias[:,j])>limits+1.e-9)
                or np.any(candidate<lo) or np.any(candidate>hi)):
            constraint = LinearConstraint(linear,-limits-bias[:,j],limits-bias[:,j])
            def objective(x):
                return .5*x@(hessian@x)-rhs[:,j]@x, hessian@x-rhs[:,j]
            result = minimize(objective,candidate,method="SLSQP",jac=True,
                bounds=[(lo,hi)]*len(candidate),constraints=[constraint],
                options=dict(ftol=1.e-11,maxiter=160))
            candidate = result.x
            if not result.success or np.any(abs(linear@candidate+bias[:,j])>limits+1.e-7):
                raise ReferenceQualityError(f"Infeasible planted raise for {robot.names[joints[j]]}: {result.message}")
        q[stop+1:pre,idx] = candidate
    return joints,q[np.ix_(frames,arm)]-source


def project_planted_reference(data, robot, meta):
    """Update the measured hand fields in the same frames as the arm edit."""
    arm = np.asarray(robot.arm)
    q = np.column_stack([data["root_trans_offset"],data["root_rot"],data["dof"]])
    stop,pre = (meta["walk_approach"][k] for k in ("stop_frame","pregrasp_frame"))
    ids = np.arange(stop+1,pre)
    def wrists():
        p,r = zip(*(robot.fk(q[i],"right_wrist_yaw_link") for i in ids))
        return np.array(p),Rotation.from_matrix(np.stack(r))
    p0,r0 = wrists()
    joints,delta = smooth_planted_raise(q,robot,meta,float(data["fps"]))
    p1,r1 = wrists()
    change = r1*r0.inv()
    hinge = data["hinge_xyz"]
    def hand_angle():
        offset = data["right_pinch_proxy_xyz"][ids]-hinge
        return np.arctan2(offset[:,2],-offset[:,0])
    before = hand_angle()
    for key in ("right_pinch_proxy_xyz","right_thumb_pad_xyz","right_index_pad_xyz","right_middle_pad_xyz"):
        data[key][ids] = p1+change.apply(data[key][ids]-p0)
    for key in ("right_palm_normal_xyz","right_pinch_axis_xyz"):
        data[key][ids] = change.apply(data[key][ids])
    data["corrected_hand_angle_rad"][ids] += hand_angle()-before
    data["right_ik_target_error_m"][ids] = np.linalg.norm(
        data["right_pinch_proxy_xyz"][ids]-data["right_ik_target_xyz"][ids],axis=1)
    data["dof"][np.ix_(ids,joints)] = q[np.ix_(ids,7+np.array(joints))]
    data["walk_arm_correction_rad"][ids] = (
        data["dof"][np.ix_(ids,arm)]-data["raw_dof"][np.ix_(ids,arm)])
    data["walk_desk_lid_clearance_m"][ids] = walk_clearances(robot,q[ids],walk_scene(meta))
    data["planted_raise_frames"] = np.arange(stop-1,pre+2)
    data["planted_raise_delta_rad"] = delta
    data["planted_raise_joint_names"] = np.array([robot.names[j] for j in joints])


def plant_feet(data, robot, meta):
    """Remove planted foot drift without changing the pelvis or either hand."""
    support = meta.get("walk_approach")
    if support is None:
        support = meta.setdefault("planted_operation", {})
    stop = support.get("stop_frame", 0)
    fps = float(data["fps"])
    start = max(0, stop - round(.20*fps))
    end = stop + max(1, round(.12*fps)) + 1
    poses = np.column_stack([data["root_trans_offset"], data["root_rot"], data["dof"]])
    gain = np.ones(len(poses)) if stop == 0 else np.clip(
        (np.arange(len(poses))-start)/max(1,stop-start), 0., 1.)
    gain = gain**3*(10.-15.*gain+6.*gain**2)
    for side in ("left", "right"):
        link = f"{side}_ankle_roll_link"
        joints = np.array([joint[0] for joint in robot.chains[link]])
        columns = joints+7
        lower, upper = np.asarray(robot.bounds)[joints].T
        original = [robot.fk(pose, link) for pose in poses[start:]]
        positions, rotations = map(np.stack, zip(*original))
        station = slice(stop-start, end-start)
        anchor = np.median(positions[station], axis=0)
        headings = Rotation.from_matrix(rotations[station]).as_euler("xyz")[:, 2]
        heading = np.arctan2(np.sin(headings).mean(), np.cos(headings).mean())
        flat = Rotation.from_euler("z", heading)
        delta = (Rotation.from_matrix(rotations).inv()*flat).as_rotvec()
        rotations = (Rotation.from_matrix(rotations)*Rotation.from_rotvec(
            gain[start:, None]*delta)).as_matrix()
        positions += gain[start:, None]*(anchor-positions)
        errors = []
        for i, (point, orientation) in enumerate(zip(positions, rotations), start):
            pose = poses[i]
            native = pose[columns].copy()

            def residual(angles):
                pose[columns] = angles
                xyz, basis = robot.fk(pose, link)
                rotation_error = Rotation.from_matrix(orientation.T@basis).as_rotvec()
                return np.r_[xyz-point, .07*rotation_error, .0008*(angles-native)]

            result = least_squares(residual, np.clip(native, lower, upper),
                                   bounds=(lower, upper), max_nfev=32)
            pose[columns] = result.x
            errors.append(np.linalg.norm(robot.fk(pose, link)[0]-point))
        if max(errors) > .012:
            raise ReferenceQualityError(f"{side} support foot target residual {max(errors):.3f} m")
        support[f"{side}_planted_ankle_xyz_m"] = anchor.tolist()
        support[f"{side}_support_target_max_error_m"] = float(max(errors))
    data["dof"] = poses[:, 7:]
    support["foot_blend_start_frame"] = start


def keep_pelvis_front(q, meta, pregrasp):
    """Blend onto the centerline at the planted raise and preserve sagittal motion."""
    weight = np.ones(len(q))
    if "walk_approach" in meta:
        stop = meta["walk_approach"]["stop_frame"]
        u = np.clip((np.arange(len(q))-stop)/(pregrasp-stop),0.,1.)
        weight = u**3*(10.-15.*u+6.*u**2)
    orientation = Rotation.from_quat(q[:,3:7])
    forward = orientation.as_matrix()[:,:,0]
    heading = np.arctan2(forward[:,1],forward[:,0])
    q[:,3:7] = (Rotation.from_euler("z",-weight*heading)*orientation).as_quat()
    q[:,1] += weight*(meta["base"][1]-q[:,1])


def settle_free_motion(q, upper, stages, frames, fps, settings):
    """Keep contact poses exact and settle the actual sampled full-body retreat."""
    first, last = [frames[stages.index(name)] for name in ("withdraw","above")]
    turn = q[first:last+1,upper]
    filtered = gaussian_filter1d(turn, max(1.,fps*settings["turn_filter_s"]), axis=0, mode="nearest")
    k = np.arange(len(turn))
    # Preserve both boundary samples and their one-sided derivatives.
    weight = np.clip((np.minimum(k,k[::-1])-2)/max(1.,fps*settings["turn_blend_s"]),0.,1.)
    weight = weight**3*(10.-15.*weight+6.*weight**2)
    q[first:last+1,upper] = turn + weight[:,None]*(filtered-turn)

    # The native late IK may chase a distant wrist target at an elbow limit.
    # After lift-off, follow the feasible retreat already solved on this
    # sample's pelvis and legs. Ramp its playback speed smoothly from one to
    # zero, then hold that pose. Joint, root and orientation clocks agree.
    lift = frames[stages.index("lift")]
    stop = len(q)-1-max(2,round(fps*settings["terminal_hold_s"]))
    span = stop-lift
    if span < 2:
        raise ValueError("Withdrawal is too short to settle")
    u = np.clip(np.arange(len(q)-lift)/span,0.,1.)
    source = lift+span*(u-u**3+.5*u**4)
    left = np.floor(source).astype(int)
    blend = source-left
    right = left+1
    translation = q[left,:3]*(1.-blend[:,None])+q[right,:3]*blend[:,None]
    angles = q[left,7:]*(1.-blend[:,None])+q[right,7:]*blend[:,None]
    orientation = Slerp(np.arange(lift,len(q)),Rotation.from_quat(q[lift:,3:7]))(source)
    q[lift:,:3] = translation
    q[lift:,3:7] = orientation.as_quat()
    q[lift:,7:] = angles
    return np.r_[np.arange(lift),source]


def align(args):
    meta = json.loads((args.out / "template.json").read_text())
    q = np.loadtxt(args.out / "sample.csv", delimiter=",", ndmin=2)
    sample = json.loads((args.out / "sample_example/meta.json").read_text())
    fps = len(q) / float(sample["duration"])
    frames = np.array(meta["frames"])
    if len(q) != frames[-1] + 1 or not np.isclose(fps, meta["fps"]):
        raise ValueError(f"Kimodo sample timeline mismatch: {len(q)} frames at {fps} Hz")
    if q.shape[1] != 36 or not np.isfinite(q).all():
        raise ValueError("Invalid G1 qpos sample")
    t = np.arange(len(q)) / fps
    basis = Rotation.from_euler("z", meta["start_yaw"])
    q[:, :3] = basis.apply(q[:, :3]) + np.r_[meta["start_xy"], 0.]
    q[:, 3:7] = (basis * Rotation.from_quat(q[:, [4, 5, 6, 3]])).as_quat()
    robot = G1(args.kimodo,meta.get("interaction_profile","legacy"))
    raw_q = q.copy()
    grip = np.array(meta["grip"])
    hinge = np.array(meta["hinge"])
    ktime = frames / fps
    offsets = np.stack([np.interp(t, ktime, col) for col in np.array(meta["offsets"]).T], axis=1)
    expected = np.interp(t, ktime, meta["angles"])
    stages = meta["stages"]
    easy = meta.get("interaction_profile","legacy") != "legacy"
    smooth_stroke = meta.get("interaction_profile") == "easy_v6"
    if smooth_stroke:
        offsets = PchipInterpolator(ktime,meta["offsets"],axis=0)(t)
        expected = PchipInterpolator(ktime,meta["angles"])(t)
    locked_front = meta.get("version") == STABLE_FRONT_VERSION
    if meta.get("version") not in WALK_VERSIONS.values():
        raise ValueError("Use a supported template or reproject a native v13 sample")
    if easy:
        relative_rot,pad,normals,pair = [
            np.repeat(value[None],len(t),axis=0) for value in hand_goal(meta["asset"],0.,first_grasp=1.)]
        free_pitch = np.interp(t,ktime,[free_wrist_pitch(s,meta["interaction_profile"]) for s in stages])
        if smooth_stroke:
            free_pitch = PchipInterpolator(ktime,[free_wrist_pitch(s,"easy_v6") for s in stages])(t)
        relative_rot = Rotation.from_euler("y",free_pitch,degrees=True).as_matrix()@relative_rot
    else:
        phase = np.interp(t,ktime,[RELEASE_PHASE.get(s,0.) for s in stages])
        rolls=np.interp(t,ktime,[press_roll(s,meta["second_press"]["profile"]) for s in stages])
        loads=np.interp(t,ktime,[PRESS_LOAD.get(s,0.) for s in stages])
        inboard=np.interp(t,ktime,[float(s in FIRST_GRASP_STAGES) for s in stages])
        press_yaw_adjust = meta["second_press"].get("yaw_adjust_deg",0.)
        relative_rot, pad, normals, pair = map(np.stack,zip(*[
            hand_goal(meta["asset"],u,b,l,g,press_yaw_adjust) for u,b,l,g in zip(phase,rolls,loads,inboard)]))

    def measure(poses):
        hands = [robot.fk(pose, "right_wrist_yaw_link") for pose in poses]
        position = np.stack([p for p, r in hands])
        rotation = np.stack([r for p, r in hands])
        center = position + np.einsum("tij,tj->ti", rotation, pad)
        radial = center - hinge
        angle = np.arctan2(radial[:, 2], -radial[:, 0]) - np.arctan2(
            (grip + offsets)[:, 2], -(grip + offsets)[:, 0])
        return center, angle

    raw_pinch, raw = measure(raw_q)
    first = frames[meta["stages"].index("pinch")]
    def anchor(angle):
        result = angle + np.interp(t, ktime, np.array(meta["angles"]) - angle[frames])
        result[:first] = expected[:first]
        for i in range(len(frames) - 1):
            if meta["angles"][i] == meta["angles"][i + 1]:
                result[frames[i]:frames[i+1]+1] = meta["angles"][i]
        return np.clip(result, 0., meta["angles"][0])

    # G1 generation disables Kimodo motion correction. Keep its moving pelvis,
    # feet and torso, then solve the contact relation on each generated frame.
    # Integrate a smoothed measured closing speed within each moving phase.
    # This retains Kimodo timing while enforcing one-way rotation and exact
    # endpoint angles. Ease in/out only next to an authored stationary stage.
    timing = expected.copy()
    measured_speed = -np.gradient(gaussian_filter1d(np.unwrap(raw), max(1., fps * .1))) * fps
    for j, (a, b) in enumerate(zip(frames[:-1], frames[1:])):
        arc = meta["angles"][j] - meta["angles"][j + 1]
        if arc <= 0.:
            continue
        mean_speed = arc * fps / (b - a)
        weights = np.clip(measured_speed[a:b] / mean_speed, .75, 1.25)
        ramp = max(2., fps * .20)
        if j == 0 or meta["angles"][j - 1] == meta["angles"][j]:
            weights *= np.minimum(1., (np.arange(b - a) + .5) / ramp)
        if j + 2 == len(frames) or meta["angles"][j + 2] == meta["angles"][j + 1]:
            weights *= np.minimum(1., (np.arange(b - a, 0, -1) - .5) / ramp)
        timing[a + 1:b + 1] = meta["angles"][j] - arc * np.cumsum(weights) / weights.sum()
    if smooth_stroke:
        # The continuous slope through rotate/low avoids switching wrist
        # speed at these guides. Keep a contribution from the native hand.
        timing = .85*expected+.15*timing
    keyposes = np.load(args.out / "keyframes.npz")["qpos_xyzw"]
    arm = 7 + np.array(robot.upper)
    left = [7 + i for i, name in enumerate(robot.names)
            if name.startswith("left_") and any(
                part in name for part in ("shoulder", "elbow", "wrist"))]
    pre = frames[stages.index("pregrasp")]
    if locked_front:
        keep_pelvis_front(q,meta,pre)
    waist_reference = raw_q[:,7+np.array(robot.waist)]
    if smooth_stroke:
        waist_guide = PchipInterpolator(ktime,keyposes[:,7+np.array(robot.waist)],axis=0)(t)
        waist_reference = .7*waist_guide+.3*gaussian_filter1d(waist_reference,.12*fps,axis=0)
        if meta["mode"] == "walk_close":
            # Complete the change from the natural arm swing to the tucked
            # left hand over the planted raise, beginning after foot plant.
            stop = meta["walk_approach"]["stop_frame"]
            u = np.linspace(0.,1.,pre-stop+1)
            weight = (u**3*(10.-15.*u+6.*u**2))[:,None]
            q[stop:pre+1,left] += weight*(keyposes[-1,left]-q[stop:pre+1,left])
    enter_stages = [stages.index(s) for s in ("pregrasp", "preshape")]
    enter_frames = frames[enter_stages]
    enter_poses = keyposes[enter_stages][:, arm].copy()
    wrist_orient = Rotation.from_euler("y",timing).as_matrix() @ relative_rot
    target_xyz = hinge + Rotation.from_euler("y",timing).apply(grip+offsets)
    def anchor_pose(i, seed):
        goal = q[i].copy()
        goal[arm] = seed
        for _ in range(3):
            robot.reach(goal, target_xyz[i], wrist_orient[i], pad[i],
                        waist_reference=waist_reference[i])
        return goal[arm]
    enter_poses[-1] = anchor_pose(enter_frames[-1], enter_poses[-1])
    if smooth_stroke:
        align_stage = stages.index("align")
        following = anchor_pose(frames[align_stage], enter_poses[-1])
        # Match the approach velocity to the subsequent motion of the hand
        # as it surrounds the rim. Start at rest after the planted raise.
        entry_curve = PchipInterpolator(
            [pre-1,*enter_frames,frames[align_stage]],
            [enter_poses[0],*enter_poses,following],axis=0)

    previous = enter_poses[0].copy()
    velocity = np.zeros_like(previous)
    arm_rate = 160. if locked_front else 180.
    step = np.deg2rad([arm_rate]*7+[70.]*3)/fps
    accel = np.deg2rad([1500.]*7+[480.]*3)/fps**2
    if smooth_stroke:
        step = np.deg2rad([115.]*7+[60.]*3)/fps
        accel = np.deg2rad([720.]*7+[360.]*3)/fps**2
    joint_limits = robot.upper_limits
    approach = max(1, round((.20 if meta["mode"]=="walk_close" else .90)*fps))
    for i in range(max(0, pre - approach), len(q)):
        active = np.clip(1. + (i - pre) / approach, 0., 1.)
        active = active * active * (3. - 2. * active)
        # Brake early enough to stay within the joint range on the next
        # frames as well as this one. Units are radians per sample.
        room = np.maximum(0., np.abs(joint_limits-previous))
        braking = np.sqrt(accel**2+2.*accel*room)-accel
        vlo = np.maximum.reduce([velocity-accel, -braking[0], np.full_like(velocity,-step)])
        vhi = np.minimum.reduce([velocity+accel, braking[1], np.full_like(velocity,step)])
        bounds = np.stack([previous+np.minimum(vlo,vhi)-1.e-9, previous+np.maximum(vlo,vhi)+1.e-9])
        if i < enter_frames[-1]:
            u = np.clip((i-enter_frames[0])/(enter_frames[1]-enter_frames[0]),0.,1.)
            u = u*u*(3.-2.*u)
            desired = (1.-u)*enter_poses[0]+u*enter_poses[1]
            if smooth_stroke:
                desired = entry_curve(max(pre,i))
            next_pose = np.clip(desired, bounds[0], bounds[1])
        else:
            goal_pose = q[i].copy()
            goal_pose[arm] = previous
            next_pose = robot.reach(goal_pose, target_xyz[i], wrist_orient[i], pad[i],
                                    bounds,waist_reference[i])[arm]
        velocity = next_pose-previous
        previous = next_pose

        q[i, arm] += active * (next_pose - q[i, arm])
        q[i, left] += active * (keyposes[-1, left] - q[i, left])
    walk_diagnostics = {}
    if meta["mode"]=="walk_close":
        delta,_,after = guard_walk_arm(q,robot,meta,keyposes[stages.index("pregrasp")])
        right_arm = 7+np.array(robot.arm)
        walk_diagnostics = dict(walk_arm_correction_rad=q[:pre,right_arm]-raw_q[:pre,right_arm],
            walk_guard_delta_rad=delta, walk_raw_desk_lid_clearance_m=walk_clearances(
                robot,raw_q[:pre],walk_scene(meta)), walk_desk_lid_clearance_m=after)
    source_frame = np.arange(len(q)) if easy else settle_free_motion(q,arm,stages,frames,fps,meta["free_motion"])
    # Store target diagnostics on the same clock as the hand after release.
    source_t = source_frame/fps
    for values in (pad,normals,target_xyz,offsets):
        values[:] = np.stack([np.interp(source_t,t,col) for col in values.T],axis=1)
    normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    pinch, corrected = measure(q)
    anchored = anchor(corrected)
    stage_index = np.searchsorted(frames,np.arange(len(q)),side="right")-1
    contact = np.array(meta["contacts"])[stage_index]
    if not easy:
        contact[np.arange(len(q))>frames[stages.index("hold")]] = 0
    travel = np.interp(t, ktime, meta["fingers"])
    if smooth_stroke:
        travel = PchipInterpolator(ktime,meta["fingers"])(t)
    # A close command latches at reach-around, and switches to open while
    # the thumb is still arrested by the lid. Never infer either event from
    # the measured or interpolated finger position.
    command = np.array(meta["finger_commands"],dtype=np.uint8)[
        np.searchsorted(frames,np.arange(len(q)),side="right")-1]
    commands = np.column_stack([np.zeros_like(command),command])
    wrist = [robot.fk(p, "right_wrist_yaw_link") for p in q]
    wrist_pos = np.stack([p for p, _ in wrist])
    wrist_rot = Rotation.from_matrix(np.stack([r for _, r in wrist]))
    primitive = np.array([1.,1.5,1.,1.5,0.,-.7,-.7])
    finger_pose = travel[:,None]*primitive
    tips = []
    for name,columns in [("thumb",slice(4,7)),("index",slice(0,2)),("middle",slice(2,4))]:
        fraction, point = meta["first_grasp"]["distal_support"][name]
        c = travel*fraction/meta["pad_contact_fraction"]
        finger_pose[:,columns] = c[:,None]*primitive[columns]
        shift = 2*PAIR_HALF_WIDTH if name=="middle" else np.zeros(3)
        material = distal_point(np.array(point)+shift,fraction,c,name=="thumb")-shift
        tips.append(wrist_pos+wrist_rot.apply(material))
    thumb,index,middle = tips
    if not easy:
        dorsal = np.arange(len(q))>=frames[stages.index("clear")]
        dorsal_point = distal_point(PRESS+PAIR_HALF_WIDTH,0.,travel[dorsal],False)
        index[dorsal] = wrist_pos[dorsal] + wrist_rot[dorsal].apply(dorsal_point)
        middle[dorsal] = index[dorsal]-wrist_rot[dorsal].apply(2*PAIR_HALF_WIDTH)
    face_height = grip[2]+{"00006":.00213,"00014":.00254,"00015":.00183}[meta["asset"]]
    press_frames = () if easy else range(frames[stages.index("above")],frames[stages.index("lift")]+1)
    for i in press_frames:
        lid_normal = Rotation.from_euler("y",anchored[i]).apply([0.,0.,1.])
        local_normal = wrist_rot[i].inv().apply(lid_normal)
        # Resolve open-target compliance independently per digit. This is
        # visualization/FK state only; the two motor commands stay binary.
        plane = face_height+.00065-(wrist_pos[i]-hinge)@lid_normal
        expected_joints = loaded_fingers(loads[i])
        for j,side,tip in [(0,1,index),(2,-1,middle)]:
            distal = expected_joints[j+1]
            low,high = 0.,.36
            if dorsal_support(local_normal,0.,distal,side)@local_normal >= plane:
                high=0.
            else:
                for _ in range(15):
                    mid=.5*(low+high)
                    if dorsal_support(local_normal,mid,distal,side)@local_normal < plane:
                        low=mid
                    else:
                        high=mid
            finger_pose[i,j:j+2] = [high,distal]
            tip[i] = wrist_pos[i]+wrist_rot[i].apply(dorsal_support(local_normal,high,distal,side))
    # Scalar summary for older tools. The two compliant finger poses above
    # have independent MCP/PIP flexion and cannot be encoded by one scalar.
    travel_summary = (finger_pose[:,:4]@primitive[:4])/(primitive[:4]@primitive[:4])
    axis = wrist_rot.apply(normals)
    base = np.broadcast_to(meta["base"], (len(q), 3))
    grasp = hinge + Rotation.from_euler("y", anchored).apply(
        np.broadcast_to(grip, base.shape))
    data = dict(fps=fps, timestamps=t,
        asset=meta["asset"], root_trans_offset=q[:, :3], root_rot=q[:, 3:7],
        dof=q[:, 7:], dof_names=robot.names, base_pos=base,
        base_quat_xyzw=np.tile([0., 0., 0., 1.], (len(q), 1)),
        hinge_xyz=hinge, hinge_axis=[0., 1., 0.], expected_angle_rad=expected,
        raw_angle_rad=raw, raw_dof=raw_q[:, 7:], raw_pinch_proxy_xyz=raw_pinch,
        raw_root_trans_offset=raw_q[:,:3], raw_root_rot=raw_q[:,3:7], retreat_source_timestamps=source_t,
        corrected_hand_angle_rad=corrected, hinge_angle_rad=anchored, grasp_xyz=grasp,
        right_pinch_proxy_xyz=pinch, hand_contact=np.c_[np.zeros_like(contact), contact],
        right_ik_target_xyz=target_xyz, right_ik_target_error_m=np.linalg.norm(pinch-target_xyz,axis=1),
        pad_contact_fraction=meta["pad_contact_fraction"],
        finger_travel=np.c_[np.zeros_like(travel_summary), travel_summary], right_pinch_axis_xyz=axis,
        right_finger_pose_rad=finger_pose, right_finger_pose_names=FINGER_NAMES,
        right_palm_normal_xyz=wrist_rot.apply([0.,1.,0.]),
        right_thumb_pad_xyz=thumb, right_index_pad_xyz=index, right_middle_pad_xyz=middle,
        right_pad_separation_m=np.linalg.norm(index-thumb, axis=1),
        right_pad_normal_gap_m=np.einsum("ij,ij->i", index-thumb, axis),
        finger_command=commands, hand_closure=commands.astype(np.float32),
        stage_names=meta["stages"], stage_frames=frames, **walk_diagnostics)
    if easy:
        boundaries = [frames[stages.index(s)] for s in meta["interaction_phase_starts"][1:]]
        data.update(interaction_profile=meta["interaction_profile"],interaction_phase_names=EASY_PHASES,
                    interaction_phase=np.searchsorted(boundaries,np.arange(len(q)),side="right").astype(np.uint8))
    if meta["mode"]=="walk_close":
        project_planted_reference(data,robot,meta)
        if meta["version"] != WALK_VERSIONS["v14"]:
            plant_feet(data, robot, meta)
            if "reused_walk" in meta:
                reuse_walk.restore_stride(data,meta)
            elif meta["version"] == WALK_VERSIONS["v19"] or locked_front:
                from grail.laptop_data.ground_walk import correct_support
                try:
                    contacts = correct_support(data,robot,meta["walk_approach"]["stop_frame"])
                except ValueError as error:
                    raise ReferenceQualityError(str(error)) from error
                meta["walk_grounding"] = dict(contacts=contacts)
            (args.out/"template.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    elif locked_front:
        plant_feet(data,robot,meta)
        (args.out/"template.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    np.savez_compressed(args.out/"reference.npz",**data)


def stabilize_front(args):
    """Re-align a v19 native Kimodo sample with a stable frontal pelvis."""
    src, dst = args.source.resolve(), args.out
    if dst.exists() or src in dst.parents:
        raise ValueError("Use a new directory outside the v19 source trial")
    meta = json.loads((src/"template.json").read_text())
    if meta["version"] != WALK_VERSIONS["v19"] or meta["stance_alignment"] != "front":
        raise ValueError("Expected a v19 frontal trial")
    inputs = ("template.json", "sample.csv", "sample_example/meta.json",
              "reference.npz", "keyframes.npz")
    meta["frontal_source"] = dict(path=str(src), version=meta["version"], code_sha=meta["code_sha"],
        sha256={name:hashlib.sha256((src/name).read_bytes()).hexdigest() for name in inputs})
    meta.update(version=STABLE_FRONT_VERSION, kimodo_root=str(args.kimodo),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        code_sha=os.environ.get("LAPTOP_CODE_SHA") or subprocess.check_output(
            ["git","rev-parse","HEAD"],cwd=Path(__file__).resolve().parent,text=True).strip())
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent,prefix=".frontal-") as tmp:
        trial = Path(tmp)/dst.name
        trial.mkdir()
        for key in ("keyframes.npz","sample.csv"):
            shutil.copy2(src/key,trial/key)
        shutil.copytree(src/"sample_example",trial/"sample_example")
        (trial/"template.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        align(argparse.Namespace(out=trial,kimodo=args.kimodo))
        trial.rename(dst)


def stabilize(args):
    """Build a paired v15 trial from a published v14 native sample."""
    src, dst = args.source.resolve(), args.out
    if dst.exists() or src in dst.parents:
        raise ValueError("Use a new output directory outside the v14 source trial")
    meta = json.loads((src/"template.json").read_text())
    if (meta["version"], meta["mode"]) != (WALK_VERSIONS["v14"], "walk_close"):
        raise ValueError("Expected a v14 walk_close source trial")
    with np.load(src/"reference.npz", allow_pickle=False) as saved:
        data = dict(saved)
    plant_feet(data, G1(args.kimodo), meta)
    files = ("template.json", "reference.npz", "keyframes.npz", "sample.csv")
    checksums = {name: hashlib.sha256((src/name).read_bytes()).hexdigest() for name in files}
    meta["planting_source"] = dict(path=str(src), version=meta["version"],
                                   code_sha=meta["code_sha"], sha256=checksums)
    meta.update(version=WALK_VERSIONS["v15"], generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                code_sha=os.environ.get("LAPTOP_CODE_SHA") or subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True).strip())
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".planting-") as tmp:
        trial = Path(tmp)/dst.name
        trial.mkdir()
        for name in ("keyframes.npz", "sample.csv"):
            shutil.copy2(src/name, trial/name)
        (trial/"template.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        np.savez_compressed(trial/"reference.npz", **data)
        trial.rename(dst)


def reproject(args):
    """Reuse a published v13 trial with exact preservation outside the raise."""
    src = args.source.resolve()
    dst = args.out
    if dst.exists() or src in dst.parents:
        raise ValueError("Use a new output directory outside the v13 source trial")
    meta = json.loads((src/"template.json").read_text())
    if (meta["version"],meta["mode"]) != ("v13-walk-arm","walk_close"):
        raise ValueError("Expected a v13 walk_close source trial")
    with np.load(src/"reference.npz",allow_pickle=False) as saved:
        data = dict(saved)
    native = np.loadtxt(src/"sample.csv",delimiter=",",ndmin=2)
    if native.shape != (len(data["timestamps"]),36) or not np.allclose(
            native[:,7:],data["raw_dof"],rtol=0.,atol=1.e-7):
        raise ValueError("Joined native sample does not match the source reference")
    start = Rotation.from_euler("z",meta["start_yaw"])
    root = start.apply(native[:,:3])+np.r_[meta["start_xy"],0.]
    orientation = start*Rotation.from_quat(native[:,[4,5,6,3]])
    if (not np.allclose(root,data["raw_root_trans_offset"],rtol=0.,atol=1.e-7)
            or (orientation.inv()*Rotation.from_quat(data["raw_root_rot"])).magnitude().max()>1.e-7):
        raise ValueError("Native walk world transform differs from the v13 reference")
    project_planted_reference(data,G1(args.kimodo),meta)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent,prefix=".raise-") as tmp:
        stage = Path(tmp)/"trial"
        stage.mkdir()
        for name in ("keyframes.npz","sample.csv"):
            shutil.copy2(src/name,stage/name)
        for name in ("segments","sample_example"):
            shutil.copytree(src/name,stage/name)
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        inputs = ["template.json","reference.npz","sample.csv","keyframes.npz"]
        for segment in meta["segments"]:
            inputs.extend(f"{segment['directory']}/{name}" for name in
                          ("sample.csv","sample.npz","constraints.json"))
        meta["reprojection"] = dict(source_directory=str(src),source_version=meta["version"],
            source_code_sha=meta["code_sha"],source_generator_sha256=meta["generator_sha256"],
            input_sha256={name:digest(src/name) for name in inputs})
        meta.update(version="v14-bounded-raise",kimodo_root=str(args.kimodo),
            generator_sha256=digest(Path(__file__)),code_sha=os.environ.get("LAPTOP_CODE_SHA") or
            subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path(__file__).resolve().parent,text=True).strip())
        (stage/"template.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        np.savez_compressed(stage/"reference.npz",**data)
        stage.rename(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "align", "reproject", "stabilize", "stabilize_front"))
    parser.add_argument("--source", type=Path, help="Published native trial for revision")
    parser.add_argument("--kimodo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asset", choices=ASSETS, default="00015")
    parser.add_argument("--mode", choices=("close_only", "walk_close"), default="close_only")
    parser.add_argument("--walk-version", choices=WALK_VERSIONS, default="v14")
    parser.add_argument("--interaction-profile", choices=INTERACTION_PROFILES, default="legacy")
    parser.add_argument("--walk-guide", type=Path, help="GRAIL guide NPZ or library JSON exported by walk_compare")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.kimodo = args.kimodo.resolve()
    if args.mode == "walk_close" and args.walk_version in GUIDED_WALKS and args.walk_guide is None:
        parser.error("Guided walks require --walk-guide")
    if args.mode == "close_only" and args.walk_version not in {"v14",*FRONT_VERSIONS}:
        parser.error("close_only supports v14 and the front-facing versions")
    if args.command in ("reproject", "stabilize", "stabilize_front") and args.source is None:
        parser.error(f"{args.command} requires --source")
    {"prepare":prepare,"align":align,"reproject":reproject,"stabilize":stabilize,
     "stabilize_front":stabilize_front}[args.command](args)
