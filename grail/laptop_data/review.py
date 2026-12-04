"""Measure a laptop reference and extract its stage frames for local visual review."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def plot_review(directory, ref, geom, stages):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation

    t = ref["timestamps"]
    fig, axes = plt.subplots(4,1,figsize=(9,8),sharex=True,layout="constrained")
    axes[0].plot(t,np.rad2deg(ref["expected_angle_rad"]),"--",label="Keyframe target")
    axes[0].plot(t,np.rad2deg(ref["hinge_angle_rad"]),label="Reconstructed reference")
    axes[0].axhline(10,color=".45",lw=.8,ls=":")
    names = list(ref["dof_names"])
    for axis in ("roll","pitch","yaw"):
        axes[1].plot(t,np.rad2deg(ref["dof"][:,names.index("right_wrist_"+axis+"_joint")]),label=axis)
    for finger in ("thumb_2","index_1","middle_1"):
        axes[2].plot(t,1e3*geom["right_hand_"+finger+"_link"],label=finger.split("_")[0])
    command = ref.get("finger_command",ref["hand_closure"])[:,1]
    axes[3].plot(t,command,label="Motor command",color="#4b647c",
                 drawstyle="steps-post" if "finger_command" in ref else "default")
    if "finger_travel" in ref:
        axes[3].plot(t,ref["finger_travel"][:,1],label="Reference opening-to-closing travel",ls="--")
    fixture = directory/"contact_fixture.npz"
    if fixture.exists():
        with np.load(fixture) as trace:
            ct = trace["timestamps"]
            axes[0].plot(ct,np.rad2deg(trace["hinge_angle_rad"]),label="Free lid in PhysX",color="#262626")
            normal = Rotation.from_quat(trace["lid_quat_xyzw"]).as_matrix()[:,:,2]
            forces = np.einsum("tij,tj->ti",trace["finger_forces_w"][:,:3],normal)
            force_axis = axes[3].twinx()
            for i,label in enumerate(("Thumb","Index","Middle")):
                force_axis.plot(ct,forces[:,i],lw=.9,alpha=.75,label=label+" force")
            force_axis.set_ylabel("Lid-normal force (N)")
            force_axis.legend(loc="lower right",ncol=3,fontsize=8)
            axes[0].fill_between(ct,0,1,where=trace["pinch"],transform=axes[0].get_xaxis_transform(),
                                 color="#47a374",alpha=.16,label="Measured pinch")
            if "palm_up" in trace:
                axes[1].plot(ct,np.rad2deg(np.arcsin(trace["palm_up"].clip(-1,1))),
                             color=".25",ls=":",label="Palm elevation")
                axes[0].fill_between(ct,0,1,where=trace["clear_steps"]>0,
                                     transform=axes[0].get_xaxis_transform(),color="#8299b5",
                                     alpha=.15,label="Hand clear")
                axes[0].fill_between(ct,0,1,where=trace["pair_press"]&trace["released"],
                                     transform=axes[0].get_xaxis_transform(),color="#ef8b30",
                                     alpha=.26,label="Two-finger load")
    for ax,label in zip(axes,("Lid angle (deg)","Wrist angle (deg)","Distance to grip (mm)","Finger travel")):
        ax.set_ylabel(label)
        ax.legend(loc="upper right",ncol=3,fontsize=8)
        ax.grid(alpha=.2)
        for stage in ("pinch","withdraw","outside","closed"):
            if stage in stages:
                ax.axvline(t[stages[stage]],color=".5",lw=.7,ls=":")
    axes[-1].set_xlabel("Time (s)")
    axes[3].set_ylim(-.08,1.12)
    fig.savefig(directory/"review.png",dpi=150)
    plt.close(fig)


def compare_human(directory, source, ref, stages, physical=False):
    """Align by named events, showing both original clocks on the comparison."""
    template = json.loads((directory/"template.json").read_text())
    sources = [template["human_reference"], *template.get("human_reference_alternates",[])]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    meta = next((m for m in sources if m["sha256"] == digest), None)
    if meta is None:
        raise ValueError("Human video differs from the template's recorded source")
    pairs = sorted((ref["timestamps"][stages[s]],float(v)) for s,v in meta["stage_times_s"].items() if s in stages)
    robot_t, human_t = np.asarray(pairs).T
    if len(pairs)<2 or np.any(np.diff(robot_t)<=0) or np.any(np.diff(human_t)<0):
        raise ValueError("Invalid chronological phase correspondence")
    human = cv2.VideoCapture(str(source))
    if physical:
        with np.load(directory/"contact_fixture.npz") as trace:
            times = trace["timestamps"]
            video_fps = float(trace["fps"])
        robot_video = directory/"contact_fixture_views.mp4"
        out = directory/"human_contact_fixture_comparison.mp4"
    else:
        times = ref["timestamps"]
        video_fps = float(ref["fps"])
        robot_video = directory/"reference_views.mp4"
        out = directory/"human_comparison.mp4"
    if digest != sources[0]["sha256"]:
        out = out.with_stem(out.stem+"_"+source.stem[:8])
    if not robot_video.is_file():
        # replay --render-hz uses endpoint-inclusive nearest source indices.
        sampled = robot_video.with_name(robot_video.name.replace("_views.mp4","_cpu_15hz_views.mp4"))
        if not sampled.is_file():
            raise FileNotFoundError(robot_video)
        robot_video = sampled
        robot = cv2.VideoCapture(str(sampled))
        count = int(robot.get(cv2.CAP_PROP_FRAME_COUNT))
        times = times[np.rint(np.linspace(0,len(times)-1,count)).astype(int)]
        video_fps = robot.get(cv2.CAP_PROP_FPS)
    else:
        robot = cv2.VideoCapture(str(robot_video))
    try:
        frames = []
        while True:
            ok, frame = human.read()
            if not ok:
                break
            frames.append(cv2.resize(frame,(216,384),interpolation=cv2.INTER_AREA))
        fps = human.get(cv2.CAP_PROP_FPS)
        if not frames or human_t[-1] >= len(frames)/fps:
            raise ValueError("Human reference does not cover the annotated events")
        width = int(robot.get(cv2.CAP_PROP_FRAME_WIDTH))+216
        height = int(robot.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{width}x{height}",
               "-r",str(video_fps),"-i","pipe:0","-c:v","libx264","-pix_fmt","yuv420p",str(out)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
            for sec in times:
                ok, sim = robot.read()
                if not ok:
                    raise ValueError("Robot video ended before the reference")
                if not robot_t[0] <= sec <= robot_t[-1]:
                    continue
                h = float(np.interp(sec,robot_t,human_t))
                real = frames[min(round(h*fps),len(frames)-1)].copy()
                cv2.rectangle(real,(0,0),(216,27),(28,28,28),-1)
                cv2.putText(real,f"Human  {h:.2f}s",(7,20),0,.50,(255,255,255),1,cv2.LINE_AA)
                writer.stdin.write(np.hstack((real,sim)).tobytes())
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("Could not encode the human comparison")
    finally:
        human.release()
        robot.release()


def review(directory, sheets, human_video=None):
    from grail.laptop_data.qualify import planted_raise_metrics

    ref = np.load(directory / "reference.npz")
    geom = np.load(directory / "geometry.npz")
    t = ref["timestamps"]
    if not np.array_equal(t, geom["timestamps"]):
        raise ValueError("Rendered geometry and reference have different timestamps")
    joints = list(ref["dof_names"])
    dof = np.rad2deg(ref["dof"])
    arm = [i for i,n in enumerate(joints) if n.startswith("right_") and
           any(s in n for s in ("shoulder", "elbow", "wrist"))]
    wrists = [joints.index("right_wrist_"+j+"_joint") for j in ("roll","pitch","yaw")]
    stage_idx = dict(zip(ref["stage_names"].tolist(), ref["stage_frames"].tolist()))
    template_path = directory/"template.json"
    template = json.loads(template_path.read_text()) if template_path.is_file() else {}
    planted_frame = template.get("walk_approach",{}).get("stop_frame",stage_idx["pregrasp"])
    manipulation = slice(stage_idx["pregrasp"], None)
    speed = np.diff(dof[manipulation][:,arm], axis=0) / np.diff(t[manipulation])[:,None]
    elbow = dof[manipulation,joints.index("right_elbow_joint")]
    ankles = geom["ankle_xyz"][planted_frame:,:,:2]
    report = dict(frames=len(t), fps=float(ref["fps"]), peak_arm_speed_deg_s=float(abs(speed).max()),
        wrist_peak_deg=np.max(abs(dof[manipulation][:,wrists]),axis=0).tolist(),
        elbow_range_deg=[float(elbow.min()),float(elbow.max())],
        planted_ankle_excursion_m=np.linalg.norm(ankles-ankles[:1],axis=-1).max(0).tolist(), stages={})
    report.update(planted_raise_metrics(ref,template))
    report["post_pregrasp_right_arm_peak_deg_s"] = report["peak_arm_speed_deg_s"]
    report["peak_arm_speed_deg_s"] = max(report["peak_arm_speed_deg_s"],report.get("planted_raise_peak_deg_s",0.))
    for stage, i in stage_idx.items():
        report["stages"][stage] = dict(time_s=float(t[i]), wrist_deg=dof[i,wrists].tolist(),
            thumb_to_grip_mm=float(1000*geom["right_hand_thumb_2_link"][i]),
            index_to_grip_mm=float(1000*geom["right_hand_index_1_link"][i]),
            expected_deg=float(np.rad2deg(ref["expected_angle_rad"][i])),
            raw_deg=float(np.rad2deg(ref["raw_angle_rad"][i])),
            reconstructed_deg=float(np.rad2deg(ref["hinge_angle_rad"][i])))
    fixture_file = directory / "contact_fixture.npz"
    if fixture_file.exists():
        trace = np.load(fixture_file)
        ct = trace["timestamps"]
        force = np.linalg.norm(trace["finger_forces_w"],axis=-1)
        before = ct < t[stage_idx["pinch"]]
        active = trace.get("two_face_contact",trace["pinch"]).astype(bool)
        first = np.flatnonzero(active)
        edges = np.diff(np.r_[0, active, 0].astype(int))
        runs = np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
        from scipy.spatial.transform import Rotation
        normal = Rotation.from_quat(trace["lid_quat_xyzw"]).as_matrix()[:,:,2]
        signed = np.einsum("tij,tj->ti", trace["finger_forces_w"][:,:3],normal)
        outside = signed[:,1:] < -.12
        report["fixture"] = dict(pinch_time_s=float(active.sum()/trace["fps"]),
            three_finger_opposition_s=float(((signed[:,0]>.12) & outside.all(1)).sum()/trace["fps"]),
            outer_index_contact_s=float(outside[:,0].sum()/trace["fps"]),
            outer_middle_contact_s=float(outside[:,1].sum()/trace["fps"]),
            longest_pinch_s=float(runs.max(initial=0)/trace["fps"]),
            drop_before_pinch_label_deg=float(np.rad2deg(ref["hinge_angle_rad"][0]-trace["hinge_angle_rad"][before].min())),
            first_measured_pinch_s=float(ct[first[0]]) if len(first) else None,
            drop_before_measured_pinch_deg=float(np.rad2deg(ref["hinge_angle_rad"][0]-
                trace["hinge_angle_rad"][:first[0]+1].min())) if len(first) else None,
            peak_pregrasp_force_n=float(force[before].max()),
            max_base_shift_m=float(trace["base_shift_m"].max()), success=bool(trace["success"].any()))
        if "second_press" in trace:
            def first_time(mask):
                indices = np.flatnonzero(mask)
                return float(ct[indices[0]]) if len(indices) else None

            phase_times = dict(pinch=first_time(active), withdraw=first_time(trace["released"]),
                               outside=first_time(trace["second_press"]),
                               closed=first_time(trace["second_press"] & (abs(trace["hinge_angle_rad"])<=np.deg2rad(1.))))
            source = template.get("human_reference",{}).get("stage_times_s",{})
            report["measured_phase_times_s"] = phase_times
            report["phase_offset_from_primary_human_s"] = {
                key:float(value-t[stage_idx["pregrasp"]]-source[key]) for key,value in phase_times.items()
                if key in source and value is not None}
    sheets.mkdir(parents=True,exist_ok=True)
    video = cv2.VideoCapture(str(directory / "reference_views.mp4"))
    timeline = []
    keyframes = []
    count = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if count in stage_idx.values():
            keyframes.append(cv2.resize(frame,(960,256),interpolation=cv2.INTER_AREA))
        timeline.append(cv2.resize(frame,(288,77),interpolation=cv2.INTER_AREA))
        count += 1
    video.release()
    if count != len(t):
        raise ValueError(f"Video has {count} frames but NPZ has {len(t)}")
    cv2.imwrite(str(sheets / "stages.jpg"),np.vstack(keyframes))
    for start in range(0,len(timeline),30):
        tiles = timeline[start:start+30]
        tiles += [np.zeros_like(tiles[0])]*(30-len(tiles))
        sheet = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,30,5)])
        cv2.imwrite(str(sheets / f"timeline_{start:04d}.jpg"),sheet)
    (directory / "review.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    plot_review(directory,ref,geom,stage_idx)
    if human_video is not None:
        if human_video.is_dir():
            sources = [template["human_reference"],*template.get("human_reference_alternates",[])]
            videos = [human_video/source["filename"] for source in sources]
        else:
            videos = [human_video]
        for source in videos:
            compare_human(directory,source,ref,stage_idx)
            if (directory/"contact_fixture_views.mp4").is_file():
                compare_human(directory,source,ref,stage_idx,physical=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--sheets",type=Path,required=True)
    parser.add_argument("--human-video",type=Path)
    args = parser.parse_args()
    result = review(args.directory,args.sheets,args.human_video)
    print(json.dumps({k:v for k,v in result.items() if k!="stages"},indent=2))
