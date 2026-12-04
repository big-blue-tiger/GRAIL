"""Contact-driven G1 laptop closing. Positions are metres and angles are radians."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_inv, quat_mul, yaw_quat

from gear_sonic.envs.env_utils.joint_utils import get_body_joint_indices
from gear_sonic.utils.laptop_fingers import binary_commands
from gear_sonic.envs.manager_env.mdp.observations import table_edge_line_b


TIP_LINKS = [f"{s}_hand_{f}_link" for s in ("right", "left")
             for f in ("thumb_2", "index_1", "middle_1", "palm", "thumb_1", "index_0", "middle_0", "thumb_0")]
HINGE = {"00006": (.110, 0, .01685), "00014": (.0975, 0, .01260), "00015": (.110, 0, .01785)}
GRIP = {"00006": (-.210, -.105, .00190), "00014": (-.185, -.105, .00280),
        "00015": (-.212, -.105, .00155)}


class ReferenceBank:
    """Pack variable-length samples once. Never create this bank during independent inference."""

    def __init__(self, directory, asset_ids, body_names, device, usd_dir):
        records, offsets, limits, starts, rates, assets, bases, angles = [], [], [], [], [], [], [], []
        length = 0
        self.provenance = []
        self.geometry = {}
        stances = []
        root = Path(directory)
        manifest = root / "selected.json"
        if manifest.is_file():
            selected = json.loads(manifest.read_text())["references"]
            usd_hashes = {k:hashlib.sha256((Path(usd_dir)/(k+".usda")).read_bytes()).hexdigest() for k in asset_ids}
            files = [root / item["path"] for item in selected]
            for file,item in zip(files,selected):
                if (item["asset"] in usd_hashes and item.get("usd_sha256") is not None
                        and item["usd_sha256"] != usd_hashes[item["asset"]]):
                    raise ValueError(f"Training articulation differs from the tested fixture for {file}")
                if hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError(f"Selected reference changed at {file}")
        else:
            files = sorted(p for p in root.rglob("reference.npz") if not p.parent.name.startswith("."))
        for file in files:
            with np.load(file, allow_pickle=False) as ref:
                asset = str(ref["asset"])
                if asset not in asset_ids:
                    continue
                names = list(ref["dof_names"])
                q = ref["dof"][:, [names.index(n) for n in body_names]]
                t = ref["timestamps"]
                if len(t) < 2 or not np.allclose(np.diff(t), 1 / ref["fps"]):
                    raise ValueError(f"Invalid timestamps in {file}")
                v = np.gradient(q, t, axis=0)
                root_xyz = ref["root_trans_offset"]
                angular = (Rotation.from_quat(ref["root_rot"][1:]) *
                           Rotation.from_quat(ref["root_rot"][:-1]).inv()).as_rotvec() / np.diff(t)[:,None]
                root_velocity = np.c_[np.gradient(root_xyz,t,axis=0),
                                      np.vstack([angular[0], (angular[1:]+angular[:-1])*.5, angular[-1]])]
                travel = ref["finger_travel"] if "finger_travel" in ref else ref["hand_closure"]
                frames = np.concatenate((q,v,root_xyz,ref["root_rot"][:,[3,0,1,2]],
                                         2*binary_commands(ref)-1,travel,root_velocity),axis=1)
                if not np.isfinite(frames).all():
                    raise ValueError(f"Nonfinite reference in {file}")
                records.append(frames)
                offsets.append(length)
                limits.append(length+len(t)-1)
                starts.append(int(ref["stage_frames"][list(ref["stage_names"]).index("pinch")]))
                assets.append(asset)
                rates.append(float(ref["fps"]))
                bases.append(ref["base_pos"][0])
                angles.append(float(ref["hinge_angle_rad"][0]))
                template = json.loads(file.with_name("template.json").read_text())
                with np.load(file.with_name("keyframes.npz")) as authored:
                    authored_pose = authored["qpos_xyzw"][list(ref["stage_names"]).index("pregrasp")]
                stance = np.asarray(template.get("stance_offset_xy",authored_pose[:2]-np.array(template["hinge"][:2])))
                stances.append(stance)
                geometry = dict(hinge=(np.array(template["hinge"])-template["base"]).tolist(),
                                grip=template["grip"], stance=stance.tolist())
                stored = self.geometry.setdefault(asset,dict(**geometry,stations=[]))
                if any(not np.allclose(stored[k],geometry[k],atol=1e-5) for k in ("grip","hinge")):
                    raise ValueError(f"Inconsistent hinge or grasp point within selected data for {asset}")
                stored["stations"].append([float(template["base"][2]),angles[-1],*stance.tolist()])
                self.provenance.append(dict(path=str(file), sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    template_sha256=hashlib.sha256(file.with_name("template.json").read_bytes()).hexdigest(),
                    keyframes_sha256=hashlib.sha256(file.with_name("keyframes.npz").read_bytes()).hexdigest(),
                    asset=asset, seed=template["seed"], version=template.get("version"),
                    human_reference=template.get("human_reference"),
                    human_reference_alternates=template.get("human_reference_alternates", []),
                    code_sha=template.get("code_sha", template.get("git_sha"))))
                length += len(t)
        if not all(a in assets for a in asset_ids):
            raise ValueError(f"Selected references in {directory} must cover {asset_ids}")
        self.rows = torch.as_tensor(np.concatenate(records), device=device, dtype=torch.float32)
        self.stance = torch.as_tensor(np.asarray(stances),device=device,dtype=torch.float32)
        self.offset, self.last, self.pinch = [torch.tensor(x, device=device) for x in (offsets, limits, starts)]
        self.rate, self.base, self.angle = [torch.as_tensor(np.asarray(x), device=device, dtype=torch.float32)
                                           for x in (rates, bases, angles)]
        self.choices = [torch.tensor([i for i, a in enumerate(assets) if a == key], device=device)
                        for key in asset_ids]


class LaptopTask(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.laptop = env.scene["laptop"]
        self.table = env.scene["table"]
        self.robot_anchor_body_index = self.robot.find_bodies("pelvis")[0][0]
        self.tip_ids = self.robot.find_bodies(TIP_LINKS[:3], preserve_order=True)[0]
        feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.foot_ids = self.robot.find_bodies(feet, preserve_order=True)[0]
        self.foot_sensor_ids = env.scene["contact_forces"].find_bodies(feet, preserve_order=True)[0]
        self.lid = self.laptop.find_bodies("lid")[0][0]
        self.body_ids = get_body_joint_indices(self.robot)
        self.body_names = [self.robot.joint_names[i] for i in self.body_ids]
        self.hands = []
        for side in ("left", "right"):
            mapping = env.cfg.config["finger_primitive"]["primitive_action_map"][side]
            ids = self.robot.find_joints(mapping["dof_names"], preserve_order=True)[0]
            self.hands.append((ids, torch.tensor(mapping["pos_0"],device=self.device),
                               torch.tensor(mapping["pos_1"],device=self.device)))
        self.asset_ids = env.cfg.config["laptop_assets"]
        self.env_ids = torch.arange(env.num_envs, device=self.device)
        self.asset_index = self.env_ids % len(self.asset_ids)
        self.axis_y = torch.zeros((env.num_envs, 3), device=self.device)
        self.axis_y[:, 1] = 1.
        self.down_dir = torch.zeros_like(self.axis_y)
        self.down_dir[:, 2] = -1.
        self.mode = env.cfg.config["laptop_mode"]
        self.independent = env.cfg.config["laptop_independent"]
        self.bank = None if self.independent else ReferenceBank(
            env.cfg.config["reference_directory"], self.asset_ids, self.body_names, self.device,
            env.cfg.config["laptop_usd_dir"])
        geometry = self.bank.geometry if self.bank is not None else env.cfg.config.get("laptop_geometry")
        if geometry is None:
            geometry = {k: dict(hinge=HINGE[k], grip=GRIP[k], stance=[-.405, .035]) for k in self.asset_ids}
        self.geometry = geometry
        self.hinge, self.grip, self.stance_offset = [
            torch.as_tensor([geometry[k][f] for k in self.asset_ids],
                            dtype=torch.float32, device=self.device)[self.asset_index]
            for f in ("hinge", "grip", "stance")]
        self.use_teacher = self.bank is not None
        self.sample = torch.zeros_like(self.env_ids)
        self.start_frame = torch.zeros_like(self.env_ids)
        self.start_base = torch.zeros_like(self.grip)
        self.start_angle = torch.zeros(env.num_envs, device=self.device)
        self.best_angle = torch.zeros_like(self.start_angle)
        self.held = torch.zeros_like(self.env_ids)
        self.ever_grasped = torch.zeros_like(self.held, dtype=torch.bool)
        self.clear_steps = torch.zeros_like(self.held)
        self.released = torch.zeros_like(self.ever_grasped)
        self.second_press = torch.zeros_like(self.ever_grasped)
        self.finished_under_load = torch.zeros_like(self.ever_grasped)
        self.gripping_palm_normal = torch.zeros_like(self.axis_y)
        self.recontact_angle = torch.zeros_like(self.start_angle)
        self.pair_progress = torch.zeros_like(self.start_angle)
        self.wrist_id = self.robot.find_bodies("right_wrist_yaw_link")[0][0]
        self.used_left = torch.zeros_like(self.ever_grasped)
        self.near = torch.zeros_like(self.ever_grasped)
        self.step_id = -1
        self.metrics = {k: torch.zeros_like(self.start_angle) for k in
                        ("approached","pinched","withdrawn","two_finger_return","closed")}

    @property
    def command(self):
        return self.laptop.data.joint_pos

    @property
    def robot_anchor_quat_w(self):
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def grasp_w(self):
        return self.laptop.data.body_pos_w[:, self.lid] + quat_apply(
            self.laptop.data.body_quat_w[:, self.lid], self.grip)

    def _resample_command(self, env_ids):
        ids = self.env_ids[env_ids]
        n = len(ids)
        local = self._env.scene.env_origins[ids]
        root = self.robot.data.default_root_state[ids].clone()
        joints = self.robot.data.default_joint_pos[ids].clone()
        speeds = torch.zeros_like(joints)
        travel = torch.zeros((n,2),device=self.device)
        if self.bank is not None:
            bank = self.bank
            for i, choices in enumerate(bank.choices):
                selected = ids[self.asset_index[ids] == i]
                self.sample[selected] = choices[torch.randint(len(choices), (len(selected),), device=self.device)]
            s = self.sample[ids]
            frame = torch.zeros_like(ids)
            if self.mode == "walk_close":
                frame = (torch.rand(n, device=self.device)*bank.pinch[s]).long()
                frame[torch.rand(n, device=self.device)<.5] = 0
            self.start_frame[ids] = frame
            self.stance_offset[ids] = bank.stance[s]
            row = bank.rows[bank.offset[s]+frame]
            joints[:, self.body_ids] = row[:, :29]
            if self.mode == "walk_close":
                speeds[:, self.body_ids] = row[:,29:58]
                root[:,7:13] = row[:,69:75]
            root[:, :7] = row[:, 58:65]
            travel = row[:,67:69]
            base, angle = bank.base[s].clone(), bank.angle[s]
        else:
            base = torch.zeros((n, 3), device=self.device)
            base[:, 2] = .75
            angle = torch.full((n,), math.radians(75.), device=self.device)
            if self.mode == "close_only":
                # The model bundle includes a single independent precontact reset pose.
                pose = self._env.cfg.config["pregrasp_pose"]
                root[:, :7] = root.new_tensor(pose["root_wxyz"])
                joints[:, self.body_ids] = joints.new_tensor([pose["body_rad"][k] for k in self.body_names])
                travel[:] = root.new_tensor(pose.get("finger_travel", [0.,0.]))
            else:
                cases = self._env.cfg.config.get("laptop_evaluation_cases")
                values = (torch.rand((n, 7), device=self.device) if cases is None else
                          torch.as_tensor(cases, device=self.device, dtype=root.dtype)[ids])
                base[:, :2] = (values[:, :2]-.5)*.1
                base[:, 2] = .7+.1*values[:, 2]
                angle = torch.deg2rad(60.+30.*values[:, 3])
                # Scene-only calibration: each row holds tabletop height,
                # opening angle and the corresponding feasible station XY.
                for i,key in enumerate(self.asset_ids):
                    table = self.geometry[key].get("stations", [])
                    if not table:
                        continue
                    mask = self.asset_index[ids] == i
                    data = base.new_tensor(table)
                    cost = ((base[mask,2:3]-data[:,0])/.10).square()
                    cost += ((angle[mask,None]-data[:,1])/math.radians(30)).square()
                    self.stance_offset[ids[mask]] = data[cost.argmin(1),2:4]
                distance = (1.+3.*values[:, 4]).sqrt()
                bearing = (2.*values[:, 5]-1.)*math.radians(75.)
                yaw = bearing+(2.*values[:, 6]-1.)*math.radians(6.)
                root[:, :2] = base[:, :2]+self.hinge[ids, :2]+self.stance_offset[ids]
                root[:, :2] -= distance[:, None]*torch.stack([bearing.cos(), bearing.sin()], 1)
                root[:, 3:7] = torch.stack([torch.cos(yaw/2), 0*yaw, 0*yaw, torch.sin(yaw/2)], -1)
        root[:, :3] += local
        root[:, 2] += .001
        term = self._env.action_manager.get_term("joint_pos")
        for j,(finger_ids,opening,closing) in enumerate(self.hands):
            target = torch.lerp(opening,closing,travel[:,j:j+1])
            joints[:,finger_ids] = target*term._scale[ids][:,finger_ids]+term._offset[ids][:,finger_ids]
        self.robot.write_root_state_to_sim(root, env_ids=ids)
        self.robot.write_joint_state_to_sim(joints, speeds, env_ids=ids)
        state = self.laptop.data.default_root_state[ids].clone()
        state[:, :3] = base+local
        state[:, 2] += .001
        self.laptop.write_root_state_to_sim(state, env_ids=ids)
        self.laptop.write_joint_state_to_sim(angle[:, None], torch.zeros_like(angle[:, None]), env_ids=ids)
        self.start_base[ids] = state[:, :3]
        self.best_angle[ids] = self.start_angle[ids] = angle
        table = self.table.data.default_root_state[ids].clone()
        table[:, :3] = local + table.new_tensor([.14,0.,-.02])
        table[:, 2] += base[:, 2]
        self.table.write_root_state_to_sim(table, env_ids=ids)
        self.held[ids] = 0
        self.clear_steps[ids] = 0
        self.released[ids] = self.second_press[ids] = False
        self.finished_under_load[ids] = False
        self.gripping_palm_normal[ids] = 0.
        self.recontact_angle[ids] = 0.
        self.pair_progress[ids] = 0.
        self.ever_grasped[ids] = self.used_left[ids] = self.near[ids] = False

    def teacher_features(self):
        if not self.use_teacher:
            return self.start_angle.new_zeros((self.num_envs, 642))
        b, s = self.bank, self.sample
        time = self._env.episode_length_buf[:, None]*self._env.step_dt + .1*torch.arange(10, device=self.device)
        idx = b.offset[s, None] + self.start_frame[:, None] + torch.round(time*b.rate[s, None]).long()
        row = b.rows[torch.minimum(idx, b.last[s, None])]
        heading = yaw_quat(self.robot.data.body_quat_w[:, self.robot_anchor_body_index])
        rel = quat_mul(quat_inv(heading)[:, None].expand(-1,10,-1), row[:, :, 61:65])
        ori = matrix_from_quat(rel)[..., :2].reshape(self.num_envs,10,6)
        # SONIC TrackingCommand concatenates all future positions, then all
        # velocities, before reshaping the flat command into ten 58-D blocks.
        cmd = torch.cat([row[:, :, :29].flatten(1), row[:, :, 29:58].flatten(1)], 1).reshape(-1,10,58)
        return torch.cat([torch.cat([cmd, ori], -1).flatten(1), row[:, 0, 65:67]], -1)

    def measure(self):
        step = self._env.common_step_counter
        if self.step_id == step:
            return
        self.step_id = step
        r, l = self.robot.data, self.laptop.data
        q = l.joint_pos[:, 0]
        forces = self._env.scene["lid_contacts"].data.force_matrix_w[:, 0]
        mags = torch.linalg.vector_norm(forces, dim=-1)
        opposed = (forces[:, :1]*forces[:, 1:3]).sum(-1) < -.2*mags[:, :1]*mags[:, 1:3]
        lid_normal = matrix_from_quat(l.body_quat_w[:, self.lid])[:, :, 2]
        normal_force = (forces[:, :3]*lid_normal[:,None]).sum(-1)
        # Force on the lid points outwards for the thumb on the screen side,
        # inwards for the index/middle fingers on its outer face.
        opposite_faces = ((normal_force[:, :1]>.5*mags[:, :1]) &
                          (normal_force[:, 1:3]<-.5*mags[:, 1:3]))
        self.distance = torch.linalg.vector_norm(r.body_pos_w[:, self.tip_ids]-self.grasp_w[:, None], dim=-1)
        pinch = ((mags[:, :1]>.12) & (mags[:, 1:3]>.12) & opposed & opposite_faces &
                 (self.distance[:, :1]<.07) & (self.distance[:, 1:]<.07)).any(1)
        self.two_face_contact = pinch
        pinch = pinch & (self.ever_grasped | (torch.minimum(self.best_angle,q) >= self.start_angle-math.radians(3.)))
        contact_history = self._env.scene["lid_contacts"].data.force_matrix_w_history[:,:,0]
        substep_contact = contact_history.square().sum(-1) > .12**2
        self.used_left |= substep_contact[:,:,8:].any(dim=(1,2))
        right = substep_contact[:,:,:8].any(dim=(1,2))
        self.ever_grasped |= pinch
        # The distal fingers curl from local +X towards +Y in the G1 wrist frame.
        palm_normal = matrix_from_quat(r.body_quat_w[:, self.wrist_id])[:,:,1]
        partial = (q > math.radians(3.)) & (q < self.start_angle-math.radians(15.))
        detached = self.ever_grasped & partial & ~right & (self.distance.min(1).values > .055)
        start_clearance = detached & (self.clear_steps==0) & ~self.released
        self.gripping_palm_normal = torch.where(start_clearance[:,None], palm_normal,self.gripping_palm_normal)
        self.clear_steps = torch.where(detached,self.clear_steps+1,0)
        self.released |= self.clear_steps >= math.ceil(.12/self._env.step_dt)
        self.palm_turn_cos = (self.gripping_palm_normal*palm_normal).sum(-1)
        self.palm_up = palm_normal[:,2]
        # Contact impulses can alternate between pads within one control
        # interval. Track both load sharing and exact substep simultaneity.
        history = contact_history[:,:,:3]
        substep_normal_force = (history*lid_normal[:,None,None]).sum(-1)
        pair = (substep_normal_force[:,:,1:3] < -.08).all(2) & (history[:,:,0].norm(dim=-1) < .12)
        self.simultaneous_pair = pair.any(1)
        outer_loaded = substep_normal_force[:,:,1:3] < -.08
        thumb_free = (history[:,:,0].norm(dim=-1) < .12).all(1)
        self.pair_press = outer_loaded.any(1).all(1) & thumb_free
        second = self.released & partial & self.pair_press & (self.palm_turn_cos < .5) & (self.palm_up > .15)
        self.recontact_angle = torch.where(second & ~self.second_press,q,self.recontact_angle)
        self.second_press |= second
        self.base_shift = torch.linalg.vector_norm(l.root_pos_w-self.start_base, dim=-1)
        self.base_up = matrix_from_quat(l.root_quat_w)[:, 2, 2]
        delta = l.root_pos_w-self.table.data.root_pos_w
        self.supported = ((delta[:, 0].abs()<.20) & (delta[:, 1].abs()<.49) &
                          ((delta[:, 2]-.02).abs()<.018) & (self.base_up>.94))
        stance = self.start_base[:, :2]+self.hinge[:, :2]+self.stance_offset
        self.stance_error = torch.linalg.vector_norm(r.root_pos_w[:, :2]-stance, dim=-1)
        self.near |= self.stance_error<.24
        self.standing = ((r.root_pos_w[:, 2]-self._env.scene.env_origins[:, 2]>.53)
                         & (r.projected_gravity_b[:, 2]<-.72))
        valid = ~self.used_left & self.supported & self.standing
        advancing = (pinch & ~self.released) | (self.second_press & self.pair_press)
        self.progress = (self.best_angle-q).clamp(0.,.15) * (valid & advancing)
        self.pair_progress += self.progress*self.second_press
        self.finished_under_load |= (valid & self.second_press & (q<=math.radians(10.))
                                     & self.pair_press & (self.progress>0))
        self.best_angle = torch.minimum(self.best_angle, q)
        closed = (valid & self.finished_under_load & (self.pair_progress >= math.radians(2.))
                  & (q <= math.radians(10.)) & (q >= -.035) & (right | (self.held>0)))
        self.held = torch.where(closed, self.held+1, 0)
        self.success = self.held >= math.ceil(.5/self._env.step_dt)
        self.metrics["approached"] = self.near.float()
        self.metrics["pinched"] = self.ever_grasped.float()
        self.metrics["withdrawn"] = self.released.float()
        self.metrics["two_finger_return"] = self.second_press.float()
        self.metrics["closed"] = self.success.float()
        self.pinch = pinch
        if self._env.cfg.config.get("capture_laptop_rollout", False):
            self.trace = self.snapshot(forces)

    def snapshot(self, forces=None):
        r, l = self.robot.data, self.laptop.data
        origin = self._env.scene.env_origins
        if forces is None:
            forces = self._env.scene["lid_contacts"].data.force_matrix_w[:, 0]
        fields = dict(root_trans_offset=r.root_pos_w-origin, root_rot=r.root_quat_w[:, [1,2,3,0]],
            dof=r.joint_pos, base_pos=l.root_pos_w-origin, base_quat_xyzw=l.root_quat_w[:, [1,2,3,0]],
            lid_pos=l.body_pos_w[:, self.lid]-origin, lid_quat_xyzw=l.body_quat_w[:, self.lid, [1,2,3,0]],
            hinge_angle_rad=l.joint_pos[:,0], hinge_speed_rad_s=l.joint_vel[:,0],
            grasp_xyz=self.grasp_w-origin, finger_forces_w=forces, standing=self.standing,
            right_distal_origins=r.body_pos_w[:, self.tip_ids]-origin[:,None],
            supported=self.supported, two_face_contact=self.two_face_contact, pinch=self.pinch,
            released=self.released, clear_steps=self.clear_steps, pair_press=self.pair_press,
            simultaneous_pair=self.simultaneous_pair, finished_under_load=self.finished_under_load,
            palm_turn_cos=self.palm_turn_cos, palm_up=self.palm_up, second_press=self.second_press,
            recontact_angle_rad=self.recontact_angle, pair_progress_rad=self.pair_progress,
            approached=self.near, grasped=self.ever_grasped,
            used_left=self.used_left, held_steps=self.held, base_shift_m=self.base_shift, base_up=self.base_up,
            ankle_xyz=r.body_pos_w[:,self.foot_ids]-origin[:,None], ankle_velocity_w=r.body_lin_vel_w[:,self.foot_ids],
            foot_force_w=self._env.scene["contact_forces"].data.net_forces_w[:,self.foot_sensor_ids],
            table_robot_force_n=self._env.scene["table_to_robot_contact_sensor"].data.force_matrix_w.norm(dim=-1).sum((1,2)),
            success=self.success,
            table_height=self.table.data.root_pos_w[:,2]-origin[:,2]+.02)
        return {name: value.detach().clone() for name, value in fields.items()}

    def _update_metrics(self): pass
    def _update_command(self): pass


@configclass
class LaptopCommandCfg(CommandTermCfg):
    class_type = LaptopTask
    resampling_time_range = (1.e8, 1.e8)


def teacher_obs(env):
    return env.command_manager.get_term("motion").teacher_features()


def laptop_state(env):
    task = env.command_manager.get_term("motion")
    l, r = task.laptop.data, task.robot.data
    idx = task.robot_anchor_body_index
    pos, quat = r.body_pos_w[:, idx], r.body_quat_w[:, idx]
    hand = r.body_pos_w[:, task.tip_ids].mean(1)
    line = table_edge_line_b(env, "motion", [.6,1.3,.04], "-X", asset_cfg=SceneEntityCfg("hand_frames"))
    return torch.cat([line, quat_apply_inverse(quat, l.root_pos_w-pos),
                      matrix_from_quat(quat_mul(quat_inv(quat), l.root_quat_w))[..., :2].reshape(-1,6),
                      quat_apply_inverse(quat, quat_apply(l.root_quat_w, task.axis_y)),
                      l.joint_pos, l.joint_vel, quat_apply_inverse(quat, task.grasp_w-hand)], -1)


def task_reward(env):
    t = env.command_manager.get_term("motion")
    t.measure()
    table_force = env.scene["table_to_robot_contact_sensor"].data.force_matrix_w.norm(dim=-1).sum((1,2))
    foot_speed = t.robot.data.body_lin_vel_w[:, t.foot_ids, :2].norm(dim=-1)
    grounded = env.scene["contact_forces"].data.net_forces_w[:, t.foot_sensor_ids, 2]>5.
    flat = torch.exp(-t.laptop.data.joint_pos[:,0].abs()/math.radians(4.))
    q = t.laptop.data.joint_pos[:,0]
    pregrasp = ~t.ever_grasped
    first_stroke = t.ever_grasped & ~t.released
    transfer = first_stroke & (q > math.radians(3.)) & (q < math.radians(30.))
    hand_clear = (t.distance.min(1).values/.08).clamp(0,1)
    second_approach = t.released & ~t.second_press
    up = (.5+.5*t.palm_up).clamp(0,1)
    outer_alignment = torch.exp(-14.*t.distance[:,1:3].mean(-1))
    return (pregrasp*(1.2*torch.exp(-2.5*t.stance_error)+3.*torch.exp(-18.*t.distance.mean(-1)))
            +2.*(t.pinch & first_stroke & ~transfer) + transfer*hand_clear
            +second_approach*up*outer_alignment + (t.released & t.pair_press)*(1.-t.palm_turn_cos)
            +40.*t.progress/env.step_dt + (2.+2.*flat)*(t.held>0) + (5.+3.*flat)*t.success/env.step_dt
            -12.*t.base_shift - 4.*(1.-t.base_up) - 1.5*table_force.clamp(0,1)
            -2.*(foot_speed*grounded).sum(-1) - 15.*(~t.standing) - 8.*t.used_left)


def task_done(env):
    t = env.command_manager.get_term("motion")
    t.measure()
    return t.success | ~t.standing | (t.base_shift>.16) | (t.base_up<.70) | t.used_left
