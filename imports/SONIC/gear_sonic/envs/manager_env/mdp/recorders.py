"""Custom recorder terms for the manager environment MDP."""

from __future__ import annotations

import json
import os
import pickle
from typing import TYPE_CHECKING

import cv2
import imageio
from isaaclab.managers import manager_term_cfg, recorder_manager
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from loguru import logger
import numpy as np
import torch
from tqdm import tqdm

if TYPE_CHECKING:
    from isaaclab import envs


@configclass
class RecordersCfg(recorder_manager.RecorderManagerBaseCfg):
    """Recorders terms for the MDP."""

    render_envs = None
    running_ref_root_height = None
    trajectory = None
    teacher_rollout = None
    object_goal = None
    object_position_success = None


class TeacherRolloutRecorderTerm(recorder_manager.RecorderTerm):
    """Export first teacher episodes only on timeout, independently of rendering."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.exporter = None

    def record_pre_step(self):
        from gear_sonic.utils.teacher_rollout import TeacherRolloutExporter

        if self.exporter is None:
            self.exporter = TeacherRolloutExporter(self._env, self.cfg.output_dir)
        return None, None

    def record_post_physics_decimation_step(self):
        self.exporter.record_contacts()
        return None, None

    def record_post_step(self):
        self.exporter.record()
        return None, None

    def close_writers(self):
        if self.exporter is not None:
            self.exporter.close()


@configclass
class TeacherRolloutRecorderCfg(manager_term_cfg.RecorderTermCfg):
    class_type = TeacherRolloutRecorderTerm
    output_dir: str = ""


class ObjectGoalRecorderTerm(recorder_manager.RecorderTerm):
    """Draw release and carry goals before GUI or camera rendering, including headless video."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.visualizer = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/ObjectGoal",
            markers={name: sim_utils.SphereCfg(
                radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            ) for name, color in (("release", (0.0, 1.0, 0.0)), ("carry", (0.0, 0.0, 1.0)))},
        ))

    def record_pre_step(self):
        command = self._env.command_manager.get_term("motion")
        release_pos, _ = command.get_release_target_pose()
        carry_pos, _ = command.get_carry_target_pose()
        self.visualizer.visualize(
            translations=torch.cat((release_pos, carry_pos)),
            marker_indices=torch.arange(2, device=release_pos.device).repeat_interleave(len(release_pos)),
        )
        return None, None


@configclass
class ObjectGoalRecorderCfg(manager_term_cfg.RecorderTermCfg):
    class_type = ObjectGoalRecorderTerm


class ObjectPositionSuccessRecorder(recorder_manager.RecorderTerm):
    """Record whether an episode reaches the final object goal radius."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def record_post_step(self):
        command = self._env.command_manager.get_term(self.cfg.command_name)
        ref_object_pos, _ = command.get_release_target_pose()
        current_object_pos = self._env.scene["object"].data.root_pos_w
        pos_error = torch.norm(ref_object_pos - current_object_pos, dim=-1)

        # Called before automatic resets, including on the episode's terminal step.
        self.succeeded |= pos_error < self.cfg.threshold
        self._env.extras["object_position_success"] = self.succeeded[self._env.reset_buf].float()
        return None, None

    def reset(self, env_ids=None):
        self.succeeded[slice(None) if env_ids is None else env_ids] = False


@configclass
class ObjectPositionSuccessRecorderCfg(manager_term_cfg.RecorderTermCfg):
    class_type = ObjectPositionSuccessRecorder
    command_name: str = "motion"
    threshold: float = 0.1


class RenderEnvsRecorderTerm(recorder_manager.RecorderTerm):
    """Recorder term for rendering environments with advanced features like text overlay and frame skipping."""

    cfg: RenderEnvsRecorderCfg

    def __init__(self, cfg: RenderEnvsRecorderCfg, env: envs.ManagerBasedEnv):
        super().__init__(cfg, env)
        self.cfg = cfg
        self.env = env

        # Determine save directory (backward compatibility)
        self.save_dir = self.cfg.video_save_path
        logger.info(f"=== Start recording video to {self.save_dir} ===")

        # Create directory if it doesn't exist
        os.makedirs(self.save_dir, exist_ok=True)
        self.video_writers = []
        self._writers_closed = False
        self.frame_id = 0
        self.first_render = True
        self._fixed_eye = None
        self._fixed_target = None
        self.value_overlay = None

    def enable_value_overlay(self, value_model, gamma, lam):
        """Enable raw GAE subtitles for reference-based evaluation only."""
        self.value_overlay = (value_model, gamma, lam)
        self.value_steps = []
        self.value_frame_steps = []

    @torch.no_grad()
    def _evaluate_value(self):
        obs = self.env.wrapper.process_raw_obs(self.env.obs_buf, flatten_dict_obs=True)
        return self.value_overlay[0].evaluate(obs_dict=obs).reshape(self.env.num_envs, -1).cpu().clone()

    def record_pre_step(self):
        if self.value_overlay is not None:
            # Capture s_t together with V(s_t), before the action and any automatic reset.
            self._step_value = self._evaluate_value()
            self._record_frame()
        return None, None

    def _initialize_writers(self):
        """Initialize video writers for each environment."""
        self._writers_closed = False
        logger.info(f"Saving rendering to {self.save_dir}")
        # Get configuration parameters with defaults
        self.group_camera = self.env.wrapper.config.get("group_camera", False)
        self.max_render_envs = self.env.wrapper.config.get("max_render_envs", self.env.num_envs)
        if self.group_camera:
            self.max_render_envs = 1  # single video from overview_camera
        self.render_frame_skip = self.env.wrapper.config.get("render_frame_skip", 2)
        self.start_idx = self.env.wrapper.start_idx

        for i in range(self.max_render_envs):
            file_name = f"{self.save_dir}/{self.start_idx+i:06d}.mp4"
            fps = 1 / (self.env.step_dt * self.render_frame_skip)
            writer = imageio.get_writer(
                file_name,
                fps=fps,
                codec="libx264",
                quality=self.cfg.video_quality,
                pixelformat="yuv420p",
            )
            self.video_writers.append(writer)

    def record_post_step(self) -> tuple[str | None, torch.Tensor | dict | None]:
        if self.value_overlay is not None:
            gamma = self.value_overlay[1]
            reward = self.env.reward_buf.reshape(self.env.num_envs, -1).cpu().clone()
            timeout = self.env.termination_manager.time_outs.cpu().reshape(-1, 1)
            # Match PPO's timeout bootstrapping, then stop GAE at every reset.
            reward = reward + gamma * timeout * self._step_value
            self.value_steps.append((
                self._step_value, reward, self.env.reset_buf.cpu().reshape(-1, 1).clone(),
            ))
            return None, None
        return self._record_frame()

    def _record_frame(self) -> tuple[str | None, torch.Tensor | dict | None]:
        """Capture video frames with frame skipping and text overlay support."""
        if len(self.video_writers) == 0:
            self._initialize_writers()

        # Check if we should render this frame
        if self.frame_id % self.render_frame_skip != 0:
            self.frame_id += 1
            return "record_post_step", torch.ones(self.env.num_envs, 1, device=self.env.device)

        # Set camera position based on robot root position
        root_pos = self.env.command_manager.get_term("motion").robot_body_pos_w[:, 0]
        camera_offset = self.env.wrapper.config.get("eval_camera_offset", [2, 2, 1])
        fix_camera = self.env.wrapper.config.get("fix_camera_after_first_frame", False)
        cam = self.env.scene["eval_camera"]

        if fix_camera and self._fixed_eye is not None:
            # Reuse the camera position from the first frame
            eye, target = self._fixed_eye, self._fixed_target
        elif self.group_camera:
            center = root_pos.mean(dim=0, keepdim=True).expand_as(root_pos)
            eye = center + torch.tensor(camera_offset, device=self.env.device)
            target = center
            if fix_camera:
                self._fixed_eye = eye.clone()
                self._fixed_target = center.clone()
        else:
            eye = root_pos + torch.tensor(camera_offset, device=self.env.device)
            target = root_pos
            if fix_camera:
                self._fixed_eye = eye.clone()
                self._fixed_target = root_pos.clone()

        # Write world poses to Fabric AND sync to USD so both renderer paths see it
        cam._view._sync_usd_on_fabric_write = True  # noqa: SLF001
        cam.set_world_poses_from_view(eye, target)

        # Two render calls: 1st flushes pose to render pipeline, 2nd captures at new pose
        if hasattr(self.env, "sim"):
            self.env.sim.render()
            self.env.sim.render()

        # Mark sensor as outdated so update actually re-reads the annotator buffers
        cam._is_outdated[:] = True  # noqa: SLF001
        cam.update(dt=0.0, force_recompute=True)

        # Get RGB data
        rgb_viewer = cam.data.output["rgb"].clone()

        # Get render info if available
        cur_render_info = None
        if self.env.wrapper.config.get("render_info", None) is not None:
            end_idx = self.start_idx + self.max_render_envs
            cur_render_info = self.env.wrapper.config.render_info[self.start_idx : end_idx]

        # Process each environment, loop over the video writers
        if self.frame_id >= 1:
            if self.value_overlay is not None:
                self.value_frame_steps.append(len(self.value_steps))
            loop = (
                tqdm(range(self.max_render_envs))
                if self.first_render
                else range(self.max_render_envs)
            )
            for i in loop:
                frame = rgb_viewer[i].cpu().numpy()

                # Add text overlay if render info is provided
                if cur_render_info is not None and i < len(cur_render_info):
                    for j, text in enumerate(cur_render_info[i]):
                        frame = cv2.putText(
                            frame,
                            str(text),
                            (10, 30 + j * 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 0),
                            1,
                        )

                self.video_writers[i].append_data(frame)
            self.first_render = False

        self.frame_id += 1
        return "record_post_step", torch.ones(self.env.num_envs, 1, device=self.env.device)

    def _add_value_overlay(self):
        """Compute full-rollout GAE, then burn values into the sampled video frames."""
        if not self.value_steps or not self.value_frame_steps:
            return
        logger.info("Adding critic/GAE subtitles to recorded videos")
        _, gamma, lam = self.value_overlay
        next_value = self._evaluate_value()
        advantage = torch.zeros_like(next_value)
        advantages = [None] * len(self.value_steps)
        for step in reversed(range(len(self.value_steps))):
            value, reward, done = self.value_steps[step]
            alive = (~done.bool()).float()
            delta = reward + gamma * alive * next_value - value
            advantage = delta + gamma * lam * alive * advantage
            advantages[step] = advantage
            next_value = value

        for i in range(self.max_render_envs):
            path = f"{self.save_dir}/{self.start_idx+i:06d}.mp4"
            temporary = path.replace(".mp4", ".values.mp4")
            with imageio.get_reader(path) as reader, imageio.get_writer(
                temporary, fps=reader.get_meta_data()["fps"], codec="libx264",
                quality=self.cfg.video_quality, pixelformat="yuv420p",
            ) as writer:
                for frame, step in zip(reader, self.value_frame_steps):
                    height, width = frame.shape[:2]
                    cv2.rectangle(frame, (0, height - 56), (width, height), (0, 0, 0), -1)
                    for row, (label, values) in enumerate((
                        ("Critic V", self.value_steps[step][0]), ("Advantage GAE", advantages[step]),
                    )):
                        text = f"{label} (env {i}): " + ", ".join(f"{v:.4f}" for v in values[i])
                        scale = min(0.55, (width - 20) / cv2.getTextSize(
                            text, cv2.FONT_HERSHEY_SIMPLEX, 1, 1,
                        )[0][0])
                        cv2.putText(frame, text, (10, height - 34 + row * 24),
                                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
                    writer.append_data(frame)
            os.replace(temporary, path)
        self.value_steps.clear()
        self.value_frame_steps.clear()

    def close_writers(self):
        """Explicitly close all video writers."""
        if not self._writers_closed:
            for i, writer in enumerate(self.video_writers):
                try:
                    writer.close()
                    logger.info(f"Closed video writer {i}")
                except Exception as e:  # noqa: BLE001
                    logger.info(f"Error closing video writer {i}: {e}")
            self.video_writers.clear()
            self._writers_closed = True
            if self.value_overlay is not None:
                self._add_value_overlay()
            self.frame_id = 0
            self.first_render = True
            self._fixed_eye = None
            self._fixed_target = None
            logger.info("=== All video writers closed ===")

    def __del__(self):
        """Ensure writers are closed when object is destroyed."""
        self.close_writers()


@configclass
class RenderEnvsRecorderCfg(manager_term_cfg.RecorderTermCfg):
    """Configuration for environment rendering recorder with advanced features."""

    class_type = RenderEnvsRecorderTerm
    video_save_path: str = None
    video_quality: int = 5


class TrajectoryRecorderTerm(recorder_manager.RecorderTerm):
    """Recorder term that saves per-environment trajectory data (joint positions, root pose, object/table state).

    Saves .trajectory.pkl files alongside the video output, enabling kinematic replay
    in multi-scene composite renders.
    """

    cfg: TrajectoryRecorderCfg

    def __init__(self, cfg: TrajectoryRecorderCfg, env: envs.ManagerBasedEnv):
        super().__init__(cfg, env)
        self.cfg = cfg
        self.env = env

        self.save_dir = self.cfg.save_path
        os.makedirs(self.save_dir, exist_ok=True)
        logger.info(f"=== TrajectoryRecorder: saving to {self.save_dir} ===")

        self._initialized = False
        self._closed = False
        self._frame_data: dict[int, dict] = {}  # env_idx -> {field: [frames]}
        self.frame_id = 0

    def _initialize(self):
        """Initialize per-env data buffers after environment is ready."""
        self.num_record_envs = self.env.num_envs
        self.start_idx = (
            getattr(self.env.wrapper, "start_idx", 0) if hasattr(self.env, "wrapper") else 0
        )

        # Match video recorder's frame skip to keep trajectory in sync with video
        if hasattr(self.env, "wrapper"):
            self.render_frame_skip = self.env.wrapper.config.get("render_frame_skip", 2)
        else:
            self.render_frame_skip = 2

        # Detect available scene entities
        self._has_object = "object" in self.env.scene.rigid_objects
        self._has_table = "table" in self.env.scene.rigid_objects

        # Get motion command for root pose
        try:
            self._motion_cmd = self.env.command_manager.get_term("motion")
        except Exception:  # noqa: BLE001
            self._motion_cmd = None

        for i in range(self.num_record_envs):
            self._frame_data[i] = self._create_empty_data()

        self._initialized = True

    def _create_empty_data(self) -> dict:
        data = {
            "dof_pos": [],
            "root_pos_w": [],
            "root_quat_w": [],
        }
        if self._has_object:
            data["object_pos_w"] = []
            data["object_quat_w"] = []
        if self._has_table:
            data["table_pos_w"] = []
            data["table_quat_w"] = []
        return data

    def record_post_step(self) -> tuple[str | None, torch.Tensor | dict | None]:
        """Record trajectory state after each step, synced with video frame skip."""
        if not self._initialized:
            self._initialize()

        # Skip frames to match video recorder cadence
        if self.frame_id % self.render_frame_skip != 0:
            self.frame_id += 1
            return "trajectory_record", torch.ones(self.env.num_envs, 1, device=self.env.device)

        robot = self.env.scene["robot"]
        env_origins = self.env.scene.env_origins

        for i in range(self.num_record_envs):
            # Joint positions
            joint_pos = robot.data.joint_pos[i].cpu().numpy().copy()
            self._frame_data[i]["dof_pos"].append(joint_pos)

            # Root position (relative to env origin)
            if self._motion_cmd is not None:
                root_pos = self._motion_cmd.robot_body_pos_w[i, 0].cpu().numpy().copy()
            else:
                root_pos = robot.data.root_pos_w[i].cpu().numpy().copy()
            root_pos_rel = root_pos - env_origins[i].cpu().numpy()
            self._frame_data[i]["root_pos_w"].append(root_pos_rel)

            # Root quaternion (wxyz)
            root_quat = robot.data.root_quat_w[i].cpu().numpy().copy()
            self._frame_data[i]["root_quat_w"].append(root_quat)

            # Object state
            if self._has_object:
                obj = self.env.scene["object"]
                obj_pos = obj.data.root_pos_w[i].cpu().numpy().copy()
                obj_pos_rel = obj_pos - env_origins[i].cpu().numpy()
                obj_quat = obj.data.root_quat_w[i].cpu().numpy().copy()
                self._frame_data[i]["object_pos_w"].append(obj_pos_rel)
                self._frame_data[i]["object_quat_w"].append(obj_quat)

            # Table state
            if self._has_table:
                table = self.env.scene["table"]
                table_pos = table.data.root_pos_w[i].cpu().numpy().copy()
                table_pos_rel = table_pos - env_origins[i].cpu().numpy()
                table_quat = table.data.root_quat_w[i].cpu().numpy().copy()
                self._frame_data[i]["table_pos_w"].append(table_pos_rel)
                self._frame_data[i]["table_quat_w"].append(table_quat)

        self.frame_id += 1
        return "trajectory_record", torch.ones(self.env.num_envs, 1, device=self.env.device)

    def close_writers(self):
        """Save all trajectory data to pkl files."""
        if self._closed or not self._initialized:
            return
        self._closed = True

        # FPS matches the video (after frame skip)
        effective_fps = 1.0 / (self.env.step_dt * self.render_frame_skip)

        scene_metadata = {}

        for i in range(self.num_record_envs):
            env_idx = self.start_idx + i
            data = self._frame_data[i]

            if not data["dof_pos"]:
                continue

            # Stack frame arrays
            trajectory = {
                "dof_pos": np.array(data["dof_pos"]),
                "root_pos_w": np.array(data["root_pos_w"]),
                "root_quat_w": np.array(data["root_quat_w"]),
                "quat_format": "wxyz",
                "fps": effective_fps,
                "num_joints": data["dof_pos"][0].shape[0],
                "total_frames": len(data["dof_pos"]),
            }

            if data.get("object_pos_w"):
                trajectory["object_pos_w"] = np.array(data["object_pos_w"])
                trajectory["object_quat_w"] = np.array(data["object_quat_w"])
            else:
                trajectory["object_pos_w"] = None
                trajectory["object_quat_w"] = None

            if data.get("table_pos_w"):
                trajectory["table_pos_w"] = np.array(data["table_pos_w"])
                trajectory["table_quat_w"] = np.array(data["table_quat_w"])
            else:
                trajectory["table_pos_w"] = None
                trajectory["table_quat_w"] = None

            # Save pkl
            pkl_path = os.path.join(self.save_dir, f"{env_idx:06d}.trajectory.pkl")
            with open(pkl_path, "wb") as f:
                pickle.dump(trajectory, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.info(f"Saved trajectory: {pkl_path} ({trajectory['total_frames']} frames)")

            # Build metadata entry
            meta = {
                "trajectory_file": f"{env_idx:06d}.trajectory.pkl",
                "video_file": f"{env_idx:06d}.mp4",
                "num_frames": trajectory["total_frames"],
                "num_joints": trajectory["num_joints"],
                "fps": effective_fps,
                "has_object": trajectory["object_pos_w"] is not None,
                "has_table": trajectory["table_pos_w"] is not None,
            }

            # Add object USD path if available from config
            if hasattr(self.env, "wrapper"):
                obj_usd = self.env.wrapper.config.get("object_usd_path", None)
                if obj_usd:
                    meta["object_usd_path"] = obj_usd

            scene_metadata[str(env_idx)] = meta

        # Save scene metadata JSON
        meta_path = os.path.join(self.save_dir, "scene_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(scene_metadata, f, indent=2)
        logger.info(f"Saved scene metadata: {meta_path}")
        logger.info("=== TrajectoryRecorder: all data saved ===")

    def __del__(self):
        self.close_writers()


@configclass
class TrajectoryRecorderCfg(manager_term_cfg.RecorderTermCfg):
    """Configuration for trajectory recording alongside video."""

    class_type = TrajectoryRecorderTerm
    save_path: str = None
