"""SONIC student PPO with the frozen reference encoder as its BC teacher."""
import math

import torch

from gear_sonic.trl.trainer.ppo_trainer_aux_loss import TRLAuxLossPPOTrainer


class LaptopTrainer(TRLAuxLossPPOTrainer):
    def _bc_errors(self, mean, latent, features, proprio, scene=None):
        body = (mean[..., :64]-latent.reshape_as(mean[..., :64])).square().mean(-1)
        target = features[..., -2:].reshape_as(mean[..., 64:])
        finger_error = (mean[..., 64:]-target).square()
        close_weight = float(self.config.get("laptop_right_close_bc_weight", 1.))
        right_weight = torch.where(target[..., 1] > 0, close_weight, 1.)
        open_weight = float(self.config.get("laptop_right_transfer_open_bc_weight", 1.))
        high_angle_weight = float(self.config.get("laptop_high_angle_bc_weight", 1.))
        angle = None
        if open_weight != 1. or high_angle_weight != 1.:
            if scene is None or scene.shape != (*mean.shape[:-1], 29):
                raise ValueError("Angle-based BC weighting expects the 29-D laptop scene")
            # The 24-D edge and object pose prefix precedes the opening angle.
            angle = scene[..., 24]
        if open_weight != 1.:
            transfer_open = (target[..., 1] < 0) & (angle > math.radians(3.)) & (angle <= math.radians(30.))
            right_weight = torch.where(transfer_open, open_weight, right_weight)
        fingers = .5*(finger_error[..., 0]+right_weight*finger_error[..., 1])
        # The wrapper fills a new episode's action history with exact zeros.
        # Its empty slots disappear over five real student control steps.
        # Emphasize these otherwise rare transitions without changing the
        # average coefficient or adding time or demonstrations to the policy.
        history = proprio.reshape(*mean.shape[:-1], 5, 161)
        empty = (history[..., -66:] == 0).all(-1).to(mean.dtype).mean(-1)
        weight = 1. + (float(self.config.get("laptop_reset_bc_weight", 1.))-1.)*empty
        total = weight.sum()
        if high_angle_weight != 1.:
            # Give the original teacher more influence in the approach and initial
            # grasp. Keep the reset-only denominator so this also helps a batch
            # where none of the students have yet lowered the lid.
            weight = weight*torch.where(angle >= math.radians(45.), high_angle_weight, 1.)
        return (body*weight).sum()/total, (fingers*weight).sum()/total

    def _train_rollout_mode(self):
        super()._train_rollout_mode()
        if (not self.ppo_bc_loss_schedule_enabled or self.ppo_bc_min_coef != 0.05
                or not self.ppo_bc_interpolate_to_min or self.ppo_bc_end_iteration is None
                or not 0 < self.ppo_bc_end_iteration <= 3000):
            raise ValueError("Laptop BC requires linear decay to 0.05 by iteration 3000")
        if not 0 < float(self.config.get("laptop_reset_bc_weight", 1.)) < float("inf"):
            raise ValueError("Laptop reset BC weight must be finite and positive")
        for name in ("laptop_high_angle_bc_weight", "laptop_right_close_bc_weight", "laptop_right_transfer_open_bc_weight"):
            weight = float(self.config.get(name, 1.))
            if weight < 1. or not math.isfinite(weight):
                raise ValueError(f"{name} must be finite and at least one")
        _, bc = self._get_ppo_bc_loss_coefs()
        task = self.env.env.command_manager.get_term("motion")
        task.use_teacher = bc > 0.
        if task.sync_teacher and not task.use_teacher:
            task.metrics["teacher_pregrasp_delay_s"].zero_()

    def _compute_aux_loss(self, policy_results, mb_rollout_data):
        mean = policy_results["action_mean"]
        _, bc = self._get_ppo_bc_loss_coefs()
        if bc:
            features = mb_rollout_data["mb_obs_dict"]["teacher_features"]
            with torch.no_grad():
                base = self.env.action_transform_module.actor_module
                x = features[..., :-2].reshape(-1, 10, 64)
                inputs = {"command_multi_future_nonflat": x[..., :58].unsqueeze(1),
                          "motion_anchor_ori_heading_mf_nonflat": x[..., 58:].unsqueeze(1)}
                latent = base.encode("g1", inputs, no_quantization=True).reshape(*features.shape[:-1],64)
            obs = mb_rollout_data["mb_obs_dict"]
            body_loss, finger_loss = self._bc_errors(mean, latent, features, obs["proprio_obs"],
                                                     obs.get("privileged_obs"))
            loss = (64*body_loss + 2*finger_loss)/66
        else:
            loss = mean.new_zeros(())
            body_loss = finger_loss = loss
        weighted = self.config.get("laptop_bc_scale", 10.) * loss
        return {"aux_losses_dict": {"latent_bc_mse": loss.detach(), "body_target_mse": body_loss.detach(),
                                    "finger_target_mse": finger_loss.detach()},
                "aux_loss_coef": {"latent_bc_mse": self.config.get("laptop_bc_scale", 10.)},
                "total_aux_loss_unscaled": weighted, "total_aux_loss": bc*weighted}
