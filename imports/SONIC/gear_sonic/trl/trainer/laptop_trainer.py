"""SONIC student PPO with the frozen reference encoder as its BC teacher."""
import torch
from torch.nn import functional as F

from gear_sonic.trl.trainer.ppo_trainer_aux_loss import TRLAuxLossPPOTrainer


class LaptopTrainer(TRLAuxLossPPOTrainer):
    def _train_rollout_mode(self):
        super()._train_rollout_mode()
        if self.ppo_bc_min_coef != 0 or not 0 < self.ppo_bc_end_iteration <= 3000:
            raise ValueError("Laptop BC requires a zero minimum and decay by iteration 3000")
        _, bc = self._get_ppo_bc_loss_coefs()
        self.env.env.command_manager.get_term("motion").use_teacher = bc > 0.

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
            body_loss = F.mse_loss(mean[..., :64], latent)
            finger_loss = F.mse_loss(mean[..., 64:], features[..., -2:])
            loss = (64*body_loss + 2*finger_loss)/66
        else:
            loss = mean.new_zeros(())
            body_loss = finger_loss = loss
        weighted = self.config.get("laptop_bc_scale", 10.) * loss
        return {"aux_losses_dict": {"latent_bc_mse": loss.detach(), "body_target_mse": body_loss.detach(),
                                    "finger_target_mse": finger_loss.detach()},
                "aux_loss_coef": {"latent_bc_mse": self.config.get("laptop_bc_scale", 10.)},
                "total_aux_loss_unscaled": weighted, "total_aux_loss": bc*weighted}
