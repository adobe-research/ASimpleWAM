"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Fine-tune and predict FastWAM actions with one-step endpoints.
"""

import torch
import torch.nn.functional as F
from fastwam.models.wan22.fastwam import FastWAM

from .common import flow_matching_inputs


class FastOneStep(FastWAM):
    def training_loss(self, sample, tiled=False):
        inputs = self.build_inputs(sample, tiled=tiled)
        target_latents, target_actions = (inputs["input_latents"], inputs["action"])
        batch = target_latents.shape[0]
        noisy_video, video_target, video_t = flow_matching_inputs(
            target_latents, self.train_video_scheduler, device=self.device
        )
        if inputs["first_frame_latents"] is not None:
            noisy_video[:, :, :1] = inputs["first_frame_latents"]
        if target_actions.shape[1] != self.regression_horizon:
            raise ValueError("Training action horizon differs from the fixed noise horizon.")
        action_noise = self.action_expert.regression_queries.expand(batch, -1, -1)
        action_t = torch.full(
            (batch,), self.regression_timestep, device=self.device, dtype=target_actions.dtype
        )
        patch_t, patch_h, patch_w = self.video_expert.patch_size
        latent_t, latent_h, latent_w = noisy_video.shape[-3:]
        tokens_per_frame = latent_h // patch_h * (latent_w // patch_w)
        attention = self._build_mot_attention_mask(
            video_seq_len=latent_t // patch_t * tokens_per_frame,
            action_seq_len=action_noise.shape[1],
            video_tokens_per_frame=tokens_per_frame,
            device=noisy_video.device,
        )
        pred_video, pred_action = self._joint_denoise_core(
            latents_video=noisy_video,
            latents_action=action_noise,
            timestep_video=video_t,
            timestep_action=action_t,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            attention_mask=attention,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            action_condition=None,
        )
        include_initial = inputs["first_frame_latents"] is None
        if not include_initial:
            pred_video, video_target = (pred_video[:, :, 1:], video_target[:, :, 1:])
        video_per_example = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=video_target,
            image_is_pad=inputs["image_is_pad"],
            include_initial_video_step=include_initial,
        )
        video_weight = self.train_video_scheduler.training_weight(video_t).to(video_per_example)
        video_loss = (video_per_example * video_weight).mean()
        # Preserve the native reduction: coordinates first, then unpadded time.
        prediction = self._regression_output(pred_action, action_noise)
        error = F.l1_loss(prediction.float(), target_actions.float(), reduction="none").mean(dim=2)
        if inputs["action_is_pad"] is None:
            action_per_example = error.mean(dim=1)
        else:
            valid = (~inputs["action_is_pad"]).to(device=error.device, dtype=error.dtype)
            action_per_example = (error * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        action_loss = action_per_example.mean()
        metrics = {
            "loss_video": self.loss_lambda_video * float(video_loss.detach().item()),
            "loss_action": self.loss_lambda_action * float(action_loss.detach().item()),
        }
        loss = self.loss_lambda_video * video_loss + self.loss_lambda_action * action_loss
        return loss, metrics

    @torch.no_grad()
    def infer_action(
        self,
        prompt,
        input_image,
        action_horizon,
        proprio=None,
        context=None,
        context_mask=None,
        negative_prompt=None,
        text_cfg_scale=1.0,
        num_inference_steps=1,
        sigma_shift=None,
        seed=None,
        rand_device="cpu",
        tiled=False,
        compile_action_infer=False,
    ):
        return super().infer_action(
            prompt=prompt,
            input_image=input_image,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            seed=seed,
            rand_device=rand_device,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            sigma_shift=sigma_shift,
            tiled=tiled,
            compile_action_infer=compile_action_infer,
        )
