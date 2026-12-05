"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Fine-tune and predict ImageWAM actions with shared reference-image conditioning.
"""

import torch
import torch.nn.functional as F
from imagewam.models.backbones.imagewam import ImageWAM

from .common import flow_matching_inputs, masked_regression, valid_mask


class ImageOneStep(ImageWAM):
    def action_from_inputs(self, inputs: dict, action_noise: torch.Tensor) -> torch.Tensor:
        """Same prefill, masks, action call and scheduler update as native NFE1."""
        refs = inputs["ref_image_latents"]
        ref_ids = inputs["ref_img_ids"]
        batch = refs.shape[0]
        timesteps, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=1, device=action_noise.device, dtype=action_noise.dtype
        )
        video_pre = self.video_expert.pre_dit(
            timestep=refs.new_zeros(batch),
            context=inputs["text_hidden_states"],
            context_mask=inputs["text_attention_mask"],
            ref_image_hidden_states=refs,
            ref_img_ids=ref_ids,
        )
        mask_args = {
            "batch_size": batch,
            "txt_len": int(video_pre["txt_len"]),
            "cond_len": int(video_pre["cond_len"]),
            "device": action_noise.device,
            "text_attention_mask": video_pre["text_mask"],
        }
        prefix_mask = self._build_mot_attention_mask_flux2(**mask_args, action_len=0)
        cache = self.mot.prefill_flux2_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            attention_mask=prefix_mask,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=action_noise,
            timestep=self._scheduler_timestep_to_unit(
                timesteps[0].expand(batch), self.infer_action_scheduler
            ),
        )
        full_mask = self._build_mot_attention_mask_flux2(
            **mask_args, action_len=action_noise.shape[1]
        )
        output = self.mot.forward_flux2_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_t_mod=action_pre["t_mod"],
            action_ids=action_pre["ids"],
            video_kv_cache=cache,
            attention_mask=full_mask,
            video_seq_len=int(video_pre["txt_len"]) + int(video_pre["cond_len"]),
        )
        velocity = self.action_expert.post_dit(output, action_pre)
        return self.infer_action_scheduler.step(velocity, deltas[0], action_noise)

    def training_loss(self, sample, tiled=False):
        inputs = self.build_inputs_flux2(sample, tiled=tiled)
        target_latent, target_actions = (inputs["target_latent"], inputs["action"])
        batch = target_latent.shape[0]
        noisy_image, image_target, image_t = flow_matching_inputs(
            target_latent, self.train_video_scheduler, device=self.device
        )
        action_noise = self.lqft_input.sample(
            target_actions.shape, device=target_actions.device, dtype=target_actions.dtype
        )
        action_t, _ = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=1, device=self.device, dtype=target_actions.dtype
        )
        video_pre = self.video_expert.pre_dit(
            x=noisy_image,
            timestep=self._scheduler_timestep_to_unit(image_t, self.train_video_scheduler),
            context=inputs["text_hidden_states"],
            context_mask=inputs["text_attention_mask"],
            ref_image_hidden_states=inputs["ref_image_latents"],
            target_img_ids=inputs["target_img_ids"],
            ref_img_ids=inputs["ref_img_ids"],
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=action_noise,
            timestep=self._scheduler_timestep_to_unit(
                action_t[0].expand(batch), self.infer_action_scheduler
            ),
        )
        attention_mask = self._build_mot_attention_mask_flux2(
            batch_size=batch,
            txt_len=int(video_pre["txt_len"]),
            target_len=int(video_pre["target_len"]),
            cond_len=int(video_pre["cond_len"]),
            action_len=int(action_pre["tokens"].shape[1]),
            device=noisy_image.device,
            text_attention_mask=video_pre["text_mask"],
        )
        outputs = self.mot(
            embeds_all={"video": video_pre["tokens"], "action": action_pre["tokens"]},
            attention_mask=attention_mask,
            freqs_all={"video": video_pre["freqs"]},
            context_all={"video": None, "action": {"ids": action_pre["ids"]}},
            t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
        )
        pred_image = self.video_expert.post_dit(outputs["video"], video_pre)
        image_per_sample = (
            F.mse_loss(pred_image.float(), image_target.float(), reduction="none")
            .flatten(1)
            .mean(1)
        )
        image_weight = self.train_video_scheduler.training_weight(image_t).to(image_per_sample)
        image_loss = (image_per_sample * image_weight).mean()
        prediction = self.action_from_inputs(inputs, action_noise)
        valid = valid_mask(target_actions, inputs)
        action_loss = masked_regression(
            prediction, target_actions, valid, squared=False, per_example=True
        )
        loss = self.loss_lambda_video * image_loss + self.loss_lambda_action * action_loss
        return (
            loss,
            {
                "loss_video": float((self.loss_lambda_video * image_loss).detach()),
                "loss_action": float((self.loss_lambda_action * action_loss).detach()),
            },
        )

    @torch.no_grad()
    def infer_action(
        self,
        prompt,
        input_image,
        action_horizon,
        proprio=None,
        context=None,
        context_mask=None,
        num_inference_steps=1,
        sigma_shift=None,
        seed=None,
        rand_device="cpu",
    ):
        if num_inference_steps != 1:
            raise ValueError("Fine-tuned LQFT policies use one action step")
        if sigma_shift not in {None, self.infer_action_scheduler.shift}:
            raise ValueError("An unregistered schedule override is not allowed")
        if rand_device != self.lqft_input.rng_device:
            raise ValueError("Inference RNG device differs from the registered noise contract")
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError("Native action inference expects one RGB input")
        text, mask = self._prepare_flux2_infer_text(prompt, context, context_mask)
        if self.proprio_encoder is not None or proprio is not None:
            text, mask = self._append_proprio_to_context_if_enabled(
                context=text, context_mask=mask, proprio=proprio, source="FLUX.2 LQFT inference"
            )
        refs, ref_ids = self._encode_flux2_image_tokens(
            input_image.to(device=self.device, dtype=self.torch_dtype), time_value=10.0
        )
        noise = self.lqft_input.sample(
            (1, action_horizon, self.action_expert.action_dim),
            device=self.device,
            dtype=self.torch_dtype,
            inference_seed=seed,
        )
        prediction = self.action_from_inputs(
            {
                "ref_image_latents": refs,
                "ref_img_ids": ref_ids,
                "text_hidden_states": text,
                "text_attention_mask": mask,
            },
            noise,
        )
        return {"action": prediction[0].detach().to(device="cpu", dtype=torch.float32)}
