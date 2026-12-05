"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Fine-tune and predict FasterWAM actions through the same sparse cache.
"""

import torch
from fasterwam.models.wan22.fasterwam import FasterWAM
from .common import flow_matching_inputs, masked_regression, valid_mask
from .faster_cache import NativeAdapter


class FasterOneStep(FasterWAM):
    def setup_action_input(self, benchmark, state):
        self.adapter = NativeAdapter(self, benchmark)
        action_shape = (1, 32, self.action_expert.action_dim)
        video_shape = (1, *self.adapter.latent_shape)
        for name, shape in [
            ("fixed_action_noise", action_shape),
            ("fixed_video_noise", video_shape),
        ]:
            if name not in state:
                raise ValueError(f"FasterWAM requires saved {name}.")
            value = state[name]
            if tuple(value.shape) != shape:
                raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {shape}.")
            self.register_buffer(name, value.to(device=self.device, dtype=self.torch_dtype))

    @torch.no_grad()
    def prepare(self, sample):
        video = sample["video"].to(device=self.device, dtype=self.torch_dtype)
        first = self.adapter.encode_images(video[:, :, 0])
        demo = self._encode_video_latents(video, tiled=False)
        assert demo.shape[1:] == self.adapter.latent_shape
        return {"first": first, "demo": demo}

    def training_loss(self, sample):
        encoded = self.prepare(sample)
        first, demo = (encoded["first"], encoded["demo"])
        condition = self.adapter.condition(
            first,
            sample["context"],
            sample["context_mask"],
            sample["proprio"][:, 0],
            video_noise=self.fixed_video_noise,
        )
        actions = self.fixed_action_noise.expand(len(first), -1, -1)
        endpoint = self.adapter.endpoint(actions, condition)
        target = sample["action"].to(device=actions.device, dtype=torch.float32)
        valid = valid_mask(target, sample)
        loss_l1 = masked_regression(endpoint, target, valid)
        latents, target_video, timestep = flow_matching_inputs(
            demo, self.train_video_scheduler, device=self.device
        )
        latents[:, :, :1] = demo[:, :, :1]
        pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep,
            context=condition["context"],
            context_mask=condition["context_mask"],
            fuse_vae_embedding_in_latents=True,
        )
        tokens = pre["tokens"]
        video_mask = self._build_video_attention_mask(
            video_seq_len=tokens.shape[1],
            video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
            device=tokens.device,
        )
        for block in self.video_expert.blocks:
            q, k, v, residual, gate, shift, scale, gate_mlp = self.mot._build_expert_attention_io(
                block=block,
                x=tokens,
                freqs=pre["freqs"],
                t_mod=pre["t_mod"],
            )
            mixed = self.mot._mixed_attention_with_num_heads(
                q_cat=q, k_cat=k, v_cat=v, attention_mask=video_mask, num_heads=self.mot.num_heads
            )
            tokens = self.mot._apply_post(
                block=block,
                residual_x=residual,
                gate_msa=gate,
                shift_mlp=shift,
                scale_mlp=scale,
                gate_mlp=gate_mlp,
                mixed_slice=mixed,
                context_payload={"context": pre["context"], "mask": pre["context_mask"]},
            )
        predicted_video = self.video_expert.post_dit(tokens, pre)
        video_error = self._compute_video_loss_per_sample(
            pred_video=predicted_video[:, :, 1:],
            target_video=target_video[:, :, 1:],
            image_is_pad=sample["image_is_pad"],
            include_initial_video_step=False,
        )
        weights = self.train_video_scheduler.training_weight(timestep).to(video_error)
        loss_video = (video_error * weights).mean()
        metrics = {
            "endpoint_l1": loss_l1.detach(),
            "video_fm": loss_video.detach(),
            "native_video_time_mean": timestep.float().mean().detach(),
        }
        return (loss_l1 + loss_video, metrics)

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
        seed=42,
    ):
        if num_inference_steps != 1 or action_horizon != 32:
            raise ValueError("FasterWAM L1FT predicts 32 actions in one step.")
        if context is None:
            context, context_mask = self.encode_prompt(prompt)
        first = self.adapter.encode_images(input_image)
        condition = self.adapter.condition(
            first, context, context_mask, proprio, video_noise=self.fixed_video_noise
        )
        noise = self.fixed_action_noise.expand(len(first), -1, -1)
        actions = self.adapter.endpoint(noise, condition)
        return {"action": actions[0].float().cpu()}
