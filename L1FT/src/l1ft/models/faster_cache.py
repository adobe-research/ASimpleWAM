"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Build the FasterWAM video cache and predict an action chunk.
"""

import torch


class NativeAdapter:
    def __init__(self, model, benchmark):
        self.model = model
        self.horizon = 32
        self.latent_shape = (48, 3, 14, 28) if benchmark == "libero" else (48, 3, 24, 20)
        assert model.infer_action_scheduler.shift == 5
        assert model.infer_video_scheduler.shift == 5
        assert tuple(model.mot.condition_layers) == (0, 4, 8, 12, 16, 20, 24, 28)
        assert sum((p.numel() for p in model.mot.video_kv_fusion_logits)) == 29

    @property
    def device(self):
        return self.model.device

    @torch.no_grad()
    def encode_images(self, images):
        images = images.to(self.device, self.model.torch_dtype)
        return torch.cat(
            [
                self.model._encode_input_image_latents_tensor(images[i : i + 1], tiled=False)
                for i in range(len(images))
            ],
            dim=0,
        )

    def condition(self, first_latent, context, context_mask, proprio, *, video_noise):
        model = self.model
        batch = first_latent.shape[0]
        context = context.to(self.device, model.torch_dtype)
        context_mask = context_mask.to(self.device, torch.bool)
        context, context_mask = model._append_proprio_to_context(
            context, context_mask, proprio.to(self.device, model.torch_dtype)
        )
        assert video_noise.shape == (1, *self.latent_shape)
        video = video_noise.expand(batch, -1, -1, -1, -1).clone()
        video[:, :, :1] = first_latent
        timestep = video.new_full((batch,), 1000)
        pre = model.video_expert.pre_dit(
            x=video,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=bool(model.video_expert.fuse_vae_embedding_in_latents),
        )
        length = int(pre["tokens"].shape[1])
        per_frame = int(pre["meta"]["tokens_per_frame"])
        masks = model._build_mot_attention_masks(
            video_seq_len=length,
            action_seq_len=self.horizon,
            video_tokens_per_frame=per_frame,
            device=pre["tokens"].device,
        )
        video_mask = model._build_video_attention_mask(
            video_seq_len=length, video_tokens_per_frame=per_frame, device=pre["tokens"].device
        )
        cache = model.mot.prefill_video_cache(
            video_tokens=pre["tokens"],
            video_freqs=pre["freqs"],
            video_t_mod=pre["t_mod"],
            video_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
            video_attention_mask=video_mask,
        )
        return {
            "context": context,
            "context_mask": context_mask,
            "cache": cache,
            "attention_mask": masks,
            "video_seq_len": length,
        }

    def velocity(self, actions, native_time, condition):
        expert, mot = (self.model.action_expert, self.model.mot)
        pre = expert.pre_dit(
            action_tokens=actions,
            timestep=native_time,
            context=condition["context"],
            context_mask=condition["context_mask"],
        )
        hidden = mot.forward_action_with_video_cache(
            action_tokens=pre["tokens"],
            action_freqs=pre["freqs"],
            action_t_mod=pre["t_mod"],
            action_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
            video_kv_cache=condition["cache"],
            attention_mask=condition["attention_mask"],
            video_seq_len=condition["video_seq_len"],
        )
        return expert.post_dit(hidden, pre)

    def endpoint(self, noise, condition):
        times, deltas = self.model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=1, device=noise.device, dtype=noise.dtype
        )
        velocity = self.velocity(noise, times[0].expand(noise.shape[0]), condition)
        return self.model.infer_action_scheduler.step(velocity, deltas[0], noise)
