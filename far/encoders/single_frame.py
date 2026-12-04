"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Convert frozen causal convolutions to equivalent two dimensional operations for single frames.
"""

# The inactive temporal input slices are zero, so only the current-time weight
# slice contributes. Native spatial padding, stride, dilation, bias, and parameters
# are retained. Every unsupported case falls back to the original implementation.
from types import MethodType

from torch import nn
import torch.nn.functional as F


def weight_slice(module, temporal_index):
    weight = module.weight
    # State-dict loads can mutate weights in place; inference tensors have no version counter.
    key = None if weight.is_inference() else (
        weight.data_ptr(), weight._version, weight.device, weight.dtype, temporal_index)
    if key is None or getattr(module, "_single_frame_slice_key", None) != key:
        module._single_frame_weight_slice = weight[:, :, temporal_index].contiguous()
        module._single_frame_slice_key = key
    return module._single_frame_weight_slice


def wan_forward(module, x, cache_x=None):
    padding = module._padding
    valid = (x.shape[2] == 1 and cache_x is None and padding[5] == 0
             and padding[4] == module.dilation[0] * (module.kernel_size[0] - 1))
    if not valid:
        return module._single_frame_original_forward(x, cache_x)
    value = F.pad(x[:, :, 0], padding[:4])
    result = F.conv2d(value, weight_slice(module, module.kernel_size[0] - 1), module.bias,
                      stride=module.stride[1:], padding=0,
                      dilation=module.dilation[1:], groups=module.groups)
    return result.unsqueeze(2)


def h3_forward(module, x):
    if (x.shape[2] != 1 or not module.causal
            or module.pad_mode_t != "constant" or module.dilation[0] != 1):
        return module._single_frame_original_forward(x)
    if sum(module.padding) == 0 and module.kernel_size[0] != 1:
        return module._single_frame_original_forward(x)
    value = x[:, :, 0]
    spatial = (module.padding[2], module.padding[2], module.padding[1], module.padding[1])
    if any(spatial):
        value = F.pad(value, spatial, mode=module.pad_mode)
    result = F.conv2d(value, weight_slice(module, module.kernel_size[0] - 1), module.bias,
                      stride=module.stride[1:], padding=0,
                      dilation=module.dilation[1:], groups=module.groups)
    return result.unsqueeze(2)


def pointwise_forward(module, x):
    if x.shape[2] != 1:
        return module._single_frame_original_forward(x)
    return F.conv2d(x[:, :, 0], weight_slice(module, 0), module.bias,
                    stride=module.stride[1:], padding=0,
                    dilation=module.dilation[1:], groups=module.groups).unsqueeze(2)


def specialize(encoder, name):
    from ._native.wan_vae import CausalConv3d
    from ._native.h3.conv import Conv3d as H3Conv3d
    for module in encoder.modules():
        if hasattr(module, "_single_frame_original_forward"):
            continue
        function = None
        if name == "wan2_2_5b_i2v_vae" and isinstance(module, CausalConv3d):
            function = wan_forward
        elif name == "minimax_h3_base_i2v_vae" and isinstance(module, H3Conv3d):
            function = h3_forward
        elif (isinstance(module, nn.Conv3d) and module.kernel_size == (1, 1, 1)
              and module.padding == (0, 0, 0)):
            function = pointwise_forward
        if function:
            if any(p.requires_grad for p in module.parameters()):
                raise ValueError("Single-frame specialization is only for frozen visual convolutions")
            module._single_frame_original_forward = module.forward
            module.forward = MethodType(function, module)
