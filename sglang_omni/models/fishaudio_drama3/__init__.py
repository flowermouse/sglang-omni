# SPDX-License-Identifier: Apache-2.0
"""Fish Audio Drama 3 model support for sglang-omni."""

import sys
import types

# Avoid pulling in TensorFlow/TensorBoard (and protobuf/cuFFT log spam) via
# descript-audiotools when importing dac.nn.layers.Snake1d for inference.
if "torch.utils.tensorboard" not in sys.modules:
    _tb_stub = types.ModuleType("torch.utils.tensorboard")
    _tb_stub.SummaryWriter = object  # type: ignore[attr-defined]
    sys.modules["torch.utils.tensorboard"] = _tb_stub

from sglang_omni.models.model_capabilities import ModelCapabilities

CAPABILITIES = ModelCapabilities(
    supports_reference_audio=True,
    supports_batch_vocoder=True,
    supports_streaming_vocoder=True,
    supports_cuda_graph=True,
    supports_torch_compile=False,
    supports_breakable_prefill_cuda_graph=True,
    supports_full_prefill_cuda_graph=False,
)

__all__ = ["CAPABILITIES"]
