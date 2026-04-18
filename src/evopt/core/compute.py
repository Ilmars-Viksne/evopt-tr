import torch
import gc
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class ComputeEngine:
    """
    Manages the compute device, memory, and precision.
    """
    def __init__(self, device: str, use_amp: bool = True):
        self.device = torch.device(device)
        self.use_amp = use_amp and self.device.type == 'cuda'

        if self.use_amp:
            logger.info(f"ComputeEngine initialized on {self.device} with AMP enabled.")
        else:
            logger.info(f"ComputeEngine initialized on {self.device}.")

    def to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        """Moves a tensor to the target device."""
        return tensor.to(self.device)

    def cleanup(self):
        """Cleans up memory on the device and host."""
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

    def get_autocast_context(self):
        """Returns the appropriate autocast context manager."""
        return torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp)
