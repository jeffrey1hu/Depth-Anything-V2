import torch


def _is_musa_available():
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        return False

    return hasattr(torch, "musa") and torch.musa.is_available()


def resolve_device(device=None):
    """Resolve a device with MUSA preferred, while keeping the existing fallbacks."""
    if device is not None:
        if isinstance(device, torch.device):
            return device

        device = str(device)
        if device == "musa" or device.startswith("musa:"):
            if not _is_musa_available():
                raise RuntimeError(
                    "MUSA device requested, but torch_musa is unavailable or no MUSA device is visible."
                )
            if device == "musa":
                device = "musa:0"
        return torch.device(device)

    if _is_musa_available():
        return torch.device("musa:0")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
