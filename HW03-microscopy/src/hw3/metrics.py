from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def image_quality(reference: np.ndarray, test: np.ndarray) -> dict[str, float]:
    """Return PSNR and SSIM in normalized intensity space with data range 1.

    Both images are first clipped to [0, 1], matching the storage policy in
    configs/assignment.json (clip_for_storage_and_metrics). Clipping is applied
    here too, so the metric always sees the same values as the saved TIFFs.

    PSNR (peak signal-to-noise ratio) measures the mean squared error in dB:

        PSNR = 10 * log10(data_range^2 / MSE)        with data_range = 1

    Higher is better. It treats every pixel equally, so it is sensitive to
    overall brightness errors but blind to whether edges or textures are kept.

    SSIM (structural similarity) compares local luminance, contrast and
    structure in small windows. It is closer to how humans judge texture, but
    it still cannot tell whether a difference matters for biology. That is why
    the assignment also measures nuclear intensity and texture.
    """
    reference = np.clip(np.asarray(reference, dtype=np.float64), 0.0, 1.0)
    test = np.clip(np.asarray(test, dtype=np.float64), 0.0, 1.0)
    if reference.shape != test.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} vs {test.shape}")

    mse = float(np.mean((reference - test) ** 2))
    # Identical images have zero error, so PSNR is infinite by definition.
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10(1.0 / mse))

    # We use scikit-image's SSIM (default 7x7 window, data_range fixed to 1.0).
    # The assignment does not require a hand-written SSIM; the implementation
    # of the restoration methods is where the custom work is.
    ssim = float(structural_similarity(reference, test, data_range=1.0))
    return {"psnr": psnr, "ssim": ssim}
