from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, convolve1d

# Small constant that prevents division by zero. Images are normalized to
# roughly [0, 1], so 1e-12 is far below any meaningful intensity.
_EPS = 1e-12


def _separable_convolve(image: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """Convolve a 2D image with the outer product of a 1D kernel.

    A 2D Gaussian (or box) kernel can be applied as two 1D passes, one along
    rows and one along columns. For an N x N kernel this costs about 2N
    operations per pixel instead of N^2, which matters at 512 x 512.
    `mode="reflect"` mirrors the image at its border, so no artificial dark
    frame is created at the edges (the "reflective boundaries" in the spec).
    """
    out = convolve1d(image, kernel_1d, axis=0, mode="reflect")
    return convolve1d(out, kernel_1d, axis=1, mode="reflect")


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Normalized 1D Gaussian with radius ceil(3 * sigma).

    Beyond 3 sigma the Gaussian weight is below 1.2% of its peak, so truncating
    there changes the result negligibly while keeping the kernel small.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = int(np.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()  # weights sum to 1 so brightness is preserved


def _box_mean(image: np.ndarray, window: int) -> np.ndarray:
    """Local mean over a square window (each pixel = average of its neighbours)."""
    kernel = np.full(window, 1.0 / window)
    return _separable_convolve(image, kernel)


def gaussian_restore(image: np.ndarray, sigma: float) -> np.ndarray:
    """Return a Gaussian-filtered float32 image.

    Gaussian smoothing is a linear low-pass filter: it averages each pixel
    with its neighbours, weighted by distance. It reduces random noise but also
    blurs real edges and fine texture, which is why it is a useful baseline for
    the preservation analysis.
    """
    image = np.asarray(image, dtype=np.float64)
    smoothed = _separable_convolve(image, _gaussian_kernel_1d(sigma))
    return smoothed.astype(np.float32)


def wiener_restore(image: np.ndarray, window: int) -> np.ndarray:
    """Return local Wiener restoration using estimated local mean/variance.

    For each pixel we look at a window x window neighbourhood with mean mu and
    variance v. The local Wiener (Lee) estimate is

        out = mu + gain * (pixel - mu),   gain = max(v - noise, 0) / max(v, eps)

    Interpretation of the gain:
      * high local variance (edges, nuclei) -> gain close to 1 -> keep detail;
      * low local variance (flat background) -> gain close to 0 -> smooth.

    The noise variance is not known, so we estimate it as the mean of the
    local variances. This is a standard approximation when the noise is
    roughly uniform across the image.
    """
    if window < 1 or int(window) != window:
        raise ValueError("window must be a positive integer")
    window = int(window)
    image = np.asarray(image, dtype=np.float64)

    local_mean = _box_mean(image, window)
    local_mean_of_squares = _box_mean(image ** 2, window)
    # E[x^2] - E[x]^2 can be slightly negative from rounding, so clip at 0.
    local_variance = np.maximum(local_mean_of_squares - local_mean ** 2, 0.0)

    noise_variance = float(local_variance.mean())
    # Gain is 0 where the local variance is below the noise level (flat areas)
    # and approaches 1 where it is much larger (structures). np.maximum with
    # _EPS guards the division in fully flat patches.
    gain = np.maximum(local_variance - noise_variance, 0.0) / np.maximum(local_variance, _EPS)

    restored = local_mean + gain * (image - local_mean)
    return restored.astype(np.float32)


def gaussian_psf(sigma: float) -> np.ndarray:
    """Return an odd-sized, normalized isotropic 2D Gaussian PSF.

    The point-spread function (PSF) describes how the microscope blurs a
    single point of light. Here we assume a Gaussian blur with width sigma
    (in pixels). The kernel is normalized to sum to 1 so that deconvolution
    does not change the overall brightness.
    """
    kernel_1d = _gaussian_kernel_1d(sigma)  # odd length: 2*radius + 1
    psf = np.outer(kernel_1d, kernel_1d)    # isotropic 2D Gaussian
    return psf / psf.sum()


def richardson_lucy_restore(
    image: np.ndarray, psf_sigma: float, iterations: int, padding: int = 24
) -> np.ndarray:
    """Restore an image with Richardson–Lucy and reflect padding.

    Richardson-Lucy (RL) finds the sharp image x that best explains the observed
    blurred image y under the PSF h, assuming Poisson-like noise. Each iteration
    applies the multiplicative update

        estimate <- estimate * ( H^T ( y / (H estimate) ) )

    where H is "convolve with the PSF" and H^T is "convolve with the flipped
    PSF". The ratio y / (H estimate) is 1 where the current guess already
    explains the data, so the estimate changes only where it disagrees.

    Notes:
      * RL assumes non-negative data, so negative pixels are clipped to 0 first.
      * Reflective padding extends the image before deconvolution. Without it,
        the PSF sees zeros outside the frame and creates bright border ringing.
      * More iterations sharpen more but also amplify noise. The number of
        iterations is a regularization choice that we tune on validation data.
    """
    image = np.maximum(np.asarray(image, dtype=np.float64), 0.0)
    padding = int(padding)
    padded = np.pad(image, padding, mode="reflect") if padding > 0 else image

    psf = gaussian_psf(psf_sigma)
    psf_flipped = psf[::-1, ::-1]  # the adjoint of convolution uses the flipped PSF

    estimate = np.maximum(padded, _EPS)  # start from the observed image
    for _ in range(int(iterations)):
        predicted = convolve(estimate, psf, mode="reflect")         # H estimate
        ratio = padded / np.maximum(predicted, _EPS)                # y / (H estimate)
        correction = convolve(ratio, psf_flipped, mode="reflect")   # H^T (ratio)
        estimate = np.maximum(estimate * correction, 0.0)           # stay non-negative

    if padding > 0:
        estimate = estimate[padding:-padding, padding:-padding]     # remove the padding

    estimate = np.nan_to_num(estimate, nan=0.0, posinf=0.0, neginf=0.0)
    return estimate.astype(np.float32)
