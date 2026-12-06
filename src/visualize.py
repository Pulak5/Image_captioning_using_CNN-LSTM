from __future__ import annotations

import math
from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom


def plot_attention_overlay(
    image_path_or_pil: str | Path | Image.Image,
    words: list[str],
    alphas: np.ndarray,
    save_path: str | Path | None = None,
    image_size: int = 224,
) -> matplotlib.figure.Figure:
    """Render word-by-word Bahdanau attention heatmaps overlaid on the image.

    Args:
        image_path_or_pil: Path to the image or a PIL Image instance.
        words: Generated caption words of length T.
        alphas: Attention weights array of shape (T, 14, 14).
        save_path: Optional output path to save the rendered figure.
        image_size: Spatial resolution for upsampling attention maps.

    Returns:
        The generated Matplotlib Figure.
    """
    if isinstance(image_path_or_pil, Image.Image):
        pil_img = image_path_or_pil.convert("RGB")
    else:
        with Image.open(image_path_or_pil) as img:
            pil_img = img.convert("RGB")

    display_img = pil_img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    img_array = np.asarray(display_img)

    num_words = min(len(words), len(alphas))
    if num_words == 0:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(img_array)
        ax.set_title("No caption words generated")
        ax.axis("off")
        fig.tight_layout()
        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
        return fig

    ncols = min(5, num_words)
    nrows = math.ceil(num_words / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(num_words):
        ax = axes_flat[idx]
        alpha_map = np.asarray(alphas[idx], dtype=np.float32)
        if alpha_map.ndim == 1:
            side = int(math.sqrt(alpha_map.size))
            alpha_map = alpha_map.reshape(side, side)

        scale_h = image_size / alpha_map.shape[0]
        scale_w = image_size / alpha_map.shape[1]
        upsampled = zoom(alpha_map, (scale_h, scale_w), order=3)
        upsampled = gaussian_filter(upsampled, sigma=1.5)

        ax.imshow(img_array)
        ax.imshow(upsampled, cmap="jet", alpha=0.5)
        ax.set_title(words[idx], fontsize=11, fontweight="semibold", pad=6)
        ax.axis("off")

    for idx in range(num_words, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
