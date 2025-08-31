#!/usr/bin/env python3
import argparse
import os
from typing import Tuple, Dict, List

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def load_image(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = Image.open(path, mode="r").convert("RGB")
    arr = np.array(img).astype(np.float64)  # work in float; convert to uint8 only for display/save
    return arr  # shape (H, W, 3)


def plot_original(img: np.ndarray, title: str = "Original Picture", save_to: str | None = None) -> None:
    plt.figure()
    plt.imshow(np.clip(img.astype(np.uint8), 0, 255))
    plt.title(title)
    plt.axis("off")
    if save_to:
        plt.savefig(save_to, bbox_inches="tight", dpi=150)
    plt.show()


def svd_singular_values_by_channel(img: np.ndarray) -> Dict[str, np.ndarray]:
    colors = ["Red", "Green", "Blue"]
    svs = {}
    for i, name in enumerate(colors):
        channel = img[:, :, i]
        _, S, _ = np.linalg.svd(channel, full_matrices=False)
        svs[name] = S
    return svs


def plot_log_singular_values(svs: Dict[str, np.ndarray], save_to: str | None = None) -> None:
    plt.figure(figsize=(10, 6))
    for name, S in svs.items():
        # add a tiny epsilon to avoid log(0) if any trailing singular values are numerically 0
        plt.plot(np.log(S + 1e-12), label=f"{name} Channel")
    plt.title("Log of Singular Values for Each Color Channel")
    plt.xlabel("Index")
    plt.ylabel("Log(Singular Value)")
    plt.legend()
    plt.grid(True)
    if save_to:
        plt.savefig(save_to, bbox_inches="tight", dpi=150)
    plt.show()


def compress(img: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Truncated SVD per channel (rank k).
    Returns:
        reconst (H,W,3) float64
        s (3,k) singular values kept for each channel
    """
    H, W, _ = img.shape
    reconst = np.zeros_like(img)
    s = np.zeros((3, k))
    for i in range(3):
        X = img[:, :, i]
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        r = min(k, len(S))
        s[i, :r] = S[:r]
        Xk = U[:, :r] @ np.diag(S[:r]) @ Vt[:r, :]
        reconst[:, :, i] = np.clip(Xk, 0, 255)
    return reconst, s


def show_compressions(img: np.ndarray, ks: List[int], save_prefix: str | None = None) -> None:
    rows = len(ks)
    plt.figure(figsize=(7, 4 * rows))
    for idx, k in enumerate(ks, 1):
        reconst, _ = compress(img, k)
        plt.subplot(rows, 1, idx)
        plt.imshow(reconst.astype(np.uint8))
        plt.title(rf"Rank $k={k}$")
        plt.axis("off")
        if save_prefix:
            out_path = f"{save_prefix}_k{k}.png"
            Image.fromarray(reconst.astype(np.uint8)).save(out_path)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_grid.png", bbox_inches="tight", dpi=150)
    plt.show()


def relative_error_channel(img: np.ndarray, k: int, channel: int = 0) -> float:
    """Relative Frobenius error ||X - X_k||_F / ||X||_F for one channel."""
    X = img[:, :, channel]
    _, S, _ = np.linalg.svd(X, full_matrices=False)
    if k >= len(S):
        return 0.0
    num = np.sum(S[k:] ** 2)
    den = np.sum(S ** 2)
    return float(np.sqrt(num / den))


def compression_rate_channel(img: np.ndarray, k: int, channel: int = 0) -> float:
    """
    Storage ratio for one channel using rank-k SVD:
      compressed_size = H*k + k + k*W  (U_k, diag(S_k), Vt_k)
      uncompressed_size = H*W
    """
    X = img[:, :, channel]
    H, W = X.shape
    uncompressed = H * W
    compressed = H * k + k + k * W
    return float(compressed / uncompressed)


def plot_error_and_rate(img: np.ndarray, ks: List[int], channel: int = 0, save_to: str | None = None) -> None:
    errors = [relative_error_channel(img, k, channel) for k in ks]
    rates = [compression_rate_channel(img, k, channel) for k in ks]

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(ks, errors, marker="o")
    plt.xlabel("Rank k")
    plt.ylabel("Relative Frobenius Error")
    plt.title("Relative Error vs Rank k")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(ks, rates, marker="o")
    plt.xlabel("Rank k")
    plt.ylabel("Compression Rate")
    plt.title("Compression Rate vs Rank k")
    plt.grid(True)

    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, bbox_inches="tight", dpi=150)
    plt.show()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SVD-based image compression demo")
    p.add_argument("--image", "-i", type=str, default="disaster-girl.jpg",
                   help="Path to input image (RGB).")
    p.add_argument("--show-original", action="store_true",
                   help="Show original image.")
    p.add_argument("--plot-svs", action="store_true",
                   help="Plot log singular values for each color channel.")
    p.add_argument("--ranks", "-k", type=int, nargs="*", default=[5, 20, 50],
                   help="Ranks to visualize as compressed images.")
    p.add_argument("--curve-max-k", type=int, default=250,
                   help="Max k for error/rate curves (single channel).")
    p.add_argument("--channel", type=int, default=0, choices=[0, 1, 2],
                   help="Channel for curves: 0=Red, 1=Green, 2=Blue.")
    p.add_argument("--save-prefix", type=str, default=None,
                   help="Prefix to save reconstructed images/plots (e.g., 'outputs/run1').")
    return p.parse_args()


def main():
    args = parse_args()
    img = load_image(args.image)

    if args.show_original:
        plot_original(img, save_to=(f"{args.save_prefix}_original.png" if args.save_prefix else None))

    if args.plot_svs:
        svs = svd_singular_values_by_channel(img)
        plot_log_singular_values(svs, save_to=(f"{args.save_prefix}_svs.png" if args.save_prefix else None))

    if args.ranks:
        show_compressions(img, args.ranks, save_prefix=args.save_prefix)

    # curves for single channel
    ks = list(range(1, min(args.curve_max_k, min(img.shape[:2])) + 1))
    plot_error_and_rate(img, ks, channel=args.channel,
                        save_to=(f"{args.save_prefix}_curves_c{args.channel}.png" if args.save_prefix else None))


if __name__ == "__main__":
    main()