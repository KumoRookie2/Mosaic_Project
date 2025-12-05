import os
import time

import numpy as np
from PIL import Image
import gradio as gr
from skimage.metrics import structural_similarity as ssim

# -----------------------
# Global configuration
# -----------------------

TILE_DIR = "tiles"          # where your 50 images are
TILE_SIZE = (32, 32)        # (height, width) of each tile in pixels
DEFAULT_GRID = 64           # default grid size N -> N x N cells


# -----------------------
# Step 1: load and preprocess tiles
# -----------------------

def load_tiles(tile_dir=TILE_DIR, tile_size=TILE_SIZE):
    """
    Load all images from tile_dir, resize to tile_size, and compute mean colors.
    Returns:
        tile_images: (N, H, W, 3) uint8
        tile_colors: (N, 3) float32
    """
    tile_images = []
    tile_colors = []

    for fname in os.listdir(tile_dir):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        path = os.path.join(tile_dir, fname)
        img = Image.open(path).convert("RGB")
        # PIL size is (width, height)
        img = img.resize((tile_size[1], tile_size[0]))
        arr = np.array(img, dtype=np.float32)
        mean_color = arr.mean(axis=(0, 1))  # (R,G,B)

        tile_images.append(arr.astype(np.uint8))
        tile_colors.append(mean_color)

    if not tile_images:
        raise RuntimeError(f"No valid images found in {tile_dir}")

    tile_images = np.stack(tile_images, axis=0)      # (N, H, W, 3)
    tile_colors = np.stack(tile_colors, axis=0)      # (N, 3)

    print(f"Loaded {tile_images.shape[0]} tiles.")
    return tile_images, tile_colors


TILE_IMAGES, TILE_COLORS = load_tiles()


# -----------------------
# Step 2: preprocess input image & grid
# -----------------------

def preprocess_image(img: Image.Image, grid_size=DEFAULT_GRID):
    """
    Convert image to RGB and resize so that:
        height = grid_size * TILE_SIZE[0]
        width  = grid_size * TILE_SIZE[1]
    Returns:
        arr: (H,W,3) float32
        grid_h, grid_w: number of cells in each dimension
        cell_h, cell_w: cell size in pixels
    """
    img = img.convert("RGB")

    # target size
    H = grid_size * TILE_SIZE[0]
    W = grid_size * TILE_SIZE[1]
    img = img.resize((W, H))

    arr = np.array(img, dtype=np.float32)

    grid_h = grid_size
    grid_w = grid_size
    cell_h = TILE_SIZE[0]
    cell_w = TILE_SIZE[1]

    return arr, grid_h, grid_w, cell_h, cell_w


def compute_cell_means(arr, grid_h, grid_w, cell_h, cell_w):
    """
    arr: (H,W,3) float32
    returns cell_means: (grid_h, grid_w, 3)
    """
    H, W, _ = arr.shape

    # reshape to (grid_h, cell_h, grid_w, cell_w, 3)
    reshaped = arr.reshape(
        grid_h, cell_h,
        grid_w, cell_w,
        3
    )

    # mean over cell pixels: axes 1 and 3
    cell_means = reshaped.mean(axis=(1, 3))  # (grid_h, grid_w, 3)
    return cell_means


# -----------------------
# Step 3: map cells to tiles
# -----------------------

def map_cells_to_tiles(cell_means, tile_colors=TILE_COLORS):
    """
    cell_means: (Gh, Gw, 3)
    tile_colors: (N, 3)
    returns tile_indices: (Gh, Gw) int
    """
    Gh, Gw, _ = cell_means.shape
    cells_flat = cell_means.reshape(-1, 3)  # (M,3)

    # compute squared distances to all tiles:
    diff = cells_flat[:, None, :] - tile_colors[None, :, :]   # (M,N,3)
    dist2 = np.sum(diff ** 2, axis=2)                         # (M,N)
    tile_idx_flat = np.argmin(dist2, axis=1)                  # (M,)

    return tile_idx_flat.reshape(Gh, Gw)


# -----------------------
# Step 4: build mosaic from tiles
# -----------------------

def build_mosaic(tile_indices, tile_images=TILE_IMAGES, cell_h=TILE_SIZE[0], cell_w=TILE_SIZE[1]):
    """
    tile_indices: (Gh, Gw)
    tile_images: (N,Ht,Wt,3)
    returns mosaic: (Gh*cell_h, Gw*cell_w, 3) uint8
    """
    Gh, Gw = tile_indices.shape
    Ht, Wt = cell_h, cell_w

    mosaic = np.zeros((Gh * Ht, Gw * Wt, 3), dtype=np.uint8)

    for i in range(Gh):
        for j in range(Gw):
            idx = tile_indices[i, j]
            tile = tile_images[idx]  # (Ht,Wt,3)
            r_start = i * Ht
            c_start = j * Wt
            mosaic[r_start:r_start+Ht, c_start:c_start+Wt, :] = tile

    return mosaic


# -----------------------
# Step 5: similarity metrics
# -----------------------

def compute_metrics(original_arr, mosaic_arr):
    """
    original_arr, mosaic_arr: (H,W,3) float32 or uint8
    returns: (mse, ssim_val)
    """
    orig = original_arr.astype(np.float32)
    mosa = mosaic_arr.astype(np.float32)

    mse = np.mean((orig - mosa) ** 2)

    # convert to grayscale for SSIM
    orig_gray = np.dot(orig[..., :3], [0.299, 0.587, 0.114])
    mosa_gray = np.dot(mosa[..., :3], [0.299, 0.587, 0.114])
    ssim_val = ssim(orig_gray, mosa_gray, data_range=orig_gray.max() - orig_gray.min())

    return mse, ssim_val


# -----------------------
# Step 6: full pipeline (called by Gradio)
# -----------------------

def generate_mosaic(input_image, grid_size):
    """
    input_image: PIL.Image from Gradio
    grid_size: integer N -> N x N grid
    """
    start = time.perf_counter()

    # 1) preprocess image & grid
    arr, Gh, Gw, cell_h, cell_w = preprocess_image(input_image, grid_size)
    # 2) compute per-cell mean color (vectorized)
    cell_means = compute_cell_means(arr, Gh, Gw, cell_h, cell_w)
    # 3) pick best tile for each cell (vectorized color distance)
    tile_indices = map_cells_to_tiles(cell_means)
    # 4) build mosaic image
    mosaic_arr = build_mosaic(tile_indices, cell_h=cell_h, cell_w=cell_w)

    # metrics
    mse, ssim_val = compute_metrics(arr, mosaic_arr)
    elapsed = time.perf_counter() - start

    mosaic_img = Image.fromarray(mosaic_arr.astype(np.uint8))
    info = f"Grid: {grid_size}x{grid_size} | MSE: {mse:.2f} | SSIM: {ssim_val:.3f} | Time: {elapsed:.3f}s"

    return mosaic_img, info


# -----------------------
# Step 7: Gradio interface
# -----------------------

def launch_gradio():
    with gr.Blocks() as demo:
        gr.Markdown("# Interactive Image Mosaic Generator")
        gr.Markdown(
            "Upload an image, choose a grid size, and generate a mosaic "
            "using the tile images in the `tiles/` folder."
        )

        with gr.Row():
            input_image = gr.Image(type="pil", label="Input Image")
            output_image = gr.Image(type="pil", label="Mosaic Output")

        grid_slider = gr.Slider(
            minimum=4,
            maximum=64,
            value=DEFAULT_GRID,
            step=4,
            label="Grid size (N x N)"
        )

        info_box = gr.Textbox(label="Metrics & Timing")

        run_button = gr.Button("Generate Mosaic")

        run_button.click(
            fn=generate_mosaic,
            inputs=[input_image, grid_slider],
            outputs=[output_image, info_box]
        )

    demo.launch(share=True)


if __name__ == "__main__":
    launch_gradio()
