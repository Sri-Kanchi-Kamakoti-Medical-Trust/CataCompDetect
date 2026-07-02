import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def show_mask(mask, ax, obj_id=None, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        cmap = plt.get_cmap("tab10")
        cmap_idx = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_idx)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)

def overlay_mask(image, mask, obj_id, alpha=0.5):
    """
    Overlay a mask on an image with a specified alpha blending factor.
    """
    cmap = plt.get_cmap("tab10")
    cmap_idx = 0 if obj_id is None else obj_id
    color = np.array([*cmap(cmap_idx)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    mask_image = (mask_image * 255).astype(np.uint8)
    mask_pil = Image.fromarray(mask_image).convert("RGBA")
    image_pil = Image.fromarray(image).convert("RGBA")
    overlayed_image = Image.blend(image_pil, mask_pil, alpha=alpha).convert("RGB")
    return np.array(overlayed_image)


def show_points(coords, labels, ax, marker_size=200):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0, 0, 0, 0), lw=2))

def get_bounding_box_numpy(mask):
    """
    Get bounding box using np.nonzero() - most direct approach
    Returns: (min_x, min_y, max_x, max_y) or None if mask is empty
    """
    # Find all non-zero pixel coordinates
    y_coords, x_coords = np.nonzero(mask)
    
    if len(y_coords) == 0:
        return None
    
    # Get bounding box coordinates
    min_y, max_y = y_coords.min(), y_coords.max()
    min_x, max_x = x_coords.min(), x_coords.max()
    
    return min_x, min_y, max_x, max_y