import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

# Configuration
PREDICTION_DIR = os.path.join(os.path.dirname(__file__), 'predictions', 'masks')
# Adjust this path if necessary to point to your original images
ORIGINAL_IMAGES_DIR = os.path.join(os.path.dirname(__file__), '..', 'Offroad_Segmentation_testImages', 'Color_Images')
OUTPUT_VIDEO_PATH = os.path.join(os.path.dirname(__file__), 'segmentation_video.mp4')
FPS = 10  # Frames per second for the video

# Color Palette (same as training/testing script)
COLOR_PALETTE = np.array([
    [0, 0, 0],        # Background - black
    [34, 139, 34],    # Trees - forest green
    [0, 255, 0],      # Lush Bushes - lime
    [210, 180, 140],  # Dry Grass - tan
    [139, 90, 43],    # Dry Bushes - brown
    [128, 128, 0],    # Ground Clutter - olive
    [139, 69, 19],    # Logs - saddle brown
    [128, 128, 128],  # Rocks - gray
    [160, 82, 45],    # Landscape - sienna
    [135, 206, 235],  # Sky - sky blue
], dtype=np.uint8)

def get_original_image_path(mask_filename):
    """
    Find corresponding original image for a mask file.
    Mask format: {original_stem}_pred.png
    """
    stem = mask_filename.stem.replace('_pred', '')
    
    # Check for common image extensions
    for ext in ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']:
        potential_path = Path(ORIGINAL_IMAGES_DIR) / f"{stem}{ext}"
        if potential_path.exists():
            return potential_path
    
    return None

def colorize_mask(mask):
    """Colorize a single-channel mask using the global palette."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(len(COLOR_PALETTE)):
        color_mask[mask == class_id] = COLOR_PALETTE[class_id]
    
    # Convert RGB (palette) to BGR (OpenCV)
    return cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)

def main():
    print("Starting video creation...")
    
    # Get all mask files
    mask_files = sorted(list(Path(PREDICTION_DIR).glob('*_pred.png')))
    
    if not mask_files:
        print(f"Error: No prediction masks found in {PREDICTION_DIR}")
        return

    print(f"Found {len(mask_files)} masks.")

    # Read first image to determine video dimensions
    first_original_path = get_original_image_path(mask_files[0])
    if first_original_path is None:
        print(f"Error: Could not find original image for {mask_files[0].name}")
        return

    first_img = cv2.imread(str(first_original_path))
    h, w = first_img.shape[:2]
    
    # Video writer setup
    # Canvas will be (width * 2, height) for side-by-side
    video_size = (w * 2, h)
    
    # Try avc1 first for browser compatibility (H.264)
    try:
        fourcc = cv2.VideoWriter_fourcc(*'avc1') 
    except:
        print("Warning: avc1 codec not found, falling back to mp4v")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, FPS, video_size)
    
    print(f"Video resolution: {video_size}")
    print(f"Processing frames...")

    for mask_file in tqdm(mask_files):
        # 1. Load Mask
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
            
        # 2. Load Original Image
        original_path = get_original_image_path(mask_file)
        if original_path is None:
            # Fallback: Create black image if original not found
            original_img = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            original_img = cv2.imread(str(original_path))
            # Resize if necessary (though they should match or mask should be resized to image)
            if original_img.shape[:2] != (h, w):
                original_img = cv2.resize(original_img, (w, h))

        # 3. Resize Mask to Match Image
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # 4. Colorize Mask
        mask_color = colorize_mask(mask)

        # 5. Concatenate Side-by-Side
        combined = np.hstack((original_img, mask_color))

        # 6. Write to Video
        out.write(combined)

    out.release()
    print(f"\nVideo saved successfully to: {OUTPUT_VIDEO_PATH}")

if __name__ == "__main__":
    main()
