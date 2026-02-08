import cv2
import numpy as np
import os
from pathlib import Path

# Input folder containing image files
# Input folder containing image files
input_folder = "predictions/masks" 
# Output folder for colorized images
output_folder = os.path.join("predictions", "masks_colorized_view")

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Get all image files in the folder
image_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']
image_files = [f for f in Path(input_folder).iterdir() 
               if f.is_file() and f.suffix.lower() in image_extensions]

print(f"Found {len(image_files)} image files to process")

# Fixed color palette (same as test_segmentation.py)
# 10 distinct colors for 10 classes
color_palette = np.array([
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

# Process each file
for image_file in sorted(image_files):
    print(f"Processing: {image_file.name}")
    
    # Read the image
    im = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)
    
    if im is None:
        print(f"  Skipped: Could not read {image_file.name}")
        continue
    
    # Create colorized image
    # Initialize with black (background)
    im2 = np.zeros((im.shape[0], im.shape[1], 3), dtype=np.uint8)
    
    # Assign colors based on class ID
    # This assumes the input image pixel values correspond to class IDs (0-9)
    for class_id in range(len(color_palette)):
        im2[im == class_id] = color_palette[class_id]
        # Also handle if values are stored as 0, 100, 200 etc. by converting if needed
        # But prediction masks are 0-9 so this direct mapping is correct for predictions
    
    # Save the colorized image
    # Use RGB to BGR conversion for OpenCV saving
    im2_bgr = cv2.cvtColor(im2, cv2.COLOR_RGB2BGR)
    
    output_path = os.path.join(output_folder, f"{image_file.stem}_color.png")
    cv2.imwrite(output_path, im2_bgr)
    print(f"  Saved: {output_path}")

print(f"\nProcessing complete! Colorized images saved to: {output_folder}")
