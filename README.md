# 🌲 Offroad Segmentation & Safety Analytics

A comprehensive toolkit for off-road terrain segmentation, path planning, and safety analytics using **DINOv2** and **Streamlit**. This project provides an end-to-end pipeline from training a state-of-the-art segmentation model to visualizing real-time safety metrics in an interactive dashboard.

## 🚀 Key Features

*   **Advanced Segmentation**: Utilizes a **DINOv2 (ViT)** backbone with a custom ConvNeXt-style segmentation head for robust terrain understanding.
*   **Real-time Dashboard**: Interactive **Streamlit** application displaying:
    *   LIDAR Point Cloud Visualization
    *   Obstacle Density Heatmaps
    *   Path Planning & Safe Zones
    *   Safety Scores & Collision Risk Alerts
*   **Video Generation**: Tools to create side-by-side comparisons of original footage vs. segmented masks.
*   **Safety Analytics**: Calculates critical metrics like "Mean IoU", "Obstacle Density", and "Collision Probability".

---

## 📂 Project Structure

```text
Offroad_Segmentation_Scripts/
├── app.py                  # Main Streamlit dashboard application
├── train_segmentation.py   # Training script (DINOv2 + Segmentation Head)
├── test_segmentation.py    # Inference script for testing the model
├── create_video.py         # Utility to generate visualization videos
├── visualize.py            # Standalone visualization helpers
├── predictions/            # Directory for storing inference outputs
│   ├── masks/              # Generated segmentation masks
│   ├── evaluation_metrics.txt # Quantitative results
│   └── safety_metrics.json # Generated safety analytics data
├── train_stats/            # Training logs and loss curves
├── ENV_SETUP/              # Environment setup scripts
└── model_epoch_12.pth      # Pre-trained model checkpoints
```

---

## 🛠️ Setup & Installation

### 1. Prerequisites
- Python 3.8+
- CUDA-enabled GPU (recommended for training/inference)

### 2. Environment Setup
You can use the provided batch scripts in `ENV_SETUP/` or install manually.

**Manual Installation:**
```bash
pip install torch torchvision numpy pandas streamlit plotly opencv-python pillow tqdm matplotlib
```

*Note: For GPU support, ensure you install the correct version of PyTorch compatible with your CUDA version. Visit [pytorch.org](https://pytorch.org/get-started/locally/) for specific commands.*

### 3. Data Preparation
The scripts expect the following directory structure for the dataset (relative to the scripts):

```text
../Offroad_Segmentation_Training_Dataset/
    ├── train/
    │   ├── Color_Images/
    │   └── Segmentation/
    └── val/
        ├── Color_Images/
        └── Segmentation/

../Offroad_Segmentation_testImages/
    ├── Color_Images/
    └── Segmentation/
```
*Modify `data_dir` paths in `train_segmentation.py` and `test_segmentation.py` if your data is located elsewhere.*

---

## 💻 Usage Instructions

### Step 1: Train the Model
Train the segmentation head on your dataset.

```bash
python train_segmentation.py
```
*   **Output**: 
    *   Saves the trained model `segmentation_head.pth` in the current directory.
    *   Saves training curves (Loss, IoU, Accuracy) to the `train_stats/` folder.

### Step 2: Run Inference & Evaluation
Evaluate the trained model on the test dataset and generate predictions.

```bash
python test_segmentation.py
```
*   **Output**: 
    *   Generates segmentation masks in `predictions/masks/`.
    *   Saves quantitative metrics to `predictions/evaluation_metrics.txt`.
    *   Creates comparison images (Input vs Ground Truth vs Prediction) in `predictions/comparisons/`.

### Step 3: Generate Visualization Video
Create a video visualization overlaying the segmentation results.

```bash
python create_video.py
```
*   **Output**: Saves `segmentation_video.mp4` in the project root.

### Step 4: Launch the Dashboard
Run the interactive Streamlit command center to view analytics.

```bash
streamlit run app.py
```
*   Opens in your browser (usually at `http://localhost:8501`).
*   **Features**:
    *   View Real-time Safety Scores and Collision Probability.
    *   Analyze Obstacle Density Heatmaps.
    *   Review model performance metrics (IoU per class).
    *   Watch the generated segmentation video.

---

## 📊 Interpreting Results

### Segmentation Classes
The model segments the terrain into the following classes:
*   🌲 **Trees** (Forest Green)
*   🌿 **Lush Bushes** (Lime)
*   🪨 **Rocks** (Gray)
*   🪵 **Logs** (Brown)
*   🍂 **Ground Clutter** (Olive)
*   ☁️ **Sky** (Blue)
*   ...and more.

### Metrics Explained
*   **IoU (Intersection over Union)**: The primary metric for segmentation accuracy. Higher is better (0.0 to 1.0).
*   **Safety Score**: A calculated synthetic metric (0-100%) indicating the safety of the current terrain for navigation.
*   **Obstacle Density**: Percentage of the visible area covered by obstacles (Trees, Rocks, etc.).

---

## 🤖 Model Details

*   **Backbone**: `facebookresearch/dinov2` (ViT-Small/Base/Large)
*   **Head**: Custom ConvNeXt-style decoder with upsampling layers.
*   **Input Resolution**: Resized to multiples of patch size (e.g., 960x540).

## 🤝 Contribution

Feel free to open issues or submit pull requests for improvements to the segmentation head or new dashboard features!
