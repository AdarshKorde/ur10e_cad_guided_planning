import argparse
import h5py
import torch
import torch.nn as nn
import numpy as np
import cv2
import torchvision.models as models
import torchvision.transforms as T
import sys
from pathlib import Path

# Import the GroupNorm replacement utility from our training script
sys.path.append("/workspace/my_isaac_project/scripts")
from train_flow_matching import replace_bn_with_gn

class SpatialVisionEncoder(nn.Module):
    """A version of our VisionEncoder that stops BEFORE the Global Average Pool,
    retaining the 2D spatial dimensions so we can compute heatmaps."""
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(pretrained=False)
        replace_bn_with_gn(resnet)
        
        # ResNet18 structure: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc
        # We slice off the last two (avgpool and fc) to retain the (8, 10) feature map
        self.spatial_backbone = nn.Sequential(*list(resnet.children())[:-2])
        
    def forward(self, x):
        return self.spatial_backbone(x)

def get_eigen_cam(feature_maps):
    """
    Computes the spatial activation magnitude (L2 norm across the 512 channels)
    to generate a robust 2D spatial heatmap. This completely avoids the sign-inversion
    issues of PCA/SVD which can accidentally invert the background and foreground!
    """
    # feature_maps shape: (1, 512, H', W')
    
    # Compute L2 Norm across the channel dimension
    cam = feature_maps[0].pow(2).sum(dim=0).sqrt() # (8, 10)
    
    # Normalize heatmap to [0, 1] range for visual overlay
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
        
    return cam.detach().cpu().numpy()

def apply_heatmap(img_numpy, heatmap_numpy):
    """
    Resizes the small (8, 10) heatmap to the full (240, 320) image size,
    applies a color map, and alpha-blends it.
    """
    h, w, _ = img_numpy.shape
    
    # 1. Resize heatmap to match original image
    heatmap_resized = cv2.resize(heatmap_numpy, (w, h))
    
    # 2. Convert to 8-bit color map
    heatmap_8bit = np.uint8(255 * heatmap_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_8bit, cv2.COLORMAP_JET) # Returns BGR
    
    # 3. Alpha blend in BGR space! (HDF5 images are RGB)
    img_bgr = cv2.cvtColor(img_numpy, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(img_bgr, 0.6, heatmap_bgr, 0.4, 0)
    return overlay_bgr

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="models/flow_matching_visual_dit_ep40.pt")
    parser.add_argument("--dataset", type=str, default="IsaacLab/datasets/visua_3cams_500ep.hdf5")
    parser.add_argument("--demo", type=str, default="demo_0")
    parser.add_argument("--step", type=int, default=50)
    args = parser.parse_args()
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Initializing Eigen-CAM Visualizer on {device}")
    
    # 1. Load the Model
    model = SpatialVisionEncoder().to(device)
    print(f"[INFO] Loading Vision Encoder weights from {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    
    # Our SpatialVisionEncoder uses the name `spatial_backbone` instead of `backbone`
    state_dict = {}
    for k, v in ckpt['vision_state_dict'].items():
        new_k = k.replace("backbone.", "spatial_backbone.")
        state_dict[new_k] = v
        
    model.load_state_dict(state_dict)
    model.eval()
    
    # 2. Load the specific frame from HDF5
    print(f"[INFO] Extracting frame {args.step} from {args.demo} in {args.dataset}")
    with h5py.File(args.dataset, 'r') as f:
        top_img = f['data'][args.demo]['obs/top_rgb'][args.step]
        front_img = f['data'][args.demo]['obs/front_rgb'][args.step]
        wrist_img = f['data'][args.demo]['obs/wrist_rgb'][args.step]
        
    # Preprocessing identical to training
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    def process_and_cam(img_np, name):
        # Prepare for model
        t_img = transform(img_np).unsqueeze(0).to(device)
        
        # Forward pass to get spatial features
        with torch.inference_mode():
            features = model(t_img) # (1, 512, 8, 10)
            
        # Compute Eigen-CAM
        heatmap = get_eigen_cam(features)
        
        # Apply overlay (overlay is now perfectly BGR)
        overlay_bgr = apply_heatmap(img_np, heatmap)
        
        # Save image with checkpoint name to avoid overwriting
        ckpt_name = Path(args.checkpoint).stem
        out_path = f"/isaac-sim/.gemini/antigravity/brain/540808db-246a-4bc4-8dc5-23371418e3aa/attention_{name}_{ckpt_name}.jpg"
        cv2.imwrite(out_path, overlay_bgr)
        print(f"[SUCCESS] Saved {out_path}")
        
    process_and_cam(top_img, "top")
    process_and_cam(front_img, "front")
    process_and_cam(wrist_img, "wrist")
    print("[INFO] Done!")

if __name__ == "__main__":
    main()
