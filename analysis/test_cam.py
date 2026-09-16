import torch
import torchvision.models as models
import torchvision.transforms as T
import sys
import h5py

sys.path.append("/workspace/my_isaac_project/scripts")
from train_flow_matching import replace_bn_with_gn
import torch.nn as nn

class SpatialVisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(pretrained=False)
        replace_bn_with_gn(resnet)
        self.spatial_backbone = nn.Sequential(*list(resnet.children())[:-2])
        
    def forward(self, x):
        return self.spatial_backbone(x)

device = torch.device('cuda:0')
model = SpatialVisionEncoder().to(device)
ckpt = torch.load('models/flow_matching_visual_dit_ep40.pt', map_location=device)
state_dict = {}
for k, v in ckpt['vision_state_dict'].items():
    state_dict[k.replace('backbone.', 'spatial_backbone.')] = v
model.load_state_dict(state_dict)
model.eval()

with h5py.File('IsaacLab/datasets/visua_3cams_500ep.hdf5', 'r') as f:
    top_img = f['data']['demo_0']['obs/top_rgb'][50]
    
transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
t_img = transform(top_img).unsqueeze(0).to(device)

with torch.inference_mode():
    features = model(t_img)

cam = features[0].pow(2).sum(dim=0).sqrt()
print(f"Min: {cam.min().item():.4f}, Max: {cam.max().item():.4f}, Mean: {cam.mean().item():.4f}")
print(cam)
