
"""
Flow Matching (Rectified Flow) training pipeline for state-based robotic control.

This script trains a Multi-Layer Perceptron (MLP) with Adaptive Layer Normalization (AdaLN) 
to predict optimal multi-step action trajectories given continuous joint and spatial states.
"""

import torch
import torch.nn as nn
import h5py
import numpy as np
import math
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from pathlib import Path
import time

# ==============================================================================
# Rotation Utilities
# ==============================================================================

def quat_to_rot_matrix(q: torch.Tensor) -> torch.Tensor:
    """Converts a batch of quaternions to 3x3 rotation matrices.
    
    Args:
        q: Tensor of shape (batch_size, 4) representing quaternions [w, x, y, z].
        
    Returns:
        Tensor of shape (batch_size, 3, 3) representing rotation matrices.
    """
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    
    xx, yy, zz = x**2, y**2, z**2
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z
    
    row0 = torch.stack([1 - 2*yy - 2*zz,     2*xy - 2*wz,     2*xz + 2*wy], dim=-1)
    row1 = torch.stack([    2*xy + 2*wz, 1 - 2*xx - 2*zz,     2*yz - 2*wx], dim=-1)
    row2 = torch.stack([    2*xz - 2*wy,     2*yz + 2*wx, 1 - 2*xx - 2*yy], dim=-1)
    
    return torch.stack([row0, row1, row2], dim=-2)

def rot_matrix_to_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Extracts a 6D continuous rotation representation from a rotation matrix.
    
    Extracts the first two columns of the matrix to avoid antipodal ambiguity
    associated with quaternions during gradient-based optimization.
    
    Args:
        matrix: Tensor of shape (batch_size, 3, 3).
        
    Returns:
        Tensor of shape (batch_size, 6).
    """
    return matrix[:, :, :2].transpose(1, 2).reshape(-1, 6)

def quat_to_6d(q: torch.Tensor) -> torch.Tensor:
    """Convenience function mapping quaternions directly to 6D continuous representations."""
    return rot_matrix_to_6d(quat_to_rot_matrix(q))

def euler_xyz_to_rot_matrix(euler: torch.Tensor) -> torch.Tensor:
    """Converts a batch of Euler XYZ angles to 3x3 rotation matrices."""
    rx, ry, rz = euler[:, 0], euler[:, 1], euler[:, 2]
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    
    Rx = torch.stack([
        torch.ones_like(cx), torch.zeros_like(cx), torch.zeros_like(cx),
        torch.zeros_like(cx), cx, -sx,
        torch.zeros_like(cx), sx, cx
    ], dim=-1).view(-1, 3, 3)
    
    Ry = torch.stack([
        cy, torch.zeros_like(cy), sy,
        torch.zeros_like(cy), torch.ones_like(cy), torch.zeros_like(cy),
        -sy, torch.zeros_like(cy), cy
    ], dim=-1).view(-1, 3, 3)
    
    Rz = torch.stack([
        cz, -sz, torch.zeros_like(cz),
        sz, cz, torch.zeros_like(cz),
        torch.zeros_like(cz), torch.zeros_like(cz), torch.ones_like(cz)
    ], dim=-1).view(-1, 3, 3)
    
    return Rz @ Ry @ Rx

def euler_to_6d(euler: torch.Tensor) -> torch.Tensor:
    """Maps Euler XYZ directly to 6D continuous representations."""
    return rot_matrix_to_6d(euler_xyz_to_rot_matrix(euler))


# ==============================================================================
# Dataset Definition
# ==============================================================================

class VisualDataset(Dataset):
    """Dataset for lazy loading RGB images and proprioception from HDF5."""
    
    def __init__(self, hdf5_path: str, action_horizon: int = 16):
        self.action_horizon = action_horizon
        self.hdf5_path = hdf5_path
        self.index_map = []  # List of (demo_name, step_idx)
        
        print(f"[INFO] Building index map and computing proprio/action stats from {hdf5_path}...")
        
        all_proprio = []
        all_actions = []
        
        with h5py.File(hdf5_path, 'r') as f:
            data = f['data']
            for demo_key in data.keys():
                demo = data[demo_key]
                raw_actions = torch.tensor(demo['actions'][:], dtype=torch.float32)
                
                obs = demo['obs']
                arm_joint_pos = torch.tensor(obs['arm_joint_pos'][:], dtype=torch.float32)
                arm_joint_vel = torch.tensor(obs['arm_joint_vel'][:], dtype=torch.float32)
                ee_pos = torch.tensor(obs['ee_pos'][:], dtype=torch.float32)
                ee_quat = torch.tensor(obs['ee_quat'][:], dtype=torch.float32)
                gripper_pos = torch.tensor(obs['gripper_pos'][:], dtype=torch.float32)
                
                ee_rot_6d = quat_to_6d(ee_quat)
                
                # Proprioception: 6 + 6 + 3 + 6 + 1 = 22
                proprio = torch.cat([arm_joint_pos, arm_joint_vel, ee_pos, ee_rot_6d, gripper_pos], dim=-1)
                
                num_steps = len(raw_actions)
                for i in range(num_steps):
                    self.index_map.append((demo_key, i))
                    
                    all_proprio.append(proprio[i])
                    
                    end_idx = i + action_horizon
                    if end_idx <= num_steps:
                        action_chunk_pos = raw_actions[i:end_idx, :3]
                        action_chunk_gripper = raw_actions[i:end_idx, 6:]
                    else:
                        padding_pos = raw_actions[-1:, :3].repeat(end_idx - num_steps, 1)
                        padding_gripper = raw_actions[-1:, 6:].repeat(end_idx - num_steps, 1)
                        action_chunk_pos = torch.cat([raw_actions[i:, :3], padding_pos], dim=0)
                        action_chunk_gripper = torch.cat([raw_actions[i:, 6:], padding_gripper], dim=0)
                    
                    action_chunk_4d = torch.cat([action_chunk_pos, action_chunk_gripper], dim=-1)
                    all_actions.append(action_chunk_4d)
                    
        self.proprio_tensor = torch.stack(all_proprio)  # [N, 22]
        self.action_tensor = torch.stack(all_actions)  # [N, 16, 4]
        
        self.proprio_mean = self.proprio_tensor.mean(dim=0, keepdim=True)
        self.proprio_std = self.proprio_tensor.std(dim=0, keepdim=True) + 1e-6
        
        self.action_mean = self.action_tensor.mean(dim=(0, 1), keepdim=True)
        self.action_std = self.action_tensor.std(dim=(0, 1), keepdim=True) + 1e-6
        
        # Standardize
        self.proprio_tensor = (self.proprio_tensor - self.proprio_mean) / self.proprio_std
        self.action_tensor = (self.action_tensor - self.action_mean) / self.action_std
        
        print(f"[INFO] Dataset indexed. Total frames: {len(self.index_map)}")
        
        import torchvision.transforms as T
        self.img_transform = T.Compose([
            T.ToTensor(), # Converts [0, 255] uint8 to [0.0, 1.0] float, shapes to (C, H, W)
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Standard ImageNet
        ])
        
        # Initialize thread-local hdf5 file to prevent multiprocess deadlock
        self._h5_file = None

    def _get_h5_file(self):
        if self._h5_file is None:
            self._h5_file = h5py.File(self.hdf5_path, 'r', swmr=True)
        return self._h5_file

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int):
        demo_key, step_idx = self.index_map[idx]
        f = self._get_h5_file()
        
        # Load uint8 array directly from NVMe
        top_img = f['data'][demo_key]['obs/top_rgb'][step_idx]
        front_img = f['data'][demo_key]['obs/front_rgb'][step_idx]
        wrist_img = f['data'][demo_key]['obs/wrist_rgb'][step_idx]
        
        # Apply standard transforms
        top_t = self.img_transform(top_img)
        front_t = self.img_transform(front_img)
        wrist_t = self.img_transform(wrist_img)
        
        proprio = self.proprio_tensor[idx]
        action_chunk = self.action_tensor[idx]
        
        return top_t, front_t, wrist_t, proprio, action_chunk


# ==============================================================================
# Network Architecture
# ==============================================================================

import torchvision.models as models

def replace_bn_with_gn(model, num_groups=32):
    """Recursively replaces all BatchNorm2d layers with GroupNorm."""
    for name, module in model.named_children():
        if isinstance(module, nn.BatchNorm2d):
            gn = nn.GroupNorm(num_groups=num_groups, num_channels=module.num_features)
            setattr(model, name, gn)
        else:
            replace_bn_with_gn(module, num_groups)

class VisionEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        # Use a lightweight but powerful ResNet18 backbone
        resnet = models.resnet18(pretrained=pretrained)
        
        # Replace BatchNorm with GroupNorm for small batch size stability
        replace_bn_with_gn(resnet)
        
        # Remove the final classification FC layer (we don't need to classify ImageNet objects, we need features)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1]) # Outputs (B, 512, 1, 1)
        
    def forward(self, x):
        # x is (B, 3, H, W)
        features = self.backbone(x)
        return features.view(features.size(0), -1) # (B, 512)

class SinusoidalPosEmb(nn.Module):
    """Maps continuous timestep scalars into high-dimensional sinusoidal embeddings."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class DiTBlock(nn.Module):
    """Diffusion Transformer block with AdaLN conditioning."""
    
    def __init__(self, hidden_dim: int, cond_dim: int, n_heads: int = 8):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.Mish(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        # We need 6 modulations for a DiT (shift/scale/gate for both MSA and MLP)
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * hidden_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Chunk the AdaLN outputs into 6 pieces
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(6, dim=-1)
        
        # 1. Multi-Head Self-Attention (MSA) with AdaLN
        x_norm = self.norm1(x)
        x_mod = x_norm * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(x_mod, x_mod, x_mod, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out
        
        # 2. Feed-Forward MLP with AdaLN
        x_norm = self.norm2(x)
        x_mod = x_norm * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_mod)
        
        return x


class FlowMatchingDiT(nn.Module):
    """Conditional Diffusion Transformer for Rectified Flow velocity prediction."""
    
    def __init__(self, state_dim: int = 34, action_dim: int = 4, action_horizon: int = 16):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        
        time_emb_dim = 64
        hidden_dim = 256
        cond_dim = time_emb_dim + state_dim
        n_heads = 8
        
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.Mish(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )
        
        # 1. Tokenizer for the action sequence
        self.x_embedder = nn.Linear(action_dim, hidden_dim)
        
        # 2. 1D Positional Encodings for the sequence length
        self.pos_embed = nn.Parameter(torch.zeros(1, action_horizon, hidden_dim))
        
        # 3. Stack of DiT Blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, cond_dim, n_heads=n_heads),
            DiTBlock(hidden_dim, cond_dim, n_heads=n_heads),
            DiTBlock(hidden_dim, cond_dim, n_heads=n_heads),
            DiTBlock(hidden_dim, cond_dim, n_heads=n_heads),
        ])
        
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.final_adaLN = nn.Linear(cond_dim, 2 * hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, action_dim)

    def forward(self, noisy_actions: torch.Tensor, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        noisy_actions: (B, Horizon, Action_Dim)
        t: (B,)
        state: (B, State_Dim)
        """
        t_emb = self.time_mlp(t)
        cond = torch.cat([t_emb, state], dim=-1) # (B, Cond_Dim)
        
        # Tokenize sequence: (B, Horizon, Action_Dim) -> (B, Horizon, Hidden_Dim)
        # Add Positional Encodings so the Transformer knows the order of the actions
        x = self.x_embedder(noisy_actions) + self.pos_embed
        
        for block in self.blocks:
            x = block(x, cond) 
            
        # Final output modulation and projection back to Action Dim
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        
        v_pred = self.output_proj(x)
        return v_pred


# ==============================================================================
# Training Pipeline
# ==============================================================================

def train():
    """Executes the Rectified Flow training loop over the visual HDF5 dataset."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Initializing Visual DiT training on {device}")
    
    dataset = VisualDataset("IsaacLab/datasets/visua_3cams_500ep.hdf5", action_horizon=16)
    
    # Batch size 32 is standard for Visual Policies due to VRAM constraints
    # Setting num_workers=0 prevents HDF5 C-level deadlocks during PyTorch multiprocessing forks
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    
    # 3 cameras * 512 + 22 proprio = 1558
    vision_encoder = VisionEncoder(pretrained=True).to(device)
    model = FlowMatchingDiT(state_dim=1558, action_dim=4, action_horizon=16).to(device)
    
    # Train both networks end-to-end so GroupNorm layers can recalibrate
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(vision_encoder.parameters()), 
        lr=1e-4, weight_decay=1e-5
    )
    
    log_dir = "runs/flow_matching_visual_" + time.strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir)
    print(f"[INFO] TensorBoard active. View via: tensorboard --logdir=runs")
    
    epochs = 100 
    epoch_losses = []
    Path("models").mkdir(parents=True, exist_ok=True)
    
    from tqdm import tqdm
    print("[INFO] Commencing Visual Rectified Flow Optimization")
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        vision_encoder.train()
        total_loss = 0
        
        # Wrap the dataloader in tqdm to show a live progress bar
        pbar = tqdm(dataloader, desc=f"Epoch [{epoch+1:03d}/{epochs}]", leave=False)
        for batch_idx, (top_img, front_img, wrist_img, proprio, x_1) in enumerate(pbar):
            top_img = top_img.to(device)
            front_img = front_img.to(device)
            wrist_img = wrist_img.to(device)
            proprio = proprio.to(device)
            x_1 = x_1.to(device)
            
            # 1. Process Images
            feat_top = vision_encoder(top_img)
            feat_front = vision_encoder(front_img)
            feat_wrist = vision_encoder(wrist_img)
            
            # 2. Construct the conditioning state vector
            state = torch.cat([feat_top, feat_front, feat_wrist, proprio], dim=-1) # (B, 1558)
            
            # 3. Formulate Rectified Flow Path
            t = torch.rand(state.shape[0], device=device)
            x_0 = torch.randn_like(x_1)
            
            t_expand = t.view(-1, 1, 1)
            x_t = t_expand * x_1 + (1 - t_expand) * x_0
            
            # 4. Predict velocity
            v_true = x_1 - x_0
            v_pred = model(x_t, t, state)
            
            loss = nn.functional.mse_loss(v_pred, v_true)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Log to TensorBoard every 50 batches so you don't have to wait 4 minutes!
            if batch_idx % 50 == 0:
                global_step = epoch * len(dataloader) + batch_idx
                writer.add_scalar('Loss/batch', loss.item(), global_step)
            
        avg_loss = total_loss / len(dataloader)
        epoch_losses.append(avg_loss)
        writer.add_scalar('Loss/train', avg_loss, epoch)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:03d}/{epochs}] | MSE Loss: {avg_loss:.6f}")
            
        # Save intermediate checkpoints every 10 epochs for testing
        if (epoch + 1) % 10 == 0:
            checkpoint_dict = {
                'dit_state_dict': model.state_dict(),
                'vision_state_dict': vision_encoder.state_dict(),
                'proprio_mean': dataset.proprio_mean,
                'proprio_std': dataset.proprio_std,
                'action_mean': dataset.action_mean,
                'action_std': dataset.action_std,
            }
            torch.save(checkpoint_dict, f"models/flow_matching_visual_dit_ep{epoch+1}.pt")
            
    print(f"[INFO] Training completed in {(time.time() - start_time)/60:.2f} minutes.")
    
    # Export model weights and crucial normalization statistics
    save_dict = {
        'dit_state_dict': model.state_dict(),
        'vision_state_dict': vision_encoder.state_dict(),
        'proprio_mean': dataset.proprio_mean,
        'proprio_std': dataset.proprio_std,
        'action_mean': dataset.action_mean,
        'action_std': dataset.action_std,
    }
    torch.save(save_dict, "models/flow_matching_visual_dit.pt")
    print("[INFO] Model checkpoints saved to 'models/flow_matching_visual_dit.pt'")
    
    plt.figure(figsize=(10, 6))
    plt.plot(epoch_losses, color='#1f77b4', linewidth=2)
    plt.title('Visual Flow Matching Policy Optimization')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.savefig('models/training_loss_visual_curve.png')
    print("[INFO] Convergence plot saved to 'models/training_loss_visual_curve.png'")
    
if __name__ == "__main__":
    train()
