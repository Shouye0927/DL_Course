import glob
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF


def build_pairs(
    data_root="./mc_depth_extracted/data",
    rgb_subdir="screenshots",
    depth_subdir="depth_labels",
):
    depth_files = sorted(glob.glob(os.path.join(data_root, depth_subdir, "*.npy")))
    pairs = []
    for d_path in depth_files:
        stem = os.path.splitext(os.path.basename(d_path))[0]
        r_path = os.path.join(data_root, rgb_subdir, stem + ".png")
        if os.path.exists(r_path):
            pairs.append((r_path, d_path))
    return pairs


class MinecraftDepthDataset(Dataset):
    def __init__(self, pairs, img_size=(256, 256)):
        self.pairs = pairs
        self.img_size = img_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        rgb_path, depth_path = self.pairs[idx]

        rgb = (
            Image.open(rgb_path).convert("RGB").resize(self.img_size, Image.BILINEAR)
        )
        rgb_tensor = TF.to_tensor(rgb)  # [3, H, W], float32 in [0, 1]

        depth_arr = np.load(depth_path).astype(np.float32)
        if depth_arr.ndim == 3:
            depth_arr = depth_arr[..., 0]

        depth_img = Image.fromarray(depth_arr).resize(self.img_size, Image.NEAREST)
        depth_tensor = torch.from_numpy(
            np.array(depth_img, dtype=np.float32)
        ).unsqueeze(0)  # [1, H, W]

        return {"rgb": rgb_tensor, "depth": depth_tensor}


if __name__ == "__main__":
    pairs = build_pairs()
    print("Total matched pairs:", len(pairs))
    assert len(pairs) > 0, "沒有配對到任何檔案！"

    dataset = MinecraftDepthDataset(pairs[:200], img_size=(256, 256))
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)

    batch = next(iter(loader))
    print("RGB batch shape:", batch["rgb"].shape, batch["rgb"].dtype)
    print("Depth batch shape:", batch["depth"].shape, batch["depth"].dtype)
    print(
        "Depth min / max / mean:",
        batch["depth"].min().item(),
        batch["depth"].max().item(),
        batch["depth"].mean().item(),
    )
    print("Has NaN in depth:", torch.isnan(batch["depth"]).any().item())