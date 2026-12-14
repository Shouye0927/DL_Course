import os
import tarfile
from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    repo_id="JulianBvW/Minecraft-Depth-Images",
    repo_type="dataset",
    local_dir="./mc_depth_raw",
)

for root, dirs, files in os.walk(local_dir):
    for f in files:
        full_path = os.path.join(root, f)
        print("Found:", full_path)
        if f.endswith((".tar.gz", ".tgz", ".tar")):
            os.makedirs("./mc_depth_extracted", exist_ok=True)
            with tarfile.open(full_path, "r:*") as tar:
                tar.extractall("./mc_depth_extracted", filter="data")
            print("Extracted:", f)