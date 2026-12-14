import glob
import os

files = sorted(glob.glob("./mc_depth_extracted/**/*.*", recursive=True))
print("Total extracted files:", len(files))
for f in files[:25]:
    print(" ", f)