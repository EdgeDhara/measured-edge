"""Pack 20 real inputs per model (sounds, photos, images) into main/real/ for the answer check.
real_inputs.npz is made from public datasets (Speech Commands, COCO, CIFAR-10, ToyCar); we don't redistribute the data.
"""
import os
import numpy as np
os.makedirs("main/real", exist_ok=True)
d = np.load("real_inputs.npz")
for m in ("kws", "vww", "ic", "ad"):
    assert d[m].dtype == np.int8 and len(d[m]) == 20
    d[m].tofile(f"main/real/real_{m}.bin"); print(m, d[m].shape)
