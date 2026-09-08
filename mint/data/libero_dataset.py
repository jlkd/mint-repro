import glob
import json
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class LiberoChunkDataset(Dataset):
    """Reads LIBERO-format hdf5 demo files into (image, instruction, action_chunk) samples.

    Each hdf5 file holds one task (its own language instruction, stored in
    the 'data' group's problem_info attr) with many demos. Actions are cut
    into non-overlapping windows of length `horizon` per demo.
    """

    def __init__(self, root: str, horizon: int = 16, camera_key: str = "agentview_rgb"):
        self.horizon = horizon
        self.camera_key = camera_key
        self.samples = []
        self._handles = {}

        for path in sorted(glob.glob(os.path.join(root, "*.hdf5"))):
            with h5py.File(path, "r") as f:
                problem_info = json.loads(f["data"].attrs["problem_info"])
                instruction = problem_info["language_instruction"]
                for demo_key in f["data"].keys():
                    t = f["data"][demo_key]["actions"].shape[0]
                    for start in range(0, t - horizon + 1, horizon):
                        self.samples.append((path, demo_key, start, instruction))

        if not self.samples:
            raise ValueError(f"No action chunks found under {root}")

    def _file(self, path: str) -> h5py.File:
        handle = self._handles.get(path)
        if handle is None:
            handle = h5py.File(path, "r")
            self._handles[path] = handle
        return handle

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, demo_key, start, instruction = self.samples[idx]
        grp = self._file(path)["data"][demo_key]

        actions = grp["actions"][start : start + self.horizon].astype(np.float32)
        image = grp["obs"][self.camera_key][start].astype(np.float32) / 255.0

        return {
            "actions": torch.from_numpy(actions),
            "image": torch.from_numpy(image).permute(2, 0, 1),
            "instruction": instruction,
        }


def collate(batch):
    return {
        "actions": torch.stack([b["actions"] for b in batch]),
        "image": torch.stack([b["image"] for b in batch]),
        "instruction": [b["instruction"] for b in batch],
    }
