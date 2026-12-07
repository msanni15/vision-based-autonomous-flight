"""Causal camera observations for imitation from recorded trials."""

import random

import torch
from torch.utils.data import DataLoader, Dataset


class FrameHistory(Dataset):
    """Stack RGB frames oldest first and use the current frame's labels."""

    def __init__(self, dataset, offsets):
        self.dataset = dataset
        self.offsets = tuple(offsets)
        if not self.offsets or self.offsets[-1] != 0 or any(
            earlier <= later for earlier, later in zip(self.offsets, self.offsets[1:])
        ):
            raise ValueError("Frame offsets must decrease from oldest to current (zero)")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        trial_index, frame_index = self.dataset.samples[index]
        trial_start = self.dataset.trials[trial_index]["start"]
        history_indices = [index - min(offset, frame_index - trial_start)
                           for offset in self.offsets[:-1]]
        if self.dataset.augment:
            python_rng = random.getstate()
            torch_rng = torch.get_rng_state()
        current = self.dataset[index]
        observations = {index: current["observation"]}
        if self.dataset.augment:
            # Replay the same mirror, affine, and color jitter for each frame.
            # Leave the worker RNG as if one augmented sample was drawn.
            next_python_rng = random.getstate()
            next_torch_rng = torch.get_rng_state()
            try:
                for past in dict.fromkeys(history_indices):
                    if past != index:
                        random.setstate(python_rng)
                        torch.set_rng_state(torch_rng)
                        observations[past] = self.dataset[past]["observation"]
            finally:
                random.setstate(next_python_rng)
                torch.set_rng_state(next_torch_rng)
        else:
            for past in dict.fromkeys(history_indices):
                if past != index:
                    observations[past] = self.dataset[past]["observation"]
        current["observation"] = torch.cat([observations[i] for i in [*history_indices, index]])
        return current


def with_frame_history(loader, offsets):
    if tuple(offsets) == (0,):
        return loader
    return DataLoader(
        FrameHistory(loader.dataset, offsets), batch_size=loader.batch_size,
        sampler=loader.sampler, num_workers=loader.num_workers,
        pin_memory=loader.pin_memory, persistent_workers=loader.persistent_workers,
        drop_last=loader.drop_last,
    )
