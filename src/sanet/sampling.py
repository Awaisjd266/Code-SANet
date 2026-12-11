"""Epoch-keyed batches support exact continuation without reloading skipped images."""

import torch
from torch.utils.data import Sampler


class EpochBatchSampler(Sampler):
    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.epoch, self.start_batch = 0, 0

    def set_epoch(self, epoch, start_batch=0):
        self.epoch, self.start_batch = epoch, start_batch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist()
        for start in range(self.start_batch * self.batch_size, self.size, self.batch_size):
            yield order[start : start + self.batch_size]

    def __len__(self):
        return (self.size + self.batch_size - 1) // self.batch_size - self.start_batch
