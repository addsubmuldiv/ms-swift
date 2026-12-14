"""Native map-style data-parallel sampler: equalize estimated cost within each microbatch.
Every rank constructs the same seeded order. No records are filtered or modified.
"""
import functools
import numpy as np
import os
import torch

from swift.dataloader.shard import BatchSamplerShard
from swift.trainers.seq2seq_trainer import Seq2SeqTrainer
from swift.utils import get_logger

logger = get_logger()
_original_iter = BatchSamplerShard.__iter__
_original_loader = Seq2SeqTrainer.get_train_dataloader


def _balanced_iter(self):
    costs = getattr(self, '_swift_costs', None)
    if costs is None:
        yield from _original_iter(self)
        return
    generator = torch.Generator().manual_seed(self.curr_seed)
    count = self.total_samples * self.world_size
    order = torch.randperm(count, generator=generator).tolist()
    width = self.world_size * self.batch_size
    window = width * int(os.environ.get('SWIFT_BALANCE_WINDOW_BATCHES', '16'))
    total_idx = []
    for start in range(0, count, window):
        chunk = sorted(order[start:start + window], key=lambda i: costs[i], reverse=True)
        batches = [chunk[j:j + width] for j in range(0, len(chunk), width)]
        # Randomize group order so each epoch is not sorted by cost.
        for j in torch.randperm(len(batches), generator=generator).tolist():
            group = batches[j]
            stripes = [group[k:k + self.world_size] for k in range(0, len(group), self.world_size)]
            for k, stripe in enumerate(stripes):
                total_idx.extend(stripe if k % 2 == 0 else stripe[::-1])
    assert len(total_idx) == count and len(set(total_idx)) == count
    rank_order = total_idx[self.rank::self.world_size]
    for start in range(0, len(rank_order), self.batch_size):
        batch = rank_order[start:start + self.batch_size]
        if len(batch) == self.batch_size or not self.drop_last:
            yield batch


@functools.wraps(_original_loader)
def _loader(self, *args, **kwargs):
    dl = _original_loader(self, *args, **kwargs)
    data = self.train_dataset
    sampler = dl.batch_sampler
    if not isinstance(sampler, BatchSamplerShard) or not hasattr(data, 'packed_idx'):
        raise ValueError('Cost balancing expects native DP packing and BatchSamplerShard')
    meta = np.load(os.environ['SWIFT_VISUAL_COST_FILE'])
    cost, lengths = meta['costs'], meta['lengths']
    if len(cost) != len(data.dataset):
        raise ValueError('Cost sidecar row count mismatch')
    # Ensure cached dataset order is exactly the sidecar order.
    actual = np.asarray([sum(ls) if isinstance(ls, list) else ls for ls in data.dataset['lengths']])
    if not np.array_equal(actual, lengths):
        raise ValueError('Cost sidecar lengths do not match cached dataset order')
    sampler._swift_costs = np.asarray([float(cost[idx].sum()) for idx in data.packed_idx])
    logger.info(f'Visual-cost balancing: {len(sampler._swift_costs)} packs; '
                f'cost quantiles (TFLOPs)={np.quantile(sampler._swift_costs / 1e12, [0, .1, .5, .9, 1]).tolist()}')
    return dl


BatchSamplerShard.__iter__ = _balanced_iter
Seq2SeqTrainer.get_train_dataloader = _loader
