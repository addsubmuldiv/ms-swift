# Copyright (c) ModelScope Contributors. All rights reserved.
"""Rank-local packed streaming and CPU prefetch, for the local full-data benchmark."""
import os
import queue
import threading
from torch.utils.data import DataLoader

from swift.dataloader import DataLoaderShard
from swift.dataset import IterablePackingDataset
from swift.trainers.mixin import DataLoaderMixin
from swift.utils import get_logger, to_device

logger = get_logger()


class PrefetchPackedDataLoader(DataLoaderShard):
    """Prepare CPU batches concurrently with the running NPU step."""

    def set_epoch(self, epoch):
        if hasattr(self.dataset, 'set_epoch'):
            self.dataset.set_epoch(epoch)
        super().set_epoch(epoch)

    def __iter__(self):
        base_iter = DataLoader.__iter__(self)
        depth = int(os.environ.get('SWIFT_CPU_PREFETCH', '1'))
        if depth <= 0:
            for batch in base_iter:
                yield to_device(batch, self.device)
            return
        pending = queue.Queue(maxsize=depth)
        stopped = threading.Event()

        def put(item):
            while not stopped.is_set():
                try:
                    pending.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        def producer():
            try:
                for batch in base_iter:
                    if not put(('batch', batch)):
                        return
                put(('done', None))
            except BaseException as error:
                put(('error', error))

        thread = threading.Thread(target=producer, name='packed-cpu-prefetch', daemon=True)
        thread.start()
        try:
            while True:
                kind, value = pending.get()
                if kind == 'done':
                    return
                if kind == 'error':
                    raise value
                yield to_device(value, self.device)
        finally:
            stopped.set()
            thread.join(timeout=2)


_original_get_train_dataloader = DataLoaderMixin.get_train_dataloader


def get_train_dataloader(self, skip_batches=0):
    if os.environ.get('SWIFT_RANK_LOCAL_STREAMING') != '1':
        return _original_get_train_dataloader(self, skip_batches=skip_batches)
    if not isinstance(self.train_dataset, IterablePackingDataset) or self.template.sequence_parallel_size > 1:
        raise ValueError(
            'Rank-local streaming benchmark requires a sharded iterable dataset and pure data parallelism.')
    if skip_batches or self.args.dataloader_num_workers:
        raise ValueError('Rank-local streaming benchmark uses no resume and zero DataLoader workers.')
    logger.info(f'Rank-local packed stream: rank {os.environ.get("RANK", "0")}, '
                f'CPU prefetch depth {os.environ.get("SWIFT_CPU_PREFETCH", "1")}')
    return PrefetchPackedDataLoader(
        self.train_dataset,
        device=self.accelerator.device,
        batch_size=self._train_batch_size,
        collate_fn=self.data_collator,
        num_workers=0,
        pin_memory=self.args.dataloader_pin_memory)


if os.environ.get('SWIFT_RANK_LOCAL_STREAMING') == '1':
    DataLoaderMixin.get_train_dataloader = get_train_dataloader
