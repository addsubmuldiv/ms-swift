"""Preserve Accelerate's DummyOptim when DeepSpeed owns optimizer construction."""
import functools
from accelerate.utils.deepspeed import DummyOptim
from transformers import Trainer as HfTrainer

from swift.trainers.seq2seq_trainer import Seq2SeqTrainer
from swift.utils import get_logger

logger = get_logger()
_original = Seq2SeqTrainer.create_optimizer


@functools.wraps(_original)
def _create_optimizer(self, model=None):
    if isinstance(self.optimizer, DummyOptim):
        # The DeepSpeed engine consumes DummyOptim.params and constructs the actual
        # CPUAdam. SWIFT's ordinary optimizer empty-group cleanup is not applicable.
        self._optimizer_ori = self.optimizer
        logger.info('DeepSpeed config-managed optimizer: preserve DummyOptim for engine initialization')
        return self.optimizer
    return _original(self, model=model)


Seq2SeqTrainer.create_optimizer = _create_optimizer

# HF deepspeed_init creates a shallow trainer copy for the scheduler callable.
# SWIFT's optimizer_callback in that copy still references the original Trainer,
# whose lr_scheduler is a DummyScheduler. Construct the same HF scheduler on
# the copy and real engine optimizer instead of returning the dummy.

_original_scheduler = Seq2SeqTrainer.create_scheduler


@functools.wraps(_original_scheduler)
def _create_scheduler(self, num_training_steps, optimizer=None):
    if self.is_deepspeed_enabled and optimizer is not None and not isinstance(optimizer, DummyOptim):
        if self.lr_scheduler is None and hasattr(optimizer, 'param_groups'):
            return HfTrainer.create_scheduler(self, num_training_steps, optimizer)
    return _original_scheduler(self, num_training_steps, optimizer)


Seq2SeqTrainer.create_scheduler = _create_scheduler
