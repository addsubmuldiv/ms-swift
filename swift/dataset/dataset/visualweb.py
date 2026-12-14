"""VisualWebInstruct raw loader; preserve rows and use one shared VL cache."""
import numpy as np
import os
from datasets import Features, List, Value, load_dataset
from pathlib import Path

from swift.dataset import DatasetLoader, DatasetMeta, register_dataset

ROOT = Path(os.environ.get('SWIFT_VISUALWEB_DIR', '/data/raw'))
FIELDS = List({'bytes': Value('binary'), 'path': Value('string')})


def media(text, images):
    text = text or ''
    return '<image>' * max(0, len(images) - text.count('<image>')) + '\n' + text if images else text


def convert(row):
    q = row['question_images'] or []
    a = row['solution_images'] or []
    images = q + a
    return {
        'messages': [{
            'role': 'user',
            'content': media(row['question'], q)
        }, {
            'role': 'assistant',
            'content': media(row['answer'], a)
        }],
        'images':
        images,
        # Fixed per-image processor budget, not a total per-sample budget.
        'chat_template_kwargs': {
            'max_pixels': 1024 * 32**2
        } if images else {}
    }


class VisualWebLoader(DatasetLoader):

    def load(self, dataset_syntax=None, dataset_meta=None, *, use_hf=None):
        files = sorted(str(p) for p in (ROOT / 'data').glob('train_batch_*.parquet'))
        if len(files) != 60 or self.streaming:
            raise ValueError('Expected all 60 original Parquet shards and streaming=false')
        features = Features({
            'question': Value('string'),
            'answer': Value('string'),
            'question_images': FIELDS,
            'solution_images': FIELDS,
            'url': Value('string'),
            'idx': Value('int64')
        })
        workers = min(16, self.num_proc)
        ds = load_dataset('parquet', data_files=files, features=features, split='train', num_proc=workers)
        if len(ds) != 360781:
            raise ValueError(f'Expected 360781 original rows, got {len(ds)}')
        mode = os.environ['SAMPLE_MODE']
        if mode == 'sample':
            rows = sorted(np.random.default_rng(42).choice(len(ds), size=len(ds) * 5 // 100, replace=False).tolist())
            ds = ds.select(rows)
        elif mode != 'full':
            raise ValueError(mode)
        print(f'Selected {len(ds)} rows, mode={mode}, no length filtering', flush=True)
        return ds.map(convert, remove_columns=list(features), num_proc=workers, writer_batch_size=100)


if os.environ.get('SWIFT_VISUALWEB_DIR'):
    register_dataset(
        DatasetMeta(
            dataset_name='VisualWebInstruct_shared', dataset_path=str(ROOT), loader=VisualWebLoader, huge_dataset=True))
