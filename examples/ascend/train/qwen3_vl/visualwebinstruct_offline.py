# Copyright (c) ModelScope Contributors. All rights reserved.
"""Offline full-data adapter: no sharding, no runtime streaming patch."""
import os
from datasets import Features, List, Value, load_dataset
from pathlib import Path

from swift.dataset import DatasetLoader, DatasetMeta, register_dataset

DATASET_ROOT = Path(os.environ.get('VISUALWEB_ROOT', '/data/raw'))
IMAGE_FIELDS = List({'bytes': Value('binary'), 'path': Value('string')})


def _add_media_tags(text, images):
    # The raw dataset normally has no media tags. Preserve existing positions
    # when present and add placeholders only for remaining images.
    text = text or ''
    return '<image>' * max(0, len(images) - text.count('<image>')) + '\n' + text if images else text


def convert_row(row, *, image_max_token_num, image_budget, pack_length):
    question_images = row['question_images'] or []
    solution_images = row['solution_images'] or []
    images = question_images + solution_images
    # Preserve the original fixed per-image cap, without a sample-level downgrade.
    per_image_cap = image_max_token_num
    # Optional per-sample budget; never drop images or rows.
    if images and image_budget:
        per_image_cap = min(per_image_cap, max(4, (pack_length - 1024 - 2 * len(images)) // len(images)))
    return {
        'messages': [
            {
                'role': 'user',
                'content': _add_media_tags(row['question'], question_images)
            },
            {
                'role': 'assistant',
                'content': _add_media_tags(row['answer'], solution_images)
            },
        ],
        'images':
        images,
        'chat_template_kwargs': {
            'max_pixels': per_image_cap * 32**2
        } if images else {},
    }


class VisualWebInstructLoader(DatasetLoader):

    def load(self, dataset_syntax=None, dataset_meta=None, *, use_hf=None):
        # Explicit raw struct features avoid eagerly decoding images in the reader.
        # SWIFT's Qwen3-VL template accepts this bytes/path representation directly.
        files = sorted(str(p) for p in (DATASET_ROOT / 'data').glob('train_batch_*.parquet'))
        if not files:
            raise FileNotFoundError(f'No parquet shards found in {DATASET_ROOT}')
        features = Features({
            'question': Value('string'),
            'answer': Value('string'),
            'question_images': IMAGE_FIELDS,
            'solution_images': IMAGE_FIELDS,
            'url': Value('string'),
            'idx': Value('int64'),
        })
        if self.streaming:
            raise ValueError('Offline adapter requires streaming=False')
        workers = min(16, self.num_proc)
        dataset = load_dataset('parquet', data_files=files, features=features, split='train', num_proc=workers)
        # Explicit kwargs are included in the datasets fingerprint. A different
        # packing length or image budget must not reuse stale converted rows.
        return dataset.map(
            convert_row,
            fn_kwargs={
                'image_max_token_num': int(os.environ.get('IMAGE_MAX_TOKEN_NUM', '1024')),
                'image_budget': os.environ.get('SWIFT_IMAGE_BUDGET') == '1',
                'pack_length': int(os.environ.get('SWIFT_PACK_LENGTH', '8192')),
            },
            remove_columns=list(features),
            num_proc=workers,
            writer_batch_size=100)


register_dataset(
    DatasetMeta(
        dataset_name='VisualWebInstruct_full',
        dataset_path=str(DATASET_ROOT),
        loader=VisualWebInstructLoader,
        huge_dataset=True))
