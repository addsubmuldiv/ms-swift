"""Adapt only rows longer than the chosen pack, never change the shared cache or remove records."""
import argparse
import json
from datasets import Features, Value, load_from_disk
from pathlib import Path


def prepare_packing_view(model, source, output, packing_length, workers=8):
    """Return True if oversized rows required a separate Qwen3-VL training cache."""
    if packing_length <= 0 or workers <= 0:
        raise ValueError('packing_length and workers must be positive')
    d = load_from_disk(source)
    if not {'lengths', 'images', 'chat_template_kwargs'}.issubset(d.column_names):
        raise ValueError('Expected lengths, images and chat_template_kwargs in the Qwen3-VL cache')
    lengths = list(d['lengths'])
    update = [i for i, ls in enumerate(lengths) if (sum(ls) if isinstance(ls, list) else ls) > packing_length]
    print(f'PACKING_LENGTH={packing_length}: {len(update)}/{len(d)} records exceed pack size', flush=True)
    if not update:
        print('All samples fit. Using the shared cache directly.', flush=True)
        return False
    kwargs = list(d['chat_template_kwargs'])
    _template = None

    def recalc(row, idx):
        row = dict(row)
        nonlocal _template
        if _template is None:
            from swift.model import get_model_processor
            from swift.template import get_template
            _, processor = get_model_processor(model, model_type='qwen3_vl', load_model=False)
            _template = get_template(processor, max_length=packing_length, truncation_strategy='right')
            _template.set_mode('train')
        k = dict(row.get('chat_template_kwargs') or {})
        row['chat_template_kwargs'] = k
        ls = _template.encode(row, return_length=True)['lengths']
        # SWIFT preserves vision placeholders during text truncation. If they alone exceed the pack,
        # lower per-image resolution only for this exceptional sample, never filter the sample.
        if sum(ls) > packing_length and row.get('images'):
            n = len(row['images'])
            budget = min(1024, max(4, (packing_length - 1024 - 2 * n) // n)) * 32**2
            k['max_pixels'] = min(k.get('max_pixels', 1024 * 32**2), budget)
            row['chat_template_kwargs'] = k
            ls = _template.encode(row, return_length=True)['lengths']
        if sum(ls) > packing_length:
            raise ValueError(f'Row {update[idx]} cannot fit PACKING_LENGTH={packing_length}; no sample was removed')
        return {'lengths': ls, 'original_index': update[idx], 'kwargs_json': json.dumps(k)}

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    changed = d.select(update).map(
        recalc,
        with_indices=True,
        remove_columns=d.column_names,
        features=Features({
            'lengths': d.features['lengths'],
            'original_index': Value('int64'),
            'kwargs_json': Value('string')
        }),
        num_proc=min(workers, len(update)),
        load_from_cache_file=False,
        cache_file_name=str(Path(output).parent / 'affected-metadata.arrow'),
        desc='Packing overflow metadata')
    for r in changed:
        i = r['original_index']
        lengths[i] = r['lengths']
        kwargs[i] = json.loads(r['kwargs_json'])
    view = d.remove_columns(['lengths', 'chat_template_kwargs'])
    view = view.add_column('lengths', lengths, feature=d.features['lengths'])
    kw_feature = d.features['chat_template_kwargs']
    encoded = [kw_feature.encode_example(k or {}) for k in kwargs] if hasattr(kw_feature, 'encode_example') else kwargs
    view = view.add_column('chat_template_kwargs', encoded, feature=kw_feature)
    assert len(view) == len(d) and max(sum(x) if isinstance(x, list) else x for x in lengths) <= packing_length
    view.save_to_disk(output)
    print(f'Temporary pack-compatible view ready: {len(view)} rows; source cache untouched.', flush=True)
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--packing-length', required=True, type=int)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    prepare_packing_view(a.model, a.input, a.output, a.packing_length, a.workers)
