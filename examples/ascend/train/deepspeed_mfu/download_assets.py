"""Download original benchmark inputs into the mounted host directory."""
import os
from pathlib import Path

root = Path(os.environ.get('SWIFT_DOWNLOAD_DIR', '/download'))
repo = os.environ['REPO']
if os.environ['ASSET'] == 'visualweb':
    import hashlib
    import pyarrow.parquet as pq
    from modelscope.hub.snapshot_download import dataset_snapshot_download

    # The ModelScope repository uses a different name from the original HF revision.
    # Its 60 Parquet files have exactly the same names, sizes and SHA256 digests.
    dataset_snapshot_download(
        dataset_id=repo,
        revision='master',
        local_dir=str(root),
        allow_patterns=['data/train_batch_*.parquet', 'README.md'])
    files = list((root / 'data').glob('train_batch_*.parquet'))
    rows = sum(pq.ParquetFile(p).metadata.num_rows for p in files)
    if len(files) != 60 or rows != 360781:
        raise SystemExit(f'Unexpected dataset snapshot: {len(files)} shards, {rows} rows')
    manifest = (Path(__file__).parent / 'visualweb_files.sha256').read_text().splitlines()
    expected = {name: digest for digest, name in (line.split(maxsplit=1) for line in manifest)}
    if set(expected) != {str(p.relative_to(root)) for p in files}:
        raise SystemExit('Unexpected Parquet filenames')
    for name, digest in expected.items():
        h = hashlib.sha256()
        with (root / name).open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != digest:
            raise SystemExit(f'SHA256 mismatch: {name}')
    print(f'Dataset ready: {len(files)} shards, {rows} rows; all SHA256 checks passed')

else:
    from modelscope import snapshot_download
    snapshot_download(model_id=repo, local_dir=str(root))
    if not (root / 'config.json').is_file() or not list(root.glob('*.safetensors')):
        raise SystemExit('Missing config.json or safetensors weights')
    import json
    for index in root.glob('*.safetensors.index.json'):
        files = set(json.loads(index.read_text())['weight_map'].values())
        missing = [name for name in files if not (root / name).is_file()]
        if missing:
            raise SystemExit(f'Missing weight shards: {missing}')
    print('Model download complete; weight shard index checked.')
