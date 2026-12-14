"""Create a per-record approximate compute cost sidecar without modifying the dataset."""
import argparse
import io
import numpy as np
import time
from datasets import load_from_disk
from pathlib import Path
from PIL import Image
from qwen_vl_utils.vision_process import smart_resize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ds = load_from_disk(args.dataset)
    lengths = np.empty(len(ds), dtype=np.int32)
    costs = np.empty(len(ds), dtype=np.float64)
    patches = np.empty(len(ds), dtype=np.float32)
    bad = i = 0
    t = time.monotonic()
    for batch in ds.select_columns(['lengths', 'images']).iter(batch_size=512):
        for ls, imgs in zip(batch['lengths'], batch['images']):
            lens = ls if isinstance(ls, list) else [ls]
            length = sum(lens)
            ps = []
            for im in imgs or []:
                try:
                    with Image.open(io.BytesIO(im['bytes']) if im.get('bytes') else im['path']) as v:
                        w, h = v.size
                    h, w = smart_resize(h, w, 32, min_pixels=4096, max_pixels=1048576)
                    ps.append(h * w / 256)
                except Exception:
                    bad += 1
                    ps.append(1024)
            scale = min(1., 4 * length / max(sum(ps), 1))
            ps = [p * scale for p in ps]
            lengths[i] = length
            patches[i] = sum(ps)
            costs[i] = 191e9 * length + 3.146e6 * sum(x * x
                                                      for x in lens) + 2.714e9 * sum(ps) + 373248 * sum(x * x
                                                                                                        for x in ps)
            i += 1
        if i % 32768 < 512:
            print('rows', i, 'elapsed', round(time.monotonic() - t, 1), flush=True)
    assert i == len(ds)
    np.savez(Path(args.output), lengths=lengths, costs=costs, patches=patches)
    print('Done', i, 'fallback images', bad, 'patch percentiles', np.quantile(patches, [0, .5, .9, .99, 1]), 'seconds',
          time.monotonic() - t)


if __name__ == '__main__':
    main()
