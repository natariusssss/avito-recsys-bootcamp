import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

CATALOG = ['item_id', 'microcat_id', 'location_id', 'region_id']
HISTORY = ['user_id', 'item_id', 'event_type', 'event_time_offset_us',
           'microcat_id', 'location_id', 'region_id']
REQUESTS = ['user_id', 'anchor_item_id', 'anchor_view_offset_us']
MISSING_REGION = -(2**31)


def encode(path, columns, work, kind):
    target = work / (kind + '.bin')
    file = pq.ParquetFile(path)
    schema = {'catalog': 16, 'history': 32, 'requests': 16}
    size = file.metadata.num_rows * schema[kind]
    stamp_path = target.with_suffix('.source.json')
    stat = path.stat()
    stamp = {'path': str(path.resolve()), 'bytes': stat.st_size,
             'mtime_ns': stat.st_mtime_ns, 'format': 1}
    if (target.exists() and target.stat().st_size == size and stamp_path.exists()
            and json.loads(stamp_path.read_text(encoding='utf-8')) == stamp):
        return
    with target.with_suffix('.partial').open('wb') as stream:
        for i, batch in enumerate(file.iter_batches(batch_size=524288, columns=columns)):
            rows = np.empty((len(batch), schema[kind] // 4), dtype='<i4')
            if kind == 'history':
                rows[:, 0] = batch[0].to_numpy()
                rows[:, 1] = batch[1].to_numpy()
                events = pc.dictionary_encode(batch[2])
                event_codes = {'view': 0, 'favorite': 1, 'first_text_message': 2}
                lookup = np.array([event_codes[x] for x in events.dictionary.to_pylist()])
                rows[:, 2] = lookup[events.indices.to_numpy()]
                rows.view('<i8')[:, 2] = batch[3].to_numpy()
                rows[:, 3] = batch[4].to_numpy()
                rows[:, 6] = batch[5].to_numpy()
                rows[:, 7] = pc.fill_null(batch[6], MISSING_REGION).to_numpy()
            elif kind == 'catalog':
                for j, _ in enumerate(CATALOG):
                    rows[:, j] = pc.fill_null(batch[j], MISSING_REGION).to_numpy()
            else:
                rows[:, 0] = batch[0].to_numpy()
                rows[:, 1] = batch[1].to_numpy()
                rows.view('<i8')[:, 1] = batch[2].to_numpy()
            rows.tofile(stream)
            if kind == 'history' and i % 40 == 39:
                print(f'History: {min((i+1)*524288, file.metadata.num_rows):,} rows', flush=True)
    target.with_suffix('.partial').replace(target)
    stamp_path.write_text(json.dumps(stamp), encoding='utf-8')
    print(f'{kind}: {file.metadata.num_rows:,} rows', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('.'))
    parser.add_argument('--work', type=Path, default=Path('.work'))
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    encode(args.data / 'catalog.parquet', CATALOG, args.work, 'catalog')
    requests = args.data / 'requests_extra.parquet'
    if not requests.exists():
        requests = args.data / 'requests.parquet'
    encode(requests, REQUESTS, args.work, 'requests')
    encode(args.data / 'history.parquet', HISTORY, args.work, 'history')


if __name__ == '__main__':
    main()
