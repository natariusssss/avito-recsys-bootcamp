import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

MISSING = -(2**31)


def keys(left, right):
    left = np.asarray(left).astype(np.uint32).astype(np.uint64)
    right = np.asarray(right).astype(np.uint32).astype(np.uint64)
    return (left << 32) | right


def lookup(sorted_ids, ids):
    positions = np.minimum(np.searchsorted(sorted_ids, ids), len(sorted_ids) - 1)
    return positions, sorted_ids[positions] == ids


def read_catalog(path):
    table = pq.read_table(path, columns=['item_id', 'microcat_id', 'region_id'])
    ids = table[0].to_numpy()
    order = np.argsort(ids)
    categories = table[1].to_numpy()[order]
    regions = pc.fill_null(table[2], MISSING).to_numpy()[order]
    return ids[order], categories, regions


def read_requests(path):
    table = pq.read_table(path, columns=['request_id', 'user_id', 'anchor_item_id', 'anchor_view_offset_us'])
    return table[0].to_pylist(), *(table[i].to_numpy() for i in range(1, 4))


def scan_history(path, unknown_ids, users):
    contact_parts = []
    anchors = {}
    unknown = pa.array(unknown_ids, type=pa.int32())
    file = pq.ParquetFile(path)
    cols = ['user_id', 'item_id', 'event_type', 'event_time_offset_us', 'microcat_id', 'region_id']
    for batch in file.iter_batches(batch_size=524288, columns=cols):
        published = pc.less(batch[3], 0)
        if len(unknown):
            mask = pc.and_(published, pc.is_in(batch[1], value_set=unknown))
            for row in batch.select(['item_id', 'event_time_offset_us', 'microcat_id', 'region_id']).filter(mask).to_pylist():
                key = row['item_id']
                current = anchors.get(key)
                if current is None or row['event_time_offset_us'] > current[0]:
                    anchors[key] = (row['event_time_offset_us'], row['microcat_id'], row['region_id'])
        contacts = pc.and_(published, pc.equal(batch[2], 'first_text_message'))
        matched = batch.select(['user_id', 'item_id']).filter(contacts)
        uid = matched[0].to_numpy()
        _, found = lookup(users, uid)
        contact_parts.append(keys(uid[found], matched[1].to_numpy()[found]))
    return np.unique(np.concatenate(contact_parts)), anchors


def audit(data, output):
    main = read_requests(data / 'requests.parquet')
    has_extra = (output / 'answer_extra.csv').exists()
    extra = read_requests(data / 'requests_extra.parquet') if has_extra else main
    request_ids, users, anchor_ids, _ = extra
    catalog_ids, categories, regions = read_catalog(data / 'catalog.parquet')
    pos, in_catalog = lookup(catalog_ids, anchor_ids)
    contacts, history_meta = scan_history(data / 'history.parquet',
                                         np.unique(anchor_ids[~in_catalog]), np.unique(users))
    anchor_categories, anchor_regions = categories[pos], regions[pos]
    for i in np.flatnonzero(~in_catalog):
        _, category, region = history_meta.get(anchor_ids[i], (0, 0, None))
        anchor_categories[i] = category
        anchor_regions[i] = MISSING if region is None else region

    anchor_group = keys(anchor_categories, anchor_regions)
    item_group = keys(categories, regions)
    group_keys, group_counts = np.unique(item_group[regions != MISSING], return_counts=True)
    lengths = np.zeros(len(users), np.int8)
    main_rows = {}
    main_index = {rid: i for i, rid in enumerate(main[0])}
    path = output / ('answer_extra.csv' if has_extra else 'answer.csv')
    batch_size = 10000
    positions, values = [], []

    def check_batch():
        if not values:
            return
        i = np.asarray(positions)
        items = np.asarray(values, dtype=np.int64)
        at, present = lookup(catalog_ids, items)
        if not np.all(present):
            raise ValueError('Recommendation outside the active catalog')
        if np.any((anchor_regions[i] == MISSING) | (item_group[at] != anchor_group[i])):
            raise ValueError('Recommendation in the wrong microcategory or region')
        if np.any(anchor_ids[i] == items):
            raise ValueError('The anchor appears in its own recommendations')
        if np.intersect1d(keys(users[i], items), contacts).size:
            raise ValueError('A previously contacted item was recommended')

    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader) != ['request_id', 'item_ids']:
            raise ValueError('Incorrect header')
        count = 0
        for i, row in enumerate(reader):
            if i >= len(request_ids) or len(row) != 2 or row[0] != request_ids[i]:
                raise ValueError(f'Unexpected CSV row {i + 2}')
            items = [int(value) for value in row[1].split(' ')] if row[1] else []
            if len(items) > 10 or len(items) != len(set(items)):
                raise ValueError(f'Unexpected number of unique recommendations at row {i + 2}')
            lengths[i] = len(items)
            positions.extend([i] * len(items))
            values.extend(items)
            if row[0] in main_index:
                j = main_index[row[0]]
                if any(extra[col][i] != main[col][j] for col in (1, 2, 3)):
                    raise ValueError('Different request metadata in main and extra data')
                main_rows[row[0]] = (row[1], i)
            count += 1
            if count % batch_size == 0:
                check_batch()
                positions.clear()
                values.clear()
        check_batch()
    if count != len(request_ids) or len(main_rows) != len(main[0]):
        raise ValueError('Missing request rows')

    short_reason = {}
    for i in np.flatnonzero(lengths < 10):
        if anchor_regions[i] == MISSING:
            available = 0
            reason = 'unknown_region_or_anchor'
        else:
            group_pos = np.searchsorted(group_keys, anchor_group[i])
            available = int(group_counts[group_pos]) if group_pos < len(group_keys) and group_keys[group_pos] == anchor_group[i] else 0
            user_key = keys(users[i], 0)
            lo = contacts.searchsorted(user_key, side='left')
            hi = contacts.searchsorted(user_key | np.uint64(0xFFFFFFFF), side='right')
            contacted = contacts[lo:hi].astype(np.uint32).view(np.int32)
            item_pos, found = lookup(catalog_ids, contacted)
            blocked = found & (item_group[item_pos] == anchor_group[i]) & (contacted != anchor_ids[i])
            available -= int(blocked.sum()) + int(in_catalog[i])
            reason = 'fewer_than_10_eligible_items'
        if lengths[i] != min(10, available):
            raise ValueError(f'Request {request_ids[i]} returned {lengths[i]} of {available} eligible items')
        short_reason[i] = reason

    with (output / 'answer.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader) != ['request_id', 'item_ids']:
            raise ValueError('Incorrect main file header')
        for rid in main[0]:
            if next(reader, None) != [rid, main_rows[rid][0]]:
                raise ValueError(f'Unexpected prediction for {rid} in answer.csv')
        if next(reader, None) is not None:
            raise ValueError('Extra rows in answer.csv')
    main_size = (output / 'answer.csv').stat().st_size
    if main_size > 5_000_000:
        raise ValueError('answer.csv exceeds 5 MB')

    def summarize(indices):
        hist = Counter(int(lengths[i]) for i in indices)
        causes = Counter(short_reason[i] for i in indices if i in short_reason)
        return {'requests': len(indices), 'list_lengths': dict(sorted(hist.items())),
                'short_list_reasons': dict(causes)}

    result = {'answer.csv': summarize([main_rows[rid][1] for rid in main[0]])}
    result['answer.csv']['bytes'] = main_size
    if has_extra:
        result['answer_extra.csv'] = summarize(range(len(request_ids)))
        result['answer_extra.csv']['bytes'] = path.stat().st_size
    (output / 'verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    audit(args.data, args.output)
