import argparse
import hashlib
import json
from pathlib import Path
import time

import numba
import numpy as np

from rank import ROW

from i2i_kernels import (
    CANDIDATE_LIMIT, DAY, MISSING, PROFILE_LIMIT, build_profiles, candidate_features,
    historical_requests, index_events, inverted_profiles, item_graph, item_statistics,
    packed_time_keys, query_seeds,
)

SPLITS = {'train7': -7, 'train3': -3, 'tune2': -2, 'valid1': -1, 'valid1-catalog': -1, 'test': 0}
EVENT = np.dtype([
    ('user', '<i4'), ('item', '<i4'), ('kind', '<i4'), ('category', '<i4'),
    ('time', '<i8'), ('location', '<i4'), ('region', '<i4'),
])
REQUEST = np.dtype([('user', '<i4'), ('anchor', '<i4'), ('time', '<i8')])
CATALOG = np.dtype([('item', '<i4'), ('category', '<i4'), ('location', '<i4'), ('region', '<i4')])


def pairs(first, second):
    return ((first.astype(np.uint32).astype(np.uint64) << 32)
            | second.astype(np.uint32).astype(np.uint64))


def find(sorted_values, values):
    result = np.full(len(values), -1, np.int32)
    if len(sorted_values):
        positions = np.minimum(np.searchsorted(sorted_values, values), len(sorted_values) - 1)
        matched = sorted_values[positions] == values
        result[matched] = positions[matched]
    return result


def group_offsets(key, size):
    offsets = np.zeros(size + 1, np.int32)
    offsets[1:] = np.cumsum(np.bincount(key, minlength=size))
    return offsets


def load_index(work):
    history_path = work / 'history.bin'
    catalog_path = work / 'catalog.bin'
    catalog = np.fromfile(catalog_path, dtype=CATALOG)
    stamp = {}
    for path in (history_path, catalog_path):
        stat = path.stat()
        stamp[path.name] = [stat.st_size, stat.st_mtime_ns]
    stamp_path = work / 'history_index.json'
    event_path = work / 'sorted_events.npy'
    item_path = work / 'sorted_item_ids.npy'
    if (event_path.exists() and item_path.exists() and stamp_path.exists()
            and json.loads(stamp_path.read_text(encoding='utf-8')) == stamp):
        events = np.load(event_path, mmap_mode='r')
        ids = np.load(item_path)
    else:
        raw = np.memmap(history_path, dtype=EVENT, mode='r')
        ids = np.union1d(catalog['item'], np.unique(raw['item']))
        bucket_edges = (np.arange(65537, dtype=np.int64) << 16) + MISSING
        buckets = np.searchsorted(ids, bucket_edges).astype(np.int32)
        print(f'Indexing {len(raw):,} events and {len(ids):,} items', flush=True)
        keys = packed_time_keys(raw)
        if len(keys):
            order = np.argsort(keys, kind='stable')
        else:
            order = np.lexsort((raw['time'], raw['user']))
        del keys
        temp = work / 'sorted_events.partial'
        events = np.lib.format.open_memmap(temp, mode='w+', dtype=EVENT, shape=(len(raw),))
        index_events(raw, order, ids, buckets, events)
        events.flush()
        del events
        temp.replace(event_path)
        np.save(item_path, ids)
        stamp_path.write_text(json.dumps(stamp), encoding='utf-8')
        events = np.load(event_path, mmap_mode='r')
    starts = np.r_[0, np.flatnonzero(events['user'][1:] != events['user'][:-1]) + 1, len(events)].astype(np.int32)
    users = events['user'][starts[:-1]]
    catalog_positions = find(ids, catalog['item'])
    return events, ids, users, starts, catalog, catalog_positions


def item_groups(meta):
    known = np.flatnonzero(meta[:, 2] != MISSING).astype(np.int32)
    group_keys, grouped = np.unique(pairs(meta[known, 0], meta[known, 2]), return_inverse=True)
    groups = np.full(len(meta), -1, np.int32)
    groups[known] = grouped
    return groups, len(group_keys)


def catalog_index(meta, active, popularity, grouping):
    groups, group_count = grouping
    known = np.flatnonzero(groups >= 0)
    eligible = np.where(active, groups, -1).astype(np.int32)
    valid = np.flatnonzero(eligible >= 0).astype(np.int32)
    by_group = valid[np.lexsort((-popularity[valid], eligible[valid]))]
    group_starts = group_offsets(eligible[by_group], group_count)
    rank = np.zeros(len(meta), np.int32)
    rank[by_group] = np.arange(len(by_group), dtype=np.int32) - group_starts[eligible[by_group]]

    locations = meta[:, 1]
    local_valid = valid[locations[valid] != MISSING]
    local_key = pairs(eligible[local_valid], locations[local_valid])
    bucket_keys, buckets = np.unique(local_key, return_inverse=True)
    local_order = np.lexsort((-popularity[local_valid], buckets))
    local_items = local_valid[local_order]
    local_starts = group_offsets(buckets[local_order], len(bucket_keys))
    local_index = np.full(len(meta), -1, np.int32)
    local_index[local_valid] = buckets
    outside = known[~active[known] & (locations[known] != MISSING)]
    local_index[outside] = find(bucket_keys, pairs(groups[outside], locations[outside]))
    return groups, eligible, by_group, group_starts, local_items, local_starts, local_index, rank


def popular_candidates(group_items, anchor, contacted):
    pool = group_items[:CANDIDATE_LIMIT + len(contacted) + 1]
    pool = pool[(pool != anchor) & ~np.isin(pool, contacted)]
    return pool[:CANDIDATE_LIMIT]


def validation_signature(*arrays):
    signature = hashlib.sha256()
    for values in arrays:
        signature.update(values.tobytes())
    return signature.hexdigest()


def catalog_targets(events, starts, ends, cutoff, users, anchors, groups, eligible):
    labels = []
    offsets = [0]
    for user, anchor in zip(users, anchors):
        history = events[starts[user]:ends[user]]
        contacted = history['item'][history['kind'] == 2]
        future = events[ends[user]:starts[user + 1]]
        targets = future['item'][(future['time'] < cutoff + DAY) & (future['kind'] == 2)]
        targets = targets[(targets != anchor) & (eligible[targets] == groups[anchor])]
        targets = np.setdiff1d(targets, contacted)
        labels.append(targets)
        offsets.append(offsets[-1] + len(targets))
    items = np.concatenate(labels) if labels else np.empty(0, dtype=np.int32)
    return items, np.asarray(offsets, dtype=np.int32)


def write_popularity_baseline(work, users, anchors, viewed, labels, label_starts,
                              events, starts, ends, groups, group_items, group_starts):
    query_signature = validation_signature(users, anchors, viewed, labels, label_starts)
    hits = np.zeros((len(users), CANDIDATE_LIMIT), dtype=bool)
    for q, (user, anchor) in enumerate(zip(users, anchors)):
        group = groups[anchor]
        history = events[starts[user]:ends[user]]
        contacted = history['item'][history['kind'] == 2]
        pool = popular_candidates(group_items[group_starts[group]:group_starts[group + 1]],
                                  anchor, contacted)
        relevant = labels[label_starts[q]:label_starts[q + 1]]
        hits[q, :len(pool)] = np.isin(pool, relevant)
    target = work / 'valid1.popularity.npz'
    with target.with_suffix('.partial').open('wb') as stream:
        np.savez(stream, hits=hits, query_signature=query_signature)
    target.with_suffix('.partial').replace(target)
    return query_signature


def write_output(target, request_count, totals, report, compute):
    temp = target.with_suffix('.partial')
    batch = 8192
    positions = np.arange(CANDIDATE_LIMIT)
    with temp.open('wb') as stream:
        for lo in range(0, request_count, batch):
            hi = min(lo + batch, request_count)
            items, labels, features, lengths = compute(lo, hi)
            keep = positions[None, :] < lengths[:, None]
            rows = np.empty(int(lengths.sum()), dtype=ROW)
            rows['query'] = np.repeat(np.arange(lo, hi, dtype=np.uint32), lengths)
            rows['item'] = items[keep]
            rows['label'] = labels[keep]
            rows['features'] = features[keep]
            rows.tofile(stream)
            if hi % (batch * 8) == 0 or hi == request_count:
                print(f'{hi:,}/{request_count:,} requests', flush=True)
    totals.astype('<u4').tofile(str(target) + '.counts')
    temp.replace(target)
    Path(str(target) + '.meta').write_text(json.dumps(report), encoding='utf-8')


def build_snapshot(work, name, index):
    start_time = time.perf_counter()
    events, ids, user_ids, starts, catalog, positions = index
    cutoff = SPLITS[name] * DAY
    live = name == 'test'
    full_catalog = name == 'valid1-catalog'
    meta = np.full((len(ids), 3), MISSING, np.int32)
    listed = np.zeros(len(ids), bool)
    if live:
        listed[positions] = True
        for col, field in enumerate(('category', 'location', 'region')):
            meta[positions, col] = catalog[field]
    ends, stats = item_statistics(events, starts, cutoff, meta, listed, live)
    if live:
        requests = np.fromfile(work / 'requests.bin', dtype=REQUEST)
        users = find(user_ids, requests['user'])
        anchors = find(ids, requests['anchor'])
        viewed = requests['time'].copy()
        labels = np.empty(0, np.int32)
        label_starts = np.zeros(len(requests) + 1, np.int32)
        targets, unseen = 0, 0
    else:
        grouping = item_groups(meta)
        pseudo = historical_requests(events, starts, ends, grouping[0], meta, cutoff)
        users, anchors, viewed, labels, label_starts = (
            np.fromiter(values, dtype=dtype)
            for values, dtype in zip(pseudo[:5], ('i4', 'i4', 'i8', 'i4', 'i4'))
        )
        targets, unseen = pseudo[5:]
    report = {}
    if full_catalog:
        signature = validation_signature(users, anchors, viewed, labels, label_starts)
        original = json.loads((work / 'valid1.python.features.meta').read_text(encoding='utf-8'))
        if signature != original.get('query_signature'):
            raise ValueError('The full-catalog run must reuse the original validation cohort')
        report['original_validation_signature'] = signature
        listed[positions] = True
        missing = meta[positions, 2] == MISSING
        for col, field in enumerate(('category', 'location', 'region')):
            meta[positions[missing], col] = catalog[field][missing]

    if live or full_catalog:
        grouping = item_groups(meta)
    active = listed if live or full_catalog else meta[:, 2] != MISSING
    (groups, eligible, group_items, group_starts, local_items, local_starts,
     local_index, group_rank) = catalog_index(meta, active, stats[:, 5], grouping)
    if full_catalog:
        labels, label_starts = catalog_targets(events, starts, ends, cutoff, users, anchors,
                                               groups, eligible)
        cold = (stats[:, :3] == 0).all(axis=1)
        report.update({
            'catalog_items': len(catalog),
            'eligible_catalog_items': int((eligible >= 0).sum()),
            'eligible_catalog_items_without_history': int((cold & (eligible >= 0)).sum()),
            'relevant_items_without_history': int(cold[labels].sum()),
            'total_queries': len(users),
        })
    missing_groups = (anchors < 0) | (groups[anchors] < 0)
    print(f'{name}: {len(users):,} requests, {missing_groups.sum():,} without known group', flush=True)
    report['requests_with_unknown_group'] = int(missing_groups.sum())
    if not full_catalog:
        report['eligible_and_unobserved_targets'] = int(targets)
        report['unobserved_targets'] = int(unseen)
    if name == 'valid1':
        report['query_signature'] = write_popularity_baseline(
            work, users, anchors, viewed, labels, label_starts, events, starts, ends,
            groups, group_items, group_starts)
    capacity = int(np.minimum(ends - starts[:-1], PROFILE_LIMIT).sum())
    offsets, profiles = build_profiles(events, starts, ends, groups, cutoff, capacity)
    seed_ids, seed_weights = query_seeds(users, anchors, groups, offsets, profiles)
    seed_items = np.unique(seed_ids[seed_ids >= 0])
    seed_index = np.full(len(ids), -1, np.int32)
    seed_index[seed_items] = np.arange(len(seed_items), dtype=np.int32)
    posting_starts, postings = inverted_profiles(offsets, profiles, seed_index, len(seed_items))
    print(f'{name}: {len(seed_items):,} graph seeds, {len(profiles):,} profile interactions', flush=True)
    neighbors, weights = item_graph(seed_items, offsets, profiles, posting_starts, postings,
                                    groups, eligible, stats)
    del postings, posting_starts, profiles, offsets
    active_seed = seed_ids >= 0
    seed_ids[active_seed] = seed_index[seed_ids[active_seed]]

    def compute(lo, hi):
        batch = slice(lo, hi)
        return candidate_features(
            events, starts, ends, cutoff, users[batch], anchors[batch], viewed[batch],
            labels, label_starts[lo:hi + 1], ids, stats, eligible, groups, meta[:, 1],
            group_items, group_starts, local_items, local_starts, local_index, group_rank,
            seed_ids[batch], seed_weights[batch], neighbors, weights)

    write_output(work / (name + '.python.features'), len(users), np.diff(label_starts), report, compute)
    print(f'{name}: {time.perf_counter() - start_time:.2f} seconds', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('splits', nargs='+', choices=SPLITS)
    parser.add_argument('--work', type=Path, default=Path('.work'))
    args = parser.parse_args()
    numba.set_num_threads(min(8, numba.get_num_threads()))
    started = time.perf_counter()
    index = load_index(args.work)
    print(f'History index: {time.perf_counter() - started:.2f} seconds', flush=True)
    for name in args.splits:
        build_snapshot(args.work, name, index)


if __name__ == '__main__':
    main()
