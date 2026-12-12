import numpy as np
from numba import njit, prange, types
from numba.typed import Dict, List

HOUR = 3_600_000_000
DAY = 24 * HOUR
MINUTE = HOUR // 60
MISSING = np.iinfo(np.int32).min
NEVER = np.iinfo(np.int64).min
PROFILE_LIMIT = 48
NEIGHBOR_LIMIT = 64
POSTING_LIMIT = 1800
CANDIDATE_LIMIT = 100
FEATURE_COUNT = 27
USER_SIGNAL = types.UniTuple(types.int64, 4)


@njit(cache=True)
def packed_time_keys(raw):
    keys = np.empty(len(raw), np.uint64)
    origin = raw['time'].min() if len(raw) else 0
    for i in range(len(raw)):
        row = raw[i]
        offset = row['time'] - origin
        milliseconds = offset // 1000
        if milliseconds > 0xFFFFFFFF or offset % 1000:
            return keys[:0]
        user = np.uint64(np.int64(row['user']) - MISSING)
        keys[i] = (user << np.uint64(32)) | np.uint64(milliseconds)
    return keys


@njit(cache=True, parallel=True)
def index_events(raw, order, ids, buckets, events):
    for i in prange(len(raw)):
        row = raw[order[i]]
        bucket = (np.int64(row['item']) - MISSING) >> 16
        lo, hi = buckets[bucket], buckets[bucket + 1]
        while lo < hi:
            mid = (lo + hi) // 2
            if ids[mid] < row['item']:
                lo = mid + 1
            else:
                hi = mid
        events[i] = row
        events[i]['item'] = lo


@njit(cache=True)
def item_statistics(events, starts, cutoff, meta, listed, live):
    ends = np.empty(len(starts) - 1, np.int32)
    last = np.full(len(meta), NEVER, np.int64)
    stats = np.zeros((len(meta), 6), np.float32)
    stats[:, 4] = 673
    decay = np.exp2(-np.arange(674) / 120.0)
    intent = np.exp2(-np.arange(674) / 168.0)
    for u in range(len(ends)):
        start, stop = starts[u], starts[u + 1]
        j = start
        while j < stop and events[j]['time'] < cutoff:
            row = events[j]
            item, kind, time = row['item'], row['kind'], row['time']
            age = min((cutoff - time) // HOUR, 673)
            stats[item, 4] = min(stats[item, 4], age)
            if kind == 0:
                stats[item, 0] += decay[age]
                stats[item, 3] += age < 24
            else:
                stats[item, kind] += intent[age]
            if (not live or not listed[item]) and time >= last[item]:
                last[item] = time
                meta[item, 0] = row['category']
                meta[item, 1] = row['location']
                meta[item, 2] = row['region']
            j += 1
        ends[u] = j
    for i in range(len(meta)):
        v, f, c, recent, age, _ = stats[i]
        stats[i, 5] = np.log1p(v + 3 * f + 6 * c) + 0.28 * np.log1p(recent) + 0.22 * decay[int(age)]
    return ends, stats


@njit(cache=True)
def historical_requests(events, starts, ends, groups, meta, cutoff):
    users = List.empty_list(types.int32)
    anchors = List.empty_list(types.int32)
    times = List.empty_list(types.int64)
    labels = List.empty_list(types.int32)
    offsets = List.empty_list(types.int32)
    offsets.append(np.int32(0))
    matching_targets, unseen_targets = 0, 0
    for u in range(len(ends)):
        first, end, stop = starts[u], ends[u], starts[u + 1]
        if first == end or end == stop or events[end - 1]['time'] < cutoff - 6 * HOUR:
            continue
        future = Dict.empty(types.int64, types.int64)
        for j in range(end, stop):
            row = events[j]
            if row['time'] >= cutoff + DAY:
                break
            if row['kind'] == 2 and row['item'] not in future:
                future[row['item']] = j
        if not len(future):
            continue
        excluded = set()
        for j in range(first, end):
            if events[j]['kind'] == 2:
                excluded.add(events[j]['item'])
        seen = set()
        emitted = 0
        for j in range(end - 1, first - 1, -1):
            row = events[j]
            if row['time'] < cutoff - 6 * HOUR or emitted == 5:
                break
            anchor = row['item']
            group = groups[anchor]
            if row['kind'] != 0 or group < 0 or anchor in seen:
                continue
            seen.add(anchor)
            for item, k in future.items():
                if item == anchor or item in excluded:
                    continue
                if groups[item] == group:
                    matching_targets += 1
                    labels.append(np.int32(item))
                elif groups[item] < 0 and (events[k]['category'] == meta[anchor, 0]
                                           and events[k]['region'] == meta[anchor, 2]):
                    matching_targets += 1
                    unseen_targets += 1
            if len(labels) != offsets[-1]:
                users.append(np.int32(u))
                anchors.append(anchor)
                times.append(row['time'])
                offsets.append(np.int32(len(labels)))
                emitted += 1
    return users, anchors, times, labels, offsets, matching_targets, unseen_targets


@njit(cache=True)
def build_profiles(events, starts, ends, groups, cutoff, size):
    offsets = np.empty(len(starts), np.int32)
    profiles = np.empty((size, 3), np.int32)
    offset = 0
    for u in range(len(ends)):
        offsets[u] = offset
        count = 0
        for j in range(ends[u] - 1, starts[u] - 1, -1):
            row = events[j]
            age = (cutoff - row['time']) // MINUTE
            if age >= 14 * 24 * 60 or (count == PROFILE_LIMIT and age >= 24 * 60):
                break
            item, kind = row['item'], row['kind']
            if groups[item] < 0:
                continue
            previous = 0
            while previous < count and profiles[offset + previous, 0] != item:
                previous += 1
            if previous < count:
                profiles[offset + previous, 2] = max(profiles[offset + previous, 2], kind)
            elif count < PROFILE_LIMIT:
                profiles[offset + count, 0] = item
                profiles[offset + count, 1] = age
                profiles[offset + count, 2] = kind
                count += 1
        offset += count
    offsets[-1] = offset
    return offsets, profiles[:offset]


@njit(cache=True, parallel=True)
def query_seeds(users, anchors, groups, offsets, profiles):
    ids = np.full((len(users), 6), -1, np.int32)
    weights = np.zeros(ids.shape, np.float32)
    for q in prange(len(users)):
        u, anchor = users[q], anchors[q]
        if anchor < 0 or groups[anchor] < 0:
            continue
        ids[q, 0], weights[q, 0] = anchor, 1.0
        if u < 0:
            continue
        count = 1
        for k in range(offsets[u], offsets[u + 1]):
            item, age, kind = profiles[k]
            if age >= 7 * 24 * 60 or count == 6:
                break
            if item != anchor and groups[item] == groups[anchor]:
                ids[q, count] = item
                weights[q, count] = (1.0 + 0.3 * kind) * np.exp2(-age / 2160.0)
                count += 1
    return ids, weights


@njit(cache=True)
def inverted_profiles(offsets, profiles, seed_index, seed_count):
    counts = np.zeros(seed_count, np.int32)
    for p in range(len(profiles)):
        idx = seed_index[profiles[p, 0]]
        if idx >= 0 and counts[idx] < POSTING_LIMIT:
            counts[idx] += 1
    starts = np.zeros(seed_count + 1, np.int32)
    starts[1:] = np.cumsum(counts)
    postings = np.empty((starts[-1], 2), np.int32)
    cursor = starts[:-1].copy()
    for u in range(len(offsets) - 1):
        for p in range(offsets[u], offsets[u + 1]):
            idx = seed_index[profiles[p, 0]]
            if idx >= 0 and cursor[idx] < starts[idx + 1]:
                postings[cursor[idx], 0] = u
                postings[cursor[idx], 1] = profiles[p, 1]
                cursor[idx] += 1
    return starts, postings


@njit(cache=True, parallel=True)
def item_graph(seeds, offsets, profiles, starts, postings, groups, eligible_groups, stats):
    ids = np.full((len(seeds), NEIGHBOR_LIMIT), -1, np.int32)
    weights = np.zeros((len(seeds), NEIGHBOR_LIMIT, 2), np.float32)
    recency_decay = np.exp2(-np.arange(337) / 168.0)
    visit_decay = np.exp2(-np.arange(97) / 120.0)
    transition_decay = np.exp2(-np.arange(361) / 45.0)
    for s in prange(len(seeds)):
        source = seeds[s]
        group = groups[source]
        covisit = Dict.empty(types.int64, types.float64)
        forward = Dict.empty(types.int64, types.float64)
        for p in range(starts[s], starts[s + 1]):
            u, source_age = postings[p]
            lo, hi = offsets[u], offsets[u + 1]
            user_weight = 1.0 / np.sqrt(3.0 + hi - lo)
            for k in range(lo, hi):
                item, age, kind = profiles[k]
                if item == source or eligible_groups[item] != group:
                    continue
                gap = abs(source_age // 60 - age // 60)
                if gap > 96:
                    continue
                intent = (1.0, 1.65, 2.8)[kind]
                vote = user_weight * intent * visit_decay[gap] * recency_decay[min(source_age, age) // 60]
                covisit[item] = covisit.get(item, 0.0) + vote
                if 0 < source_age - age <= 360:
                    forward[item] = forward.get(item, 0.0) + vote * transition_decay[source_age - age]
        if not len(covisit):
            continue
        raw_ids = np.empty(len(covisit), np.int32)
        values = np.empty((len(covisit), 2), np.float32)
        scale = np.power(4.0 + starts[s + 1] - starts[s], 0.3)
        idx = 0
        for item, strength in covisit.items():
            norm = scale * np.power(4.0 + stats[item, 0] + stats[item, 1] + stats[item, 2], 0.25)
            raw_ids[idx] = item
            values[idx, 0] = strength / norm
            values[idx, 1] = forward.get(item, 0.0) / norm
            idx += 1
        order = np.argsort(-(values[:, 0] + 0.6 * values[:, 1]), kind='mergesort')
        for k in range(min(len(order), NEIGHBOR_LIMIT)):
            pos = order[k]
            ids[s, k] = raw_ids[pos]
            weights[s, k] = values[pos]
    return ids, weights


@njit(cache=True)
def add_candidate(slots, ids, signals, item, source):
    pos = slots[item] if item in slots else -1
    if pos < 0:
        pos = len(slots)
        slots[item] = pos
        ids[pos] = item
    signals[pos, 5] = int(signals[pos, 5]) | source
    return pos


@njit(cache=True)
def eligible(item, anchor, blocked):
    return item != anchor and item not in blocked


@njit(cache=True, parallel=True)
def candidate_features(events, starts, ends, cutoff, users, anchors, anchor_times,
                       relevance, relevance_starts, actual_ids, stats, eligible_groups,
                       anchor_groups, locations, groups_by_popularity, group_starts,
                       local_items, local_starts, local_index, group_rank,
                       seed_ids, seed_weights, neighbors, edge_weights):
    out_items = np.empty((len(users), CANDIDATE_LIMIT), np.int32)
    out_labels = np.empty((len(users), CANDIDATE_LIMIT), np.int32)
    features = np.empty((len(users), CANDIDATE_LIMIT, FEATURE_COUNT), np.float32)
    counts = np.zeros(len(users), np.int32)
    for q in prange(len(users)):
        u, anchor = users[q], anchors[q]
        if anchor < 0 or anchor_groups[anchor] < 0:
            continue
        group, anchor_loc = anchor_groups[anchor], locations[anchor]
        user_items = Dict.empty(types.int64, USER_SIGNAL)
        blocked = Dict.empty(types.int64, types.boolean)
        if u >= 0:
            for j in range(starts[u], ends[u]):
                row = events[j]
                item, kind, time = row['item'], row['kind'], row['time']
                if eligible_groups[item] != group:
                    continue
                views, favorites, _, favorite_time = (user_items[item] if item in user_items else (0, 0, NEVER, NEVER))
                if kind == 2:
                    blocked[item] = True
                if kind == 1:
                    favorite_time = time
                user_items[item] = (views + (kind == 0), favorites + (kind == 1), time, favorite_time)

        size = len(user_items) + 6 * NEIGHBOR_LIMIT + 72 + CANDIDATE_LIMIT
        slots = Dict.empty(types.int64, types.int64)
        pool = np.empty(size, np.int32)
        signals = np.zeros((size, 6), np.float32)
        for k in range(seed_ids.shape[1]):
            seed = seed_ids[q, k]
            if seed < 0:
                break
            weight = seed_weights[q, k]
            for i in range(NEIGHBOR_LIMIT):
                item = neighbors[seed, i]
                if item < 0:
                    break
                if not eligible(item, anchor, blocked):
                    continue
                covisit, forward = edge_weights[seed, i]
                if k == 0:
                    pos = add_candidate(slots, pool, signals, item, 1)
                    signals[pos, 0] = covisit
                    signals[pos, 3] = forward
                else:
                    pos = add_candidate(slots, pool, signals, item, 2)
                    signals[pos, 1] += weight * covisit
                    signals[pos, 2] = max(signals[pos, 2], weight * covisit)
                    signals[pos, 4] += weight * forward

        affinities = Dict.empty(types.int64, types.float64)
        for item, (_, favorites, last, _) in user_items.items():
            if eligible(item, anchor, blocked):
                add_candidate(slots, pool, signals, item, 4)
            loc = local_index[item]
            hours = (cutoff - last) / HOUR
            if item != anchor and loc >= 0 and hours <= 168:
                activity = np.exp2(-hours / 120.0) * (1.0 + 0.5 * min(favorites, 3) + 0.5 * (item in blocked))
                affinities[loc] = affinities.get(loc, 0.0) + activity
        preferred, strength = -1, 0.0
        for loc, affinity in affinities.items():
            if affinity > strength or (affinity == strength and loc < preferred):
                preferred, strength = loc, affinity
        anchor_bucket = local_index[anchor]
        for source_index in range(2):
            bucket = anchor_bucket if source_index == 0 else preferred
            flag = 8 if source_index == 0 else 32
            if bucket < 0 or (flag == 32 and bucket == anchor_bucket):
                continue
            begin, end = local_starts[bucket], local_starts[bucket + 1]
            for j in range(begin, min(begin + 36, end)):
                item = local_items[j]
                if eligible(item, anchor, blocked):
                    add_candidate(slots, pool, signals, item, flag)
        fallback = 0
        lo, hi = group_starts[group], group_starts[group + 1]
        for j in range(lo, hi):
            item = groups_by_popularity[j]
            if eligible(item, anchor, blocked):
                add_candidate(slots, pool, signals, item, 16)
                fallback += 1
                if fallback == CANDIDATE_LIMIT:
                    break

        scores = np.empty(len(slots), np.float32)
        for pos in range(len(slots)):
            item = pool[pos]
            views, favorites, last, _ = (user_items[item] if item in user_items else (0, 0, NEVER, NEVER))
            intent = 0.0
            if last != NEVER:
                age = (cutoff - last) / HOUR
                intent = np.exp2(-age / 60.0) * (1.2 + 0.48 * min(favorites, 3) + 0.16 * min(views, 5))
            same_location = anchor_loc != MISSING and locations[item] == anchor_loc
            same_preferred = preferred >= 0 and local_index[item] == preferred
            scores[pos] = (1.7 * np.log1p(40.0 * signals[pos, 0])
                           + 1.2 * np.log1p(37.0 * signals[pos, 1])
                           + 0.4 * np.log1p(40.0 * (signals[pos, 3] + signals[pos, 4]))
                           + 2.6 * intent + 0.30 * same_preferred + 0.55 * same_location
                           + 0.38 * stats[item, 5] + 0.6 / np.sqrt(1.0 + group_rank[item]))
        order = np.argsort(-scores, kind='mergesort')
        count = min(len(order), CANDIDATE_LIMIT)
        counts[q] = count
        labels = relevance[relevance_starts[q]:relevance_starts[q + 1]]
        for k in range(count):
            pos = order[k]
            item = pool[pos]
            views, favorites, last, favorite_time = (user_items[item] if item in user_items else (0, 0, NEVER, NEVER))
            last_age = -1.0 if last == NEVER else (cutoff - last) / HOUR
            since_anchor = -1000.0 if last == NEVER else (last - anchor_times[q]) / HOUR
            favorite_age = -1.0 if favorite_time == NEVER else (cutoff - favorite_time) / HOUR
            v, f, c, recent, item_age, popularity = stats[item]
            same_location = anchor_loc != MISSING and locations[item] == anchor_loc
            same_preferred = preferred >= 0 and local_index[item] == preferred
            source = int(signals[pos, 5])
            out_items[q, k] = actual_ids[item]
            out_labels[q, k] = item in labels
            feature = features[q, k]
            feature[0] = signals[pos, 0]
            feature[1] = signals[pos, 1]
            feature[2] = signals[pos, 2]
            feature[3] = views
            feature[4] = favorites
            feature[5] = last_age
            feature[6] = since_anchor
            feature[7] = same_location
            feature[8] = v
            feature[9] = f
            feature[10] = c
            feature[11] = recent
            feature[12] = item_age
            feature[13] = popularity
            feature[14] = group_rank[item]
            feature[15] = c / (6.0 + v)
            feature[16] = scores[pos]
            feature[17] = k
            feature[18] = (cutoff - anchor_times[q]) / HOUR
            feature[19] = group_starts[group + 1] - group_starts[group]
            feature[20] = bool(source & 8)
            feature[21] = stats[anchor, 5]
            feature[22] = signals[pos, 3]
            feature[23] = signals[pos, 4]
            feature[24] = same_preferred
            feature[25] = bool(source & 32)
            feature[26] = favorite_age
    return out_items, out_labels, features, counts
