import argparse
import csv
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

FEATURES = [
    'anchor_covisit', 'profile_covisit_sum', 'profile_covisit_max', 'user_views',
    'user_favorites', 'hours_since_interaction', 'interaction_hours_after_anchor',
    'same_location', 'decayed_item_views', 'decayed_item_favorites',
    'decayed_item_contacts', 'views_in_last_24h', 'hours_since_item_activity',
    'item_popularity', 'group_popularity_rank', 'smoothed_contact_rate',
    'retrieval_score', 'retrieval_rank', 'hours_since_anchor', 'group_size',
    'from_local_popularity', 'anchor_popularity', 'anchor_forward_transition',
    'profile_forward_transition', 'same_preferred_location', 'from_preferred_location',
    'hours_since_favorite',
]
RETRIEVAL_RANK = FEATURES.index('retrieval_rank')
ROW = np.dtype([('query', '<u4'), ('item', '<i4'), ('label', '<i4'),
                ('features', '<f4', len(FEATURES))])


def read_fold(work, name):
    path = work / (name + '.python.features')
    rows = np.memmap(path, dtype=ROW, mode='r') if path.stat().st_size else np.empty(0, ROW)
    totals = np.fromfile(str(path) + '.counts', '<u4')
    meta = json.loads(Path(str(path) + '.meta').read_text(encoding='utf-8'))
    return rows, totals, meta


def groups(query):
    if not len(query):
        return np.empty(0, dtype=np.int64)
    return np.diff(np.r_[0, np.flatnonzero(query[1:] != query[:-1]) + 1, len(query)])


def training_data(folds):
    matrices, labels, group_sizes = [], [], []
    for rows, totals, _ in folds:
        query, y = rows['query'], rows['label']
        hits = np.bincount(query, weights=y, minlength=len(totals))
        rank = rows['features'][:, RETRIEVAL_RANK]
        sample = ((rows['item'].astype(np.uint32) * np.uint32(2654435761)) >> 28) < 3
        keep = (hits[query] > 0) & ((y > 0) | (rank < 24) | sample)
        matrices.append(rows['features'][keep])
        labels.append(y[keep])
        group_sizes.append(groups(query[keep]))
    return np.concatenate(matrices), np.concatenate(labels), np.concatenate(group_sizes)


def train(folds, iterations):
    x, y, sizes = training_data(folds)
    data = lgb.Dataset(x, label=y, group=sizes, feature_name=FEATURES)
    params = dict(
        objective='lambdarank', metric='ndcg', ndcg_eval_at=[10],
        lambdarank_truncation_level=13, learning_rate=0.075, num_leaves=31,
        min_data_in_leaf=140, feature_fraction=0.90, max_bin=127,
        lambda_l2=2.0, verbosity=-1, deterministic=True, force_col_wise=True,
        seed=42, num_threads=8,
    )
    print(f'Training on {len(sizes):,} queries and {len(x):,} rows', flush=True)
    return lgb.train(params, data, num_boost_round=iterations)


def order_by_score(query, score):
    return np.lexsort((-score, query))


def blended_score(rows, model_score, weight):
    query = rows['query']
    order = order_by_score(query, model_score)
    model_rank = np.empty(len(rows), dtype=np.int16)
    model_rank[order] = positions_within_query(query[order])
    candidate_rank = rows['features'][:, RETRIEVAL_RANK]
    return -((1 - weight) * np.log1p(candidate_rank) + weight * np.log1p(model_rank))


def positions_within_query(query):
    index = np.arange(len(query))
    if not len(query):
        return index
    breaks = np.r_[True, query[1:] != query[:-1]]
    return index - np.maximum.accumulate(np.where(breaks, index, 0))


def metrics(rows, totals, score=None):
    query, y = rows['query'], rows['label']
    if score is not None:
        order = order_by_score(query, score)
        query, y = query[order], y[order]
    position = positions_within_query(query)
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = np.r_[0, discount.cumsum()][np.minimum(totals, 10)]
    top = position < 10
    dcg = np.bincount(query[top], weights=y[top] * discount[position[top]], minlength=len(totals))
    found = np.bincount(query, weights=y, minlength=len(totals))
    eligible = totals > 0
    if not eligible.any():
        raise ValueError('No queries with eligible relevance labels')
    return {
        'ndcg_at_10': float(np.mean(dcg[eligible] / ideal[eligible])),
        'recall_at_100': float(np.mean(found[eligible] / totals[eligible])),
        'queries': int(eligible.sum()),
        'relevant_items': int(totals.sum()),
        'retrieved_relevant_items': int(found.sum()),
    }


def predict(model, rows, iterations=None):
    return model.predict(np.ascontiguousarray(rows['features']), num_iteration=iterations, num_threads=8)


def reranking_score(rows, model, iterations, weight):
    if weight == 0:
        return None
    score = predict(model, rows, iterations)
    return blended_score(rows, score, weight) if weight < 1 else score


def select_ranker(folds, tune):
    rows, totals, _ = tune
    model = train(folds, 150)
    best = (0, 0.0, metrics(rows, totals))
    for iterations in (30, 60, 120, 150):
        prediction = predict(model, rows, iterations)
        for weight in (0.25, 0.5, 0.75, 1.0):
            score = blended_score(rows, prediction, weight) if weight < 1 else prediction
            result = metrics(rows, totals, score)
            print(f'Tune: trees={iterations}, weight={weight}, NDCG={result["ndcg_at_10"]:.6f}', flush=True)
            if result['ndcg_at_10'] > best[2]['ndcg_at_10']:
                best = (iterations, weight, result)
    return best


def validation_metrics(work, validation, score):
    rows, totals, meta = validation
    with np.load(work / 'valid1.popularity.npz') as baseline:
        if baseline['query_signature'].item() != meta.get('query_signature'):
            raise ValueError('Popularity and graph must use the same validation queries and labels')
        hits = baseline['hits']
    if hits.shape != (len(totals), 100):
        raise ValueError('Popularity baseline must contain up to 100 ranks for each validation query')
    popularity = np.empty(hits.size, dtype=[('query', '<u4'), ('label', '?')])
    popularity['query'] = np.repeat(np.arange(len(totals), dtype=np.uint32), hits.shape[1])
    popularity['label'] = hits.ravel()
    return {
        'popularity_baseline': metrics(popularity, totals),
        'candidate_order': metrics(rows, totals),
        'selected_ranking': metrics(rows, totals, score),
    }


def save_report(output, report):
    target = output / 'metrics.json'
    pending = target.with_suffix('.partial')
    pending.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    pending.replace(target)
    print(json.dumps(report, indent=2), flush=True)


def validation_ranker(work, report):
    iterations, weight = report['ranker_iterations'], report['ranker_weight']
    earlier = [read_fold(work, name) for name in ('train7', 'train3', 'tune2')]
    model = train(earlier, iterations) if weight else None
    return model, iterations, weight


def compare_catalog(work, output):
    report = json.loads((output / 'metrics.json').read_text(encoding='utf-8'))
    original, old_totals, old_meta = read_fold(work, 'valid1')
    rows, totals, meta = read_fold(work, 'valid1-catalog')
    if len(totals) != len(old_totals) or meta['original_validation_signature'] != old_meta['query_signature']:
        raise ValueError('Catalog and original evaluation use different validation cohorts')
    model, iterations, weight = validation_ranker(work, report)
    score = reranking_score(rows, model, iterations, weight)
    old_score = reranking_score(original, model, iterations, weight)
    cold = np.all(rows['features'][:, [8, 9, 10]] == 0, axis=1)
    result = {
        'validation_cutoff_days': report['validation_cutoff_days'],
        'full_catalog': metrics(rows, totals, score),
        'original_catalog_same_evaluated_queries': metrics(original, np.where(totals > 0, old_totals, 0), old_score),
        'ranker_iterations': iterations,
        'ranker_weight': weight,
        'catalog_metadata': meta,
        'queries_without_eligible_labels': int((totals == 0).sum()),
        'cold_candidate_rows': int(cold.sum()),
        'retrieved_relevant_items_without_history': int(rows['label'][cold].sum()),
    }
    target = output / 'metrics_full_catalog.json'
    pending = target.with_suffix('.partial')
    pending.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    pending.replace(target)
    print(json.dumps(result, indent=2), flush=True)


def compare(work, output):
    report = json.loads((output / 'metrics.json').read_text(encoding='utf-8'))
    validation = read_fold(work, 'valid1')
    model, iterations, weight = validation_ranker(work, report)
    score = reranking_score(validation[0], model, iterations, weight)
    report.update(validation_metrics(work, validation, score))
    report['validation_metadata'] = validation[2]
    save_report(output, report)


def fit(work, output):
    start = time.perf_counter()
    train_folds = [read_fold(work, name) for name in ('train7', 'train3')]
    tune = read_fold(work, 'tune2')
    validation = read_fold(work, 'valid1')
    valid_rows, _, meta = validation
    iterations, weight, tune_metrics = select_ranker(train_folds, tune)
    model = train([*train_folds, tune], iterations) if weight else None
    valid_score = reranking_score(valid_rows, model, iterations, weight)
    report = {
        'training_cutoff_days': [-7, -3],
        'tuning_cutoff_days': -2,
        'validation_cutoff_days': -1,
        'tuning': tune_metrics,
        **validation_metrics(work, validation, valid_score),
        'ranker_iterations': iterations,
        'ranker_weight': weight,
        'validation_metadata': meta,
        'training_fold_queries': [len(fold[1]) for fold in train_folds],
    }
    if weight:
        model = train([*train_folds, tune, validation], iterations)
        (output / 'ranker.txt').write_text(model.model_to_string(), encoding='utf-8')
    report['fit_seconds'] = round(time.perf_counter() - start, 2)
    save_report(output, report)


def write_csv(path, ids, predictions, subset=None):
    temp = path.with_suffix('.partial')
    lengths = np.zeros(len(ids) if subset is None else len(subset), dtype=np.int16)
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['request_id', 'item_ids'])
        for i, request in enumerate(ids if subset is None else subset):
            prediction = predictions[i] if subset is None else predictions[ids[request]]
            writer.writerow([request, prediction])
            lengths[i] = 0 if not prediction else prediction.count(' ') + 1
    temp.replace(path)
    print(path, 'rows:', len(lengths), 'lengths:', np.bincount(lengths).tolist(), flush=True)


def infer(work, data, output):
    start = time.perf_counter()
    rows, totals, _ = read_fold(work, 'test')
    requests = data / 'requests.parquet'
    extra = data / 'requests_extra.parquet'
    ids = pq.read_table(extra if extra.exists() else requests, columns=['request_id'])[0].to_pylist()
    if len(ids) != len(totals) or len(set(ids)) != len(ids):
        raise ValueError('Request identifiers do not match the candidate input')
    report = json.loads((output / 'metrics.json').read_text(encoding='utf-8'))
    weight = report['ranker_weight']
    model = None
    if weight:
        model = lgb.Booster(model_str=(output / 'ranker.txt').read_text(encoding='utf-8'))
    predictions = [''] * len(ids)
    start_row = 0
    while start_row < len(rows):
        end = min(start_row + 350000, len(rows))
        if end < len(rows):
            end = int(rows['query'].searchsorted(rows['query'][end], side='left'))
        chunk = rows[start_row:end]
        query = chunk['query']
        score = reranking_score(chunk, model, report['ranker_iterations'], weight)
        order = order_by_score(query, score) if score is not None else np.arange(len(chunk))
        query, ranked = query[order], chunk['item'][order]
        breaks = np.r_[0, np.flatnonzero(query[1:] != query[:-1]) + 1, len(chunk)]
        for a, b in zip(breaks[:-1], breaks[1:]):
            predictions[query[a]] = ' '.join(map(str, ranked[a:min(b, a + 10)]))
        start_row = end
    if extra.exists():
        write_csv(output / 'answer_extra.csv', ids, predictions)
        request_index = {value: i for i, value in enumerate(ids)}
        main_ids = pq.read_table(requests, columns=['request_id'])[0].to_pylist()
        write_csv(output / 'answer.csv', request_index, predictions, main_ids)
    else:
        write_csv(output / 'answer.csv', ids, predictions)
    print(f'Scoring and CSV output: {time.perf_counter() - start:.2f} seconds', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['fit', 'compare', 'compare-catalog', 'infer'])
    parser.add_argument('--data', type=Path, default=Path('.'))
    parser.add_argument('--work', type=Path, default=Path('.work'))
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.stage == 'fit':
        fit(args.work, args.output)
    elif args.stage == 'compare':
        compare(args.work, args.output)
    elif args.stage == 'compare-catalog':
        compare_catalog(args.work, args.output)
    else:
        infer(args.work, args.data, args.output)


if __name__ == '__main__':
    main()
