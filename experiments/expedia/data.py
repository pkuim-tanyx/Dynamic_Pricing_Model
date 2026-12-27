"""Prepare complete Expedia searches and the frozen semi-synthetic market."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ['srch_id', 'date_time']
HOTEL_FIELDS = [
    'prop_starrating', 'prop_review_score', 'prop_brand_bool',
    'prop_location_score1', 'prop_location_score2', 'prop_log_historical_price',
    'promotion_flag',
]
CONSUMER_FIELDS = [
    'srch_booking_window', 'srch_adults_count', 'srch_children_count',
    'srch_saturday_night_bool',
]
BINARY_FIELDS = {'prop_brand_bool', 'promotion_flag', 'srch_saturday_night_bool'}
FEATURES = HOTEL_FIELDS + CONSUMER_FIELDS
FOLD_SEED = 20261228
SOURCE_COMMIT = '596e351f8ee72836b8e34fccd9ae15a16c76d1bb'
SOURCE_SHA256 = {
    'train': '1a4ebcb40a68802e451cd3bcc71e1974bf3c77d0a08f239e68375ee898ad176f',
    'test': 'de15f9c99332120f5253b523644aa28fbd56ac9323b04e617f3a6723c39a2531',
}
DEFAULT_SOURCE = Path('expedia-personalized-sort/chronological')


@dataclass
class ChoiceData:
    design: np.ndarray
    offsets: np.ndarray
    chosen: np.ndarray | None
    keys: pd.DataFrame
    clipped: dict

    @property
    def diagnostics(self):
        n_searches = len(self.keys)
        n_hotel_rows = len(self.design) - n_searches
        return {
            'clipped_counts': self.clipped,
            'clipped_rates': {
                name: count / (n_searches if name in CONSUMER_FIELDS else n_hotel_rows)
                for name, count in self.clipped.items()
            },
        }


@dataclass
class CleanSearches:
    """One search index and a separate, contiguous table of displayed hotels."""

    rows: pd.DataFrame
    searches: pd.DataFrame
    offsets: np.ndarray
    chosen: np.ndarray | None

    @property
    def keys(self):
        return self.searches[KEYS]

    @property
    def n_searches(self):
        return len(self.searches)

    def make_folds(self, seed=FOLD_SEED):
        order = np.random.default_rng(seed).permutation(self.n_searches)
        folds = np.empty(self.n_searches, dtype=np.int64)
        for fold, indices in enumerate(np.array_split(order, 5)):
            folds[indices] = fold
        return folds

    def select(self, indices):
        if indices is None:
            indices = np.arange(self.n_searches)
        else:
            indices = np.asarray(indices)
            if indices.dtype == bool:
                indices = np.flatnonzero(indices)
        starts = self.offsets[indices]
        sizes = self.offsets[indices + 1] - starts
        positions = np.arange(sizes.sum()) + np.repeat(starts - np.r_[0, sizes.cumsum()[:-1]], sizes)
        return self.searches.iloc[indices], self.rows.iloc[positions], sizes, indices


@dataclass
class Preprocessor:
    feature_names: list[str]
    imputation: dict
    minima: dict
    maxima: dict
    dropped: dict
    pmax: float
    design_rank: int
    minimum_singular_value: float
    singular_values: list[float]
    missing_rates: dict

    @property
    def d(self):
        return len(self.feature_names)

    @property
    def price_max(self):
        return self.pmax

    def to_dict(self):
        return {
            'feature_names': self.feature_names,
            'd': self.d,
            'parameter_count': self.d + 1,
            'imputation': self.imputation,
            'minima': self.minima,
            'maxima': self.maxima,
            'dropped': self.dropped,
            'pmax': self.pmax,
            'design_rank': self.design_rank,
            'minimum_singular_value': self.minimum_singular_value,
            'singular_values': self.singular_values,
            'missing_rates': self.missing_rates,
        }

    def scale(self, field, values):
        values = np.asarray(values, dtype=np.float64)
        values = np.where(np.isfinite(values), values, self.imputation[field])
        if field in BINARY_FIELDS:
            return values, np.zeros(values.shape, dtype=bool)
        values = (values - self.minima[field]) / (self.maxima[field] - self.minima[field])
        clipped = (values < 0) | (values > 1)
        return np.clip(values, 0, 1), clipped

    def transform(self, data, indices=None):
        searches, rows, sizes, indices = data.select(indices)
        offsets = np.r_[0, (sizes + 1).cumsum()]
        is_hotel = np.ones(offsets[-1], dtype=bool)
        is_hotel[offsets[:-1]] = False
        design = np.zeros((offsets[-1], self.d + 1))
        scale = np.sqrt(self.d)
        design[is_hotel, 0] = 1 / scale
        clipped = {}
        for col, name in enumerate(self.feature_names[1:], start=1):
            if name in CONSUMER_FIELDS:
                values, flags = self.scale(name, searches[name])
                values = np.repeat(values, sizes)
            else:
                values, flags = self.scale(name, rows[name])
            design[is_hotel, col] = values / scale
            clipped[name] = int(flags.sum())
        prices = rows['price_usd'].to_numpy() / self.pmax
        design[is_hotel, -1] = -prices
        clipped['price_above_training_maximum'] = int((prices > 1).sum())
        chosen = data.chosen[indices] if data.chosen is not None else None
        return ChoiceData(design, offsets, chosen, searches[KEYS].reset_index(drop=True), clipped)


@dataclass
class MarketData:
    hotel_features: np.ndarray
    consumer_features: np.ndarray
    consumer_probabilities: np.ndarray
    hotel_base_utilities: np.ndarray
    hotel_ids: np.ndarray
    hotel_table: pd.DataFrame
    consumer_table: pd.DataFrame
    K: int


def _file_hash(path):
    with path.open('rb') as handle:
        digest = sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _counts(frame, sizes, bookings=None):
    count = len(sizes)
    booked = None if bookings is None else int(bookings.gt(0).sum())
    not_booked = None if bookings is None else int(bookings.eq(0).sum())
    return {
        'searches': count,
        'hotel_rows': len(frame),
        'unique_hotels': int(frame['prop_id'].nunique()),
        'booked_searches': booked,
        'unbooked_searches': not_booked,
    }


def _quantiles(values):
    points = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1]
    return {str(q): float(v) for q, v in values.quantile(points).items()}


def _repeats(searches, rows, consumers=CONSUMER_FIELDS):
    hotel_sets = rows.groupby('group', sort=False)['prop_id'].agg(tuple).reindex(searches.index)
    signatures = searches[consumers].assign(hotels=hotel_sets)
    unique_counts = {
        'consumers': len(signatures[consumers].drop_duplicates()),
        'hotel_set': int(hotel_sets.nunique()),
        'consumers_and_hotel_set': len(signatures.drop_duplicates()),
    }
    return {
        kind: {
            'unique': n,
            'repeat_count': len(searches) - n,
            'repeat_share': (len(searches) - n) / len(searches),
        }
        for kind, n in unique_counts.items()
    }


def _read_file(path, labeled):
    raw = pd.read_csv(path, low_memory=False)
    columns = raw.columns.tolist()
    if 'search_id' in raw and 'srch_id' not in raw:
        raw = raw.rename(columns={'search_id': 'srch_id'})
    required = [*KEYS, 'site_id', 'srch_length_of_stay', 'prop_id', 'price_usd', *FEATURES]
    if labeled:
        required += ['booking_bool']
    missing_columns = set(required) - set(raw.columns)
    if missing_columns:
        raise ValueError(f'{path} is missing required columns: {sorted(missing_columns)}')
    audit = {
        'file': str(path),
        'sha256': _file_hash(path),
        'rows': len(raw),
        'columns': columns,
        'column_count': len(columns),
        'labeled': labeled,
        'raw_column_missing_rates': {k: float(v) for k, v in raw.isna().mean().items()},
    }
    optional = [name for name in ('random_bool', 'srch_destination_id', 'srch_room_count', 'position') if name in raw]
    frame = raw[required + optional].copy()
    frame['date_time'] = pd.to_datetime(frame['date_time'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
    for field in frame.columns.difference(['date_time']):
        frame[field] = pd.to_numeric(frame[field], errors='coerce').replace([np.inf, -np.inf], np.nan)
    audit['malformed_or_missing_key_rows'] = int(frame[KEYS].isna().any(axis=1).sum())
    if audit['malformed_or_missing_key_rows']:
        raise ValueError(f'{path} has malformed or missing search keys; recover source keys before calibration.')
    audit['time_range'] = [str(frame['date_time'].min()), str(frame['date_time'].max())]
    audit['timestamps_nondecreasing'] = bool(frame['date_time'].is_monotonic_increasing)
    audit['zero_encoded_value_note'] = (
        'Numerical zeros were retained. In particular zero star rating, review score and historical price '
        'are factual no-star, no-review and no-historical-trade markers in these fields; NULL is missing.'
    )
    for field in BINARY_FIELDS.intersection(frame):
        invalid = frame[field].notna() & ~frame[field].isin([0, 1])
        if invalid.any():
            raise ValueError(f'{path} has {invalid.sum()} invalid numeric values in {field}.')

    frame.sort_values(['date_time', 'srch_id', 'prop_id'], inplace=True, ignore_index=True)
    groups = frame.groupby(KEYS, sort=False)
    frame['group'] = groups.ngroup()
    groups = frame.groupby('group', sort=True)
    metadata = groups[KEYS + ['site_id', 'srch_length_of_stay', *CONSUMER_FIELDS]].first()
    sizes = groups.size()
    bookings = groups['booking_bool'].sum(min_count=1) if labeled else None
    common_fields = ['site_id', 'srch_length_of_stay', *CONSUMER_FIELDS]
    common_fields += [name for name in optional if name in {'srch_destination_id', 'srch_room_count', 'random_bool'}]
    inconsistent = groups[common_fields].nunique(dropna=True).gt(1)
    site_missing = groups['site_id'].count().ne(sizes)
    stays_missing = groups['srch_length_of_stay'].count().ne(sizes)
    site_eligible = metadata['site_id'].eq(5) & ~inconsistent['site_id'] & ~site_missing
    night_eligible = (
        site_eligible & metadata['srch_length_of_stay'].eq(1)
        & ~inconsistent['srch_length_of_stay'] & ~stays_missing
    )
    rejected = pd.DataFrame(index=metadata.index)
    rejected['conflicting_search_fields'] = inconsistent.drop(columns=['site_id', 'srch_length_of_stay']).any(axis=1)
    rejected['missing_hotel_id'] = groups['prop_id'].count().ne(sizes)
    rejected['duplicate_hotel_id'] = groups['prop_id'].nunique(dropna=False).ne(sizes)
    invalid_prices = frame['price_usd'].isna() | frame['price_usd'].le(0)
    rejected['invalid_price'] = invalid_prices.groupby(frame['group']).any()
    if labeled:
        bad_label = ~frame['booking_bool'].isin([0, 1])
        rejected['invalid_label'] = bad_label.groupby(frame['group']).any()
        rejected['multiple_bookings'] = bookings.gt(1)
    valid = night_eligible & ~rejected.any(axis=1)
    audit['screening'] = {}
    for name, keep in (
        ('all_searches', pd.Series(True, index=metadata.index)),
        ('site_5', site_eligible),
        ('site_5_one_night', night_eligible),
        ('validated', valid),
    ):
        selected_rows = frame.loc[keep[frame['group']].to_numpy()]
        audit['screening'][name] = _counts(selected_rows, sizes[keep], None if bookings is None else bookings[keep])
    audit['exclusions'] = {
        'site_conflict_before_filter': int(inconsistent['site_id'].sum()),
        'site_missing_before_filter': int(site_missing.sum()),
        'stay_conflict_among_site_5': int((site_eligible & inconsistent['srch_length_of_stay']).sum()),
        'stay_missing_among_site_5': int((site_eligible & stays_missing).sum()),
        'site_5_one_night_any_validation_failure': int((night_eligible & ~valid).sum()),
    }
    audit['exclusions'].update({name: int(rejected.loc[night_eligible, name].sum()) for name in rejected})
    if not valid.any():
        raise ValueError(f'{path} has no eligible site 5 one-night searches.')
    rows = frame.loc[valid[frame['group']].to_numpy()].copy().reset_index(drop=True)
    searches = metadata[valid].copy()
    eligible_sizes = sizes[valid].to_numpy()
    offsets = np.r_[0, eligible_sizes.cumsum()]
    if labeled:
        local_indices = np.arange(len(rows)) - np.repeat(offsets[:-1], eligible_sizes) + 1
        booked_rows = rows['booking_bool'].to_numpy() == 1
        chosen = np.zeros(len(searches), dtype=np.int64)
        chosen[np.repeat(np.arange(len(searches)), eligible_sizes)[booked_rows]] = local_indices[booked_rows]
    else:
        chosen = None

    audit['eligible_missing_rate_by_field'] = {
        **{k: float(v) for k, v in rows[HOTEL_FIELDS].isna().mean().items()},
        **{k: float(v) for k, v in searches[CONSUMER_FIELDS].isna().mean().items()},
    }
    audit['eligible_zero_counts_by_field'] = {
        **{k: int(v) for k, v in rows[HOTEL_FIELDS].eq(0).sum().items()},
        **{k: int(v) for k, v in searches[CONSUMER_FIELDS].eq(0).sum().items()},
    }
    audit['eligible_hotel_count_quantiles'] = _quantiles(sizes[valid])
    audit['eligible_different_prices_quantiles'] = _quantiles(rows.groupby('group')['price_usd'].nunique())
    audit['eligible_usd_price_quantiles'] = _quantiles(rows['price_usd'])
    audit['eligible_usd_price_min_rows'] = int(rows['price_usd'].eq(rows['price_usd'].min()).sum())
    audit['eligible_usd_price_max_rows'] = int(rows['price_usd'].eq(rows['price_usd'].max()).sum())
    audit['eligible_usd_price_max_examples'] = [
        [int(row.srch_id), str(row.date_time), int(row.prop_id), float(row.price_usd)]
        for row in rows.nlargest(5, 'price_usd').itertuples()
    ]
    audit['eligible_repeats'] = _repeats(searches, rows)
    audit['full_unique_srch_ids'] = int(metadata['srch_id'].nunique())
    audit['full_unique_search_keys'] = len(metadata)
    if 'random_bool' in frame:
        audit['sort_type_counts_by_search'] = {
            str(k): int(v) for k, v in groups['random_bool'].first().value_counts(dropna=False).items()
        }
        audit['eligible_sort_type_counts_by_search'] = {
            str(k): int(v)
            for k, v in rows.groupby('group')['random_bool'].first().value_counts(dropna=False).items()
        }
        audit['eligible_random_sort_only'] = bool(rows['random_bool'].eq(1).all())
    if chosen is not None:
        audit['eligible_booking_rate'] = float(np.mean(chosen != 0))
    return CleanSearches(rows, searches, offsets, chosen), metadata[KEYS], audit


def read_data(source_dir=DEFAULT_SOURCE):
    source_dir = Path(source_dir)
    train, train_keys, train_info = _read_file(source_dir / 'train.csv', labeled=True)
    test, test_keys, test_info = _read_file(source_dir / 'test.csv', labeled=False)
    train_cols = set(train_info['columns'])
    test_cols = set(test_info['columns'])
    matches_reference = {'train': train_info['sha256'], 'test': test_info['sha256']} == SOURCE_SHA256
    audit = {
        'source_commit': SOURCE_COMMIT if matches_reference else None,
        'upstream_status': (
            'The named branch provides processed chronological CSVs, and does not provide code '
            'or raw upstream files to reconstruct pre-CSV filtering. Sort and time properties are verified from both CSVs.'
        ),
        'train': train_info,
        'test': test_info,
        'comparison': {
            'shared_search_ids': len(set(train_keys['srch_id']) & set(test_keys['srch_id'])),
            'shared_search_keys': len(train_keys.merge(test_keys, on=KEYS)),
            'shared_eligible_hotels': len(set(train.rows['prop_id']) & set(test.rows['prop_id'])),
            'eligible_test_only_hotels': len(set(test.rows['prop_id']) - set(train.rows['prop_id'])),
            'columns_train_only': sorted(train_cols - test_cols),
            'columns_test_only': sorted(test_cols - train_cols),
            'time_ranges_overlap': bool(
                max(train_keys['date_time'].min(), test_keys['date_time'].min())
                <= min(train_keys['date_time'].max(), test_keys['date_time'].max())
            ),
        },
    }
    return train, test, audit


def _binary_mode(values):
    counts = values.value_counts()
    return float(counts.get(1, 0) > counts.get(0, 0))


def preprocess(data, indices=None):
    """Fit transforms and determine column rank using the supplied searches."""
    searches, rows, sizes, _ = data.select(indices)
    if not len(searches):
        raise ValueError('No searches provided for feature preprocessing.')
    imputation, minima, maxima, dropped, missing_rates = {}, {}, {}, {}, {}
    features = ['hotel_intercept']
    hotel_design = [np.ones(len(rows))]
    for field in FEATURES:
        consumer = field in CONSUMER_FIELDS
        values = searches[field] if consumer else rows[field]
        observed = values.dropna()
        missing_rates[field] = float(values.isna().mean())
        if missing_rates[field] > 0.30:
            dropped[field] = 'missing_rate_above_30_percent'
            continue
        if observed.nunique() <= 1:
            dropped[field] = 'no_variation_in_training_data'
            continue
        if field in BINARY_FIELDS:
            fill = _binary_mode(observed)
        elif consumer:
            ordinal = np.sort(observed.to_numpy())
            fill = float(ordinal[(len(ordinal) - 1) // 2])
        else:
            fill = float(observed.median())
        low = float(observed.min())
        high = float(observed.max())
        imputation[field], minima[field], maxima[field] = fill, low, high
        values = values.fillna(fill).to_numpy(dtype=np.float64)
        values = values if field in BINARY_FIELDS else (values - low) / (high - low)
        hotel_design.append(np.repeat(values, sizes) if consumer else values)
        features.append(field)

    pmax = float(rows['price_usd'].max())
    price_column = -rows['price_usd'].to_numpy() / pmax
    nonprice = np.column_stack(hotel_design)
    if np.linalg.matrix_rank(nonprice) < nonprice.shape[1]:
        keep = [0]
        for index, field in enumerate(features[1:], start=1):
            if np.linalg.matrix_rank(nonprice[:, keep + [index]]) > len(keep):
                keep.append(index)
            else:
                dropped[field] = 'collinear_with_earlier_nonprice_columns'
        nonprice = nonprice[:, keep]
        features = [features[index] for index in keep]
    fitted_design = np.column_stack([nonprice / np.sqrt(len(features)), price_column])
    # The all-zero outside-option rows do not change the nonzero singular values.
    singular = np.linalg.svd(fitted_design, compute_uv=False)
    tolerance = (len(rows) + len(searches)) * np.finfo(np.float64).eps * singular[0]
    rank = int((singular > tolerance).sum())
    if rank != len(features) + 1:
        raise ValueError('The negative price column is linearly dependent on the retained non-price features.')
    return Preprocessor(
        features, imputation, minima, maxima, dropped, pmax, rank,
        float(singular[-1]), singular.tolist(), missing_rates,
    )


def build_market(train, preprocessor, theta):
    """Fix catalog and empirical consumer frequencies using training searches."""
    hnames = [name for name in preprocessor.feature_names if name in HOTEL_FIELDS]
    cnames = [name for name in preprocessor.feature_names if name in CONSUMER_FIELDS]
    groups = train.rows.groupby('prop_id', sort=True)
    hotel_ids = groups.size().index.to_numpy()
    scaled_hotel = pd.DataFrame(index=hotel_ids)
    hotel_table = pd.DataFrame({'prop_id': hotel_ids})
    for field in hnames:
        if field in BINARY_FIELDS:
            counts = groups[field].count()
            ones = groups[field].sum()
            values = np.where(
                ones * 2 == counts,
                preprocessor.imputation[field],
                (ones * 2 > counts).astype(float),
            )
        else:
            values = groups[field].median().fillna(preprocessor.imputation[field]).to_numpy()
        scaled_hotel[field] = preprocessor.scale(field, values)[0]
        hotel_table[field] = values
        hotel_table[f'x_unit_{field}'] = scaled_hotel[field].to_numpy()
    hotel_features = scaled_hotel.to_numpy()
    theta = np.asarray(theta)
    if theta.shape != (preprocessor.d,):
        raise ValueError('Hotel utility requires one theta coefficient per non-price column.')
    base = (theta[0] + hotel_features @ theta[1:len(hnames) + 1]) / np.sqrt(preprocessor.d)
    hotel_table['base_utility'] = base

    consumers = train.searches[cnames].copy()
    consumers = consumers.fillna({k: preprocessor.imputation[k] for k in cnames})
    if cnames:
        consumer_table = consumers.groupby(cnames, sort=True).size().rename('count').reset_index()
    else:
        consumer_table = pd.DataFrame({'count': [len(consumers)]})
    probabilities = consumer_table['count'].to_numpy() / len(consumers)
    consumer_features = np.empty((len(consumer_table), len(cnames)))
    for col, field in enumerate(cnames):
        consumer_features[:, col] = preprocessor.scale(field, consumer_table[field])[0]
        consumer_table[f'x_unit_{field}'] = consumer_features[:, col]
    consumer_table['probability'] = probabilities
    k = min(len(hotel_ids), max(1, int(np.floor(np.median(np.diff(train.offsets)) + 0.5))))
    return MarketData(hotel_features, consumer_features, probabilities, base, hotel_ids, hotel_table, consumer_table, k)


def save_market(market, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    market.hotel_table.to_csv(directory / 'hotel_catalog.csv', index=False)
    market.consumer_table.to_csv(directory / 'consumer_types.csv', index=False)
    np.savez_compressed(
        directory / 'market.npz',
        hotel_features=market.hotel_features,
        consumer_features=market.consumer_features,
        consumer_probabilities=market.consumer_probabilities,
        hotel_base_utilities=market.hotel_base_utilities,
        hotel_ids=market.hotel_ids,
        K=market.K,
    )


def write_audit(audit, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'data_audit.json'
    path.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    train, test, audit = read_data(arguments.source)
    processing = preprocess(train)
    audit['full_training_preprocessor'] = processing.to_dict()
    audit['unlabeled_test_transformation'] = processing.transform(test).diagnostics
    audit['training_fold_sizes'] = np.bincount(train.make_folds()).tolist()
    print(write_audit(audit, arguments.output))


if __name__ == '__main__':
    main()
