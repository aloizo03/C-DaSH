"""C-DaSh: Chunked Data Shapley.

Implementation of "Chunked Data Shapley: A Scalable Dataset Quality Assessment for Machine Learning"
(A. Loizou and D. Tsoumakos, CIKM 2025, https://doi.org/10.1145/3746252.3761305), together with the baselines
used in the paper (TMC-Shapley, G-Shapley) and exact / Monte-Carlo Data Shapley computed over chunks.
"""
import argparse
import glob
import itertools
import math
import os
import random
import warnings
from datetime import datetime

import pickle as pkl
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import KDTree
from sklearn.utils import shuffle
from tqdm import tqdm

from model import infer_num_classes
from utils import concat_parts, get_metric, is_lower_better, to_numpy
from utils_dataShapley import TORCH_MODEL_TYPES, calculate_error, create_model, scale_to_grid

warnings.filterwarnings('ignore', category=UserWarning)


def _take(arr, idx):
    """Row selection that works for DataFrames and numpy arrays."""
    if isinstance(arr, (pd.DataFrame, pd.Series)):
        return arr.iloc[idx]
    return arr[idx]


def _name(path):
    return os.path.splitext(os.path.basename(path))[0].upper()


def _read_image(path):
    import cv2
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'Could not read image {path}')
    return img


class Data_Shapley_Dataset:

    def __init__(self, datasets_path, outpath, metric='Accuracy', problem='classification', model_type='MLP_Class',
                 C=1, hidden_layers=[32, 32], num_of_classes=None, class_label='class', seed=None):
        self.datasets_path = datasets_path
        self.outpath = outpath
        self.metric = metric
        self.problem = problem
        self.model_type = model_type
        self.C = C
        self.class_label = class_label
        self.num_of_classes = num_of_classes
        self.hidden_layers = 0 if model_type == 'logistic' else hidden_layers
        self.model = None
        self.values_ds_c_Dash_run = None
        self.values_ds_tmc_run = None
        self.values_g_shapley_run = None
        self.loo_values = None
        self.mc_ds = None
        self.vanilia_ds = None
        self.datasets_filenames = {}
        self.label_to_idx = {}
        self.idx_to_label = {}
        if outpath:
            os.makedirs(outpath, exist_ok=True)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

    def _is_torch(self):
        return self.model_type in TORCH_MODEL_TYPES

    def _gain(self, perf_with, perf_without):
        """Improvement brought by adding data (positive = the data helps), for both score and error metrics."""
        if is_lower_better(self.metric):
            return perf_without - perf_with
        return perf_with - perf_without

    def _is_better(self, a, b):
        return a < b if is_lower_better(self.metric) else a > b

    def _meets_threshold(self, value, th):
        return value <= th if is_lower_better(self.metric) else value >= th

    def _new_model(self, lr=0.001, use_img=False, use_NN=True, max_epochs=1, batch_size=1, val_frac=0.1):
        return create_model(model_type=self.model_type, problem=self.problem, max_epochs=max_epochs,
                            batch_size=batch_size, lr=lr, val_frac=val_frac, hidden_layer_size=self.hidden_layers,
                            use_img=use_img, use_NN=use_NN, num_classes=self.num_of_classes)

    def _label_columns(self, df, class_label=None):
        class_label = class_label or self.class_label
        if class_label in df.columns:
            return [class_label]
        cols = [c for c in df.columns if str(c).startswith(class_label)]
        if not cols:
            raise KeyError(f'No label column starting with {class_label!r} in {list(df.columns)}')
        return cols

    def _set_num_classes(self, y_all):
        if self.problem == 'classification' and self.num_of_classes is None:
            self.num_of_classes = infer_num_classes(y_all)

    def _csv_files(self):
        if not os.path.isdir(self.datasets_path):
            raise FileNotFoundError(f'Directory {self.datasets_path} does not exist')
        files = sorted(glob.glob(os.path.join(self.datasets_path, '*.csv')))
        if not files:
            raise FileNotFoundError(f'No .csv files in {self.datasets_path}')
        return files

    @staticmethod
    def _split_train_val(data_dict, val_frac=0.1, seed=None):
        """Hold out a fixed ``val_frac`` of every chunk. The union of the held-out parts is the validation set
        on which the performance metric M is measured, so all utilities of a run are comparable."""
        rng = np.random.RandomState(seed)
        train, val_X, val_y = {}, [], []
        for key, data_ in data_dict.items():
            m = len(data_['X'])
            n_val = min(int(round(m * val_frac)), m - 1) if m > 1 else 0
            perm = rng.permutation(m)
            val_idx, train_idx = perm[:n_val], perm[n_val:]
            train[key] = {'X': _take(data_['X'], train_idx), 'Y': _take(data_['Y'], train_idx)}
            if n_val > 0:
                val_X.append(_take(data_['X'], val_idx))
                val_y.append(_take(data_['Y'], val_idx))
        if not val_X:   # val_frac == 0 or tiny chunks: evaluate on the training data itself
            val_X = [d['X'] for d in data_dict.values()]
            val_y = [d['Y'] for d in data_dict.values()]
        return train, concat_parts(val_X), concat_parts(val_y)

    @staticmethod
    def _union(train, keys, ids):
        X = concat_parts([train[keys[i]]['X'] for i in sorted(ids)])
        y = concat_parts([train[keys[i]]['Y'] for i in sorted(ids)])
        return X, y

    def _empty_score(self, y_train, y_val):
        """Performance of the model trained on the empty set: majority class (classification) / mean (regression)."""
        y_train = to_numpy(y_train).ravel()
        y_val = to_numpy(y_val).ravel()
        if self.problem == 'classification':
            values, counts = np.unique(y_train, return_counts=True)
            pred = np.full(len(y_val), values[np.argmax(counts)])
        else:
            pred = np.full(len(y_val), float(np.mean(y_train.astype(np.float64))))
        return get_metric(metric=self.metric, y_pred=pred, y=y_val)

    def read_data(self, class_label=None):
        """Read a directory where every .csv file is one chunk."""
        datasets_train_df = {}
        for file_ in self._csv_files():
            df = pd.read_csv(file_, index_col=False).fillna(-99)
            label_cols = self._label_columns(df, class_label)
            name = _name(file_)
            datasets_train_df[name] = {'X': df.drop(columns=label_cols), 'Y': df[label_cols]}
            self.datasets_filenames[name] = file_
        self._set_num_classes(pd.concat([d['Y'] for d in datasets_train_df.values()], axis=0))
        return datasets_train_df

    def read_img_data(self, class_label=None):
        """Read a directory where every .csv file is one chunk of images (columns ``file_path`` and the label)."""
        datasets_train_dict = {}
        for file_ in self._csv_files():
            df = pd.read_csv(file_, index_col=False)
            label_cols = self._label_columns(df, class_label)
            name = _name(file_)
            datasets_train_dict[name] = {'X': np.asarray([_read_image(p) for p in df['file_path']]),
                                         'Y': df[label_cols]}
            self.datasets_filenames[name] = file_
        self._set_num_classes(pd.concat([d['Y'] for d in datasets_train_dict.values()], axis=0))
        return datasets_train_dict

    def prepare_chunks(self, df_dict, class_label=None, use_img=False):
        out_dict = {}
        for data_name, df in df_dict.items():
            label_cols = self._label_columns(df, class_label)
            if use_img:
                X = np.asarray([_read_image(p) for p in df['file_path']])
            else:
                X = df.drop(columns=label_cols)
            out_dict[_name(data_name)] = {'X': X, 'Y': df[label_cols]}
        return out_dict

    def save_data_chunks(self, file_dict, filename):
        out_path_dir = os.path.join(self.outpath, filename)
        self.datasets_path = out_path_dir
        os.makedirs(out_path_dir, exist_ok=True)
        for file_name, df_ in file_dict.items():
            path = os.path.join(out_path_dir, file_name)
            df_.to_csv(path, index=False)
            self.datasets_filenames[_name(file_name)] = path

    def convert_data_with_pca(self, data, k_dim=3):
        data = np.asarray(data, dtype=np.float64)
        k_dim = min(k_dim, data.shape[0], data.shape[1])
        return PCA(n_components=k_dim).fit_transform(data)

    def convert_img_data_to_vectors(self, data):
        """ViT (google/vit-base-patch16-224) pooled embeddings. ``data`` is a dict keyed by image paths or the
        name of a chunk .csv file (inside ``datasets_path``) with a ``file_path`` column."""
        from transformers import pipeline
        pipe = pipeline(task='image-feature-extraction', model='google/vit-base-patch16-224',
                        device=0 if torch.cuda.is_available() else -1)
        if isinstance(data, dict):
            filenames = list(data.keys())
        elif isinstance(data, str):
            df = pd.read_csv(os.path.join(self.datasets_path, data))
            filenames = df['file_path'].tolist()
        else:
            raise TypeError('data must be a dict keyed by image paths or a chunk file name')
        outputs = pipe(filenames, pool=True)
        return {path: np.asarray(embd, dtype=np.float64).reshape(-1) for embd, path in zip(outputs, filenames)}

    def split_by_cluster(self, chunk_size, data_tuples_embds):
        """KMeans into ceil(N/l) clusters; clusters larger than l are re-clustered; singleton chunks are merged
        into the closest chunk (by centroid) that still has room."""
        num_of_clusters = max(1, int(np.ceil(data_tuples_embds.shape[0] / chunk_size)))
        initial_labels = KMeans(n_clusters=num_of_clusters, random_state=42, n_init=10).fit_predict(data_tuples_embds)
        chunks = {}
        cluster_id = 0
        for label in np.unique(initial_labels):
            indices = np.where(initial_labels == label)[0]
            if len(indices) <= chunk_size:
                chunks[cluster_id] = indices
                cluster_id += 1
                continue
            num_of_subclusters = max(2, int(np.ceil(len(indices) / chunk_size)))
            sub_labels = KMeans(n_clusters=num_of_subclusters, random_state=int(label),
                                n_init=10).fit_predict(data_tuples_embds[indices])
            for sub_label in np.unique(sub_labels):
                chunks[cluster_id] = indices[sub_labels == sub_label]
                cluster_id += 1

        for singleton_cid in [cid for cid, idxs in chunks.items() if len(idxs) == 1]:
            # A singleton may already have received another singleton: then it is no longer a singleton.
            if singleton_cid not in chunks or len(chunks[singleton_cid]) != 1:
                continue
            singleton_idx = chunks[singleton_cid][0]
            singleton_vec = data_tuples_embds[singleton_idx].reshape(1, -1)
            candidates = [cid for cid in chunks if cid != singleton_cid]
            if not candidates:
                break
            centroids = np.array([data_tuples_embds[chunks[cid]].mean(axis=0) for cid in candidates])
            for order in np.argsort(np.linalg.norm(centroids - singleton_vec, axis=1)):
                target_cid = candidates[order]
                if len(chunks[target_cid]) < chunk_size:
                    chunks[target_cid] = np.append(chunks[target_cid], singleton_idx)
                    del chunks[singleton_cid]
                    break
        return {new_id: idxs for new_id, idxs in enumerate(chunks.values())}

    def split_by_tree(self, chunk_size, data_tuples_embds):
        """Greedy KD-tree chunking: each unassigned tuple takes its l nearest unassigned neighbours."""
        chunks_idx = {}
        remaining = list(range(data_tuples_embds.shape[0]))
        assigned = np.zeros(data_tuples_embds.shape[0], dtype=bool)
        chunk_id = 0
        for i in range(data_tuples_embds.shape[0]):
            if assigned[i]:
                continue
            if len(remaining) <= chunk_size:
                chunks_idx[chunk_id] = list(remaining)
                return chunks_idx
            tree = KDTree(data_tuples_embds[remaining], leaf_size=6)
            _, positions = tree.query(data_tuples_embds[i].reshape(1, -1), k=chunk_size)
            members = [remaining[p] for p in positions[0]]
            chunks_idx[chunk_id] = members
            assigned[members] = True
            member_set = set(members)
            remaining = [j for j in remaining if j not in member_set]
            chunk_id += 1
        return chunks_idx

    def update_img_fullpath(self, df):
        head_path = os.path.dirname(self.datasets_path)
        df['file_path'] = [os.path.normpath(os.path.join(head_path, p)) for p in df['file_path']]
        return df

    def calculate_num_of_classes(self, df, class_label=None):
        self.num_of_classes = infer_num_classes(df[self._label_columns(df, class_label)])

    def labels_to_idx(self, df, class_label=None):
        label_col = self._label_columns(df, class_label)[0]
        class_unique = df[label_col].drop_duplicates().tolist()
        self.label_to_idx = {label: i for i, label in enumerate(class_unique)}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}
        self.num_of_classes = len(class_unique)

    def _chunk_dataframe(self, df, chunk_size, split_by, embeddings=None):
        """Return (list of chunk DataFrames, list of per-chunk embeddings or None)."""
        split_by = split_by.lower()
        if split_by == 'random':
            num_chunks = max(1, int(np.ceil(len(df) / chunk_size)))
            df = shuffle(df)
            return [df.iloc[idx] for idx in np.array_split(np.arange(len(df)), num_chunks)], None
        if split_by in ('date', 'month'):
            dates = pd.to_datetime(df['Date'], utc=False, errors='coerce')
            keys = dates.dt.date if split_by == 'date' else dates.dt.to_period('M')
            return [group.drop(columns=['Date']) for _, group in df.groupby(keys)], None
        if split_by in ('tree', 'cluster'):
            if embeddings is None:
                embeddings = np.asarray(df, dtype=np.float64)
                if split_by == 'tree':
                    embeddings = self.convert_data_with_pca(data=embeddings)
            splitter = self.split_by_tree if split_by == 'tree' else self.split_by_cluster
            chunk_idxs = splitter(chunk_size=chunk_size, data_tuples_embds=embeddings)
            return ([df.iloc[list(idxs)] for idxs in chunk_idxs.values()],
                    [embeddings[list(idxs)] for idxs in chunk_idxs.values()])
        raise ValueError(f"Unknown split_by {split_by!r}: use 'random', 'cluster', 'tree', 'date' or 'month'")

    def split_data(self, chunk_size, split_by='random', save_it=False, use_img=False, convert_labels=False):
        """Split the data into chunks of (at most) ``chunk_size`` tuples.

        * tabular: ``datasets_path`` is a directory of .csv files, each one is split separately;
        * images: ``datasets_path`` is a .csv file with a ``file_path`` column (relative to the .csv folder).
        Returns ({dataset_name: {chunk_file_name: DataFrame}}, per-chunk embeddings or None).
        """
        if not os.path.exists(self.datasets_path):
            raise FileNotFoundError(f'{self.datasets_path} does not exist')
        out_dict = {}
        X_embds_ret = None
        if use_img:
            df_info = self.update_img_fullpath(df=pd.read_csv(self.datasets_path, index_col=False))
            label_col = self._label_columns(df_info)[0]
            if convert_labels:
                self.labels_to_idx(df=df_info)
                df_info[label_col] = df_info[label_col].map(self.label_to_idx)
            self.calculate_num_of_classes(df=df_info)
            embeddings = None
            if split_by.lower() in ('tree', 'cluster'):
                vectors = self.convert_img_data_to_vectors(data={p: None for p in df_info['file_path']})
                embeddings = np.asarray([vectors[p] for p in df_info['file_path']], dtype=np.float64)
            df_chunks, X_embds_ret = self._chunk_dataframe(df_info, chunk_size, split_by, embeddings)
            datasets = {_name(self.datasets_path): df_chunks}
        else:
            datasets = {}
            for file in self._csv_files():
                df_file = pd.read_csv(file, index_col=False).fillna(-99)
                label_col = self._label_columns(df_file)[0]
                if convert_labels:
                    self.labels_to_idx(df=df_file)
                    df_file[label_col] = df_file[label_col].map(self.label_to_idx)
                self.calculate_num_of_classes(df=df_file)
                df_chunks, X_embds_ret = self._chunk_dataframe(df_file, chunk_size, split_by)
                datasets[_name(file)] = df_chunks

        for file_name, df_chunks in datasets.items():
            file_dict = {f'{file_name}_{i}.csv': df_ for i, df_ in enumerate(df_chunks)}
            if save_it:
                self.save_data_chunks(file_dict=file_dict, filename=f'{file_name}_{chunk_size}')
            out_dict[file_name] = file_dict
        return out_dict, X_embds_ret

    def read_data_split_chunk(self, chunk_size, save_it=False):
        """Split a single .csv file into consecutive chunks of ``chunk_size`` rows."""
        if not os.path.isfile(self.datasets_path):
            raise FileNotFoundError(f'{self.datasets_path} does not exist')
        filename = _name(self.datasets_path)
        df = pd.read_csv(self.datasets_path)
        dict_df = {f'{filename}_{c}.csv': df.iloc[i:i + chunk_size]
                   for c, i in enumerate(range(0, df.shape[0], chunk_size))}
        if save_it:
            self.save_data_chunks(file_dict=dict_df, filename=f'{filename}_{chunk_size}')
        return dict_df

    _VALUE_ATTRS = {'C_DaSh': 'values_ds_c_Dash_run', 'TMC': 'values_ds_tmc_run', 'G_Shapley': 'values_g_shapley_run',
                    'MC': 'mc_ds', 'Vanilla': 'vanilia_ds', 'LOO': 'loo_values'}

    def save_output(self, method_name='C_DaSh'):
        attr = self._VALUE_ATTRS[method_name]
        with open(os.path.join(self.outpath, f'{method_name}.pickle'), 'wb') as handle:
            pkl.dump(getattr(self, attr), handle, protocol=pkl.HIGHEST_PROTOCOL)

    def load_values(self, filepath, method_name='C_DaSh'):
        with open(filepath, 'rb') as handle:
            values = pkl.load(handle)
        setattr(self, self._VALUE_ATTRS[method_name], values)
        return values

    def get_score(self, X, y, use_img=False, use_NN=False, lr=0.0001, max_epochs=1, batch_size=1, val_frac=0.1,
                  X_eval=None, y_eval=None):
        """Train a fresh model on (X, y) and return the metric on (X_eval, y_eval) (default: on (X, y))."""
        if X_eval is None:
            X_eval, y_eval = X, y
        y_np = to_numpy(y).ravel()
        use_torch = self._is_torch() and (use_NN or use_img)
        if not use_torch and self.problem == 'classification' and len(np.unique(y_np)) == 1:
            # scikit-learn classifiers cannot be fitted on a single class: predict that class
            return get_metric(metric=self.metric, y_pred=np.full(len(X_eval), y_np[0]), y=y_eval)
        self.model = create_model(model_type=self.model_type, problem=self.problem, max_epochs=max_epochs,
                                  batch_size=batch_size, lr=lr, val_frac=val_frac,
                                  hidden_layer_size=self.hidden_layers, use_img=use_img, use_NN=use_torch,
                                  num_classes=self.num_of_classes)
        if use_torch:
            self.model.fit(X, y, use_val=False, epochs=max_epochs, batch_size=batch_size, metric=self.metric)
            y_pred = self.model.predict_labels(X_eval)
        else:
            self.model.fit(to_numpy(X), y_np)
            y_pred = self.model.predict(to_numpy(X_eval))
        return get_metric(metric=self.metric, y_pred=y_pred, y=y_eval)

    def _fit_utility(self, X, y, X_val, y_val, use_img=False, lr=0.001):
        return self.get_score(X=X, y=y, use_img=use_img, use_NN=False, lr=lr, max_epochs=100, batch_size=32,
                              X_eval=X_val, y_eval=y_val)

    # exact / Monte-Carlo Data Shapley
    def _utility_fn(self, train, keys, val_X, val_y, empty_score):
        cache = {}

        def utility(ids):
            ids = frozenset(ids)
            if not ids:
                return empty_score
            if ids not in cache:
                X, y = self._union(train, keys, ids)
                cache[ids] = self._fit_utility(X, y, val_X, val_y)
            return cache[ids]
        return utility

    def vanilla_Data_Shapley(self, val_frac=0.1):
        """Exact Data Shapley over chunks (Eq. 1): sum over Z of |Z|!(n-|Z|-1)!/n! * (M(Z+{i}) - M(Z)).
        Exponential in the number of chunks: only for small n."""
        data_dict = self.read_data()
        keys = list(data_dict.keys())
        n = len(keys)
        if n > 15:
            print(f'Warning: exact Data Shapley over {n} chunks needs {2 ** n} model trainings')
        train, val_X, val_y = self._split_train_val(data_dict, val_frac)
        utility = self._utility_fn(train, keys, val_X, val_y,
                                   self._empty_score(concat_parts([d['Y'] for d in train.values()]), val_y))
        start_time = datetime.now()
        shapley_values = np.zeros(n)
        for i in tqdm(range(n)):
            others = [j for j in range(n) if j != i]
            for size in range(n):
                weight = 1.0 / (n * math.comb(n - 1, size))
                for subset in itertools.combinations(others, size):
                    shapley_values[i] += weight * self._gain(utility(set(subset) | {i}), utility(subset))
        self.vanilia_ds = {key: shapley_values[i] for i, key in enumerate(keys)}
        print('Duration: {}'.format(datetime.now() - start_time))
        return self.vanilia_ds

    def itter_Data_Shapley(self, X, y, X_with_i, y_with_i, n, subset):
        """Weighted marginal contribution of one chunk to ``subset`` with the C-DaSh weight C/(n|Z|) (Eq. 2)."""
        perf_without_i = self.get_score(X=X, y=y)
        perf_with_i = self.get_score(X=X_with_i, y=y_with_i)
        return self.C / (n * max(len(subset), 1)) * self._gain(perf_with_i, perf_without_i)

    def monte_carlo_Data_Shap(self, MC_samples=100, val_frac=0.1):
        """Monte-Carlo Data Shapley over chunks: |Z| ~ U{0..n-1}, Z ~ U(subsets of that size); this samples Z
        with exactly the Shapley weights, so the mean marginal contribution is an unbiased estimate of Eq. 1."""
        data_dict = self.read_data()
        keys = list(data_dict.keys())
        n = len(keys)
        train, val_X, val_y = self._split_train_val(data_dict, val_frac)
        utility = self._utility_fn(train, keys, val_X, val_y,
                                   self._empty_score(concat_parts([d['Y'] for d in train.values()]), val_y))
        start_time = datetime.now()
        shapley_values = np.zeros(n)
        for i in tqdm(range(n)):
            others = [j for j in range(n) if j != i]
            contributions = []
            for _ in range(MC_samples):
                subset = set(random.sample(others, random.randint(0, n - 1)))
                contributions.append(self._gain(utility(subset | {i}), utility(subset)))
            shapley_values[i] = np.mean(contributions)
        self.mc_ds = {key: shapley_values[i] for i, key in enumerate(keys)}
        print('Duration: {}'.format(datetime.now() - start_time))
        return self.mc_ds

    # C-DaSh
    def execute_per_dataset(self, split_data=False, chunk_size=200, k=50, split_by='random', use_hilbert_kernel=False,
                            method_name='C-DaSh', err=0.9, th=0.5, smart_selection=True, show_subsets=False,
                            use_img=False, use_perm=True, ret_embeds=False, convert_label=False, lr=0.001,
                            val_frac=0.1, max_iter=50):
        """Run C-DaSh on every dataset. With ``split_data`` the data are first split into chunks of
        ``chunk_size`` tuples using ``split_by``; otherwise ``datasets_path`` already holds one .csv per chunk."""
        kwargs = dict(err=err, total_subset=k, use_gradient=True, lr=lr, th=th, smart_selection=smart_selection,
                      val_frac=val_frac, show_subsets=show_subsets, use_img=use_img,
                      use_hilbert_kernel=use_hilbert_kernel, use_perm=use_perm, max_iter=max_iter)
        selected_subsets = []
        if split_data:
            data, X_embed = self.split_data(chunk_size=chunk_size, split_by=split_by, save_it=True, use_img=use_img,
                                            convert_labels=convert_label)
            out_avg, out_shapley_values = {}, {}
            for file_name, df_dict in data.items():
                df_dict_prepared = self.prepare_chunks(df_dict=df_dict, use_img=use_img)
                result = self.chunked_Data_Shapley(data_dict=df_dict_prepared, df_dict=df_dict, X_embeds=X_embed,
                                                   **kwargs)
                if show_subsets:
                    result, subsets_ = result
                    selected_subsets += subsets_
                out_avg[file_name] = np.mean(list(result.values()))
                out_shapley_values[file_name] = result
            if show_subsets:
                print('Selected subsets :', selected_subsets)
            if ret_embeds:
                return out_shapley_values, out_avg, X_embed
            return out_shapley_values, out_avg

        print('Start C-DaSh run on a dataset already divided in chunks')
        data_dict = self.read_img_data() if use_img else self.read_data()
        result = self.chunked_Data_Shapley(data_dict=data_dict, X_embeds=None, **kwargs)
        if show_subsets:
            result, selected_subsets = result
            print('Selected subsets :', selected_subsets)
        dataset_avg = np.mean(list(result.values()))
        if ret_embeds:
            return result, dataset_avg, None
        return result, dataset_avg

    def _order_by_hilbert(self, data_dict, df_dict, use_img, X_embeds, hilbert_bits=10, dim=2):
        """Sort chunks along a Hilbert curve over their mean embedding (PCA to ``dim`` dimensions, fitted on all
        the data so that every chunk is projected on the same basis)."""
        from hilbertcurve.hilbertcurve import HilbertCurve
        names = list(data_dict.keys())
        if use_img:
            if X_embeds is None:
                X_embeds = []
                for filename in df_dict.keys():
                    embeds = self.convert_img_data_to_vectors(data=filename)
                    X_embeds.append(np.asarray(list(embeds.values())))
            chunk_vectors = [np.asarray(arr, dtype=np.float64) for arr in X_embeds]
        else:
            chunk_vectors = [np.asarray(pd.concat([d['X'], d['Y']], axis=1), dtype=np.float64)
                             for d in data_dict.values()]
        all_rows = np.concatenate(chunk_vectors, axis=0)
        dim = min(dim, all_rows.shape[0], all_rows.shape[1])
        pca = PCA(n_components=dim).fit(all_rows)
        means = np.vstack([pca.transform(arr).mean(axis=0) for arr in chunk_vectors])
        scaled_positions = scale_to_grid(means, hilbert_bits)
        if dim == 1:
            hilbert_indices = scaled_positions[:, 0]
        else:
            curve = HilbertCurve(hilbert_bits, dim)
            hilbert_indices = [curve.distance_from_point(coord.tolist()) for coord in scaled_positions]
        order = np.argsort(hilbert_indices, kind='stable')
        return {names[i]: data_dict[names[i]] for i in order}

    def _order_by_sampling_rate(self, data_dict, use_img, lr, val_frac, SR):
        """Sort chunks by the score of a model trained on a random ``SR`` fraction of each chunk (best first)."""
        scores = {}
        for key, values in data_dict.items():
            m = values['X'].shape[0]
            idx = random.sample(range(m), max(1, int(np.ceil(m * SR))))
            scores[key] = self.get_score(X=_take(values['X'], idx), y=_take(values['Y'], idx), use_img=use_img,
                                         use_NN=True, lr=lr, max_epochs=100, batch_size=1, val_frac=val_frac)
        ordered = sorted(scores, key=lambda key: scores[key], reverse=not is_lower_better(self.metric))
        return {key: data_dict[key] for key in ordered}

    def _sample_subset(self, j, n, counts, cap):
        """Random non-empty subset for position j, drawn from the first j+2 chunks of the (permuted) order;
        chunks already used ``cap`` times are excluded (Algorithm 2, 25% rule)."""
        prefix = range(min(j + 2, n))
        if cap is None:
            candidates = list(prefix)
        else:
            candidates = [c for c in prefix if counts[c] < cap] or [c for c in range(n) if counts[c] < cap] \
                         or list(range(n))
        return set(random.sample(candidates, random.randint(1, len(candidates))))

    def subset_selection(self, subsets, metrics, utility, n, th, counts, cap, max_tries=20):
        """Algorithm 2, steps 8-15: while the model of subset Z_j performs worse than ``th``, re-draw Z_j
        (respecting the 25% rule). Keeps the best subset found, with at most ``max_tries`` re-draws per subset."""
        for j in range(len(subsets)):
            tries = 0
            while not self._meets_threshold(metrics[j], th) and tries < max_tries:
                tries += 1
                for c in subsets[j]:
                    counts[c] -= 1
                candidate = self._sample_subset(j, n, counts, cap)
                candidate_metric = utility(candidate)
                if self._is_better(candidate_metric, metrics[j]):
                    subsets[j], metrics[j] = candidate, candidate_metric
                for c in subsets[j]:
                    counts[c] += 1
        return subsets, metrics

    def chunked_Data_Shapley(self, data_dict=None, df_dict=None, err=0.9, total_subset=50, use_gradient=True,
                             lr=0.001, chunk_size=None, th=0.5, smart_selection=True, val_frac=0.1,
                             show_subsets=False, use_img=False, use_hilbert_kernel=False, use_perm=True, SR=0.1,
                             X_embeds=None, max_iter=50, max_selection_tries=20, warm_start=True):
        """C-DaSh (Algorithm 1).

        value(ch_i) = sum_{Z in S, i not in Z} C / (n |Z|) * (M(w(Z + {ch_i})) - M(w(Z)))          (Eq. 2)
        w(Z) = w - lr * grad L(w, Z)  (one SGD step from the checkpoint w)                            (Eq. 3)

        Both terms of a marginal contribution are computed from the *same* checkpoint w. Each truncation round
        draws a new random w_0 and (``warm_start``) runs one single-step SGD pass over the chunks to obtain w.
        M is measured on a fixed validation set (``val_frac`` of every chunk). The value returned is Eq. 2
        averaged over the truncation rounds, which stop when ``calculate_error`` < ``err`` (or ``max_iter``).
        """
        if data_dict is None or not isinstance(data_dict, dict):
            if chunk_size is not None:
                df_dict = self.read_data_split_chunk(chunk_size=chunk_size)
                data_dict = self.prepare_chunks(df_dict=df_dict, use_img=use_img)
            else:
                data_dict = self.read_img_data() if use_img else self.read_data()
        self._set_num_classes(concat_parts([d['Y'] for d in data_dict.values()]))

        n = len(data_dict)
        if n <= 1:
            self.values_ds_c_Dash_run = {key: 0.0 for key in data_dict}
            return (self.values_ds_c_Dash_run, []) if show_subsets else self.values_ds_c_Dash_run
        if total_subset > n - 1:
            new_k = max(1, n // 2)
            print(f'k={total_subset} subsets need at least k+1 chunks but there are {n}: using k={new_k}')
            total_subset = new_k
        use_gradient = use_gradient and self._is_torch()

        if use_perm and use_hilbert_kernel:
            print('Start Hilbert permutation')
            data_dict = self._order_by_hilbert(data_dict, df_dict, use_img, X_embeds)
        elif use_perm:
            print('Start SR permutation')
            data_dict = self._order_by_sampling_rate(data_dict, use_img, lr, val_frac, SR)
        keys = list(data_dict.keys())

        train, val_X, val_y = self._split_train_val(data_dict, val_frac)
        cap = max(1, int(np.floor(0.25 * total_subset))) if smart_selection else None
        mem = np.zeros((0, n))
        subset_names = []
        for itter_count in range(max_iter):
            print(f'Iteration {itter_count + 1}')
            if use_gradient:
                model = self._new_model(lr=lr, use_img=use_img)
                model.build(train[keys[0]]['X'])
                if warm_start:
                    for idx in np.random.permutation(n):
                        model.sgd_step(train[keys[idx]]['X'], train[keys[idx]]['Y'])
                checkpoint = model.get_state()

                def utility(ids):
                    model.set_state(checkpoint)
                    X, y = self._union(train, keys, ids)
                    model.sgd_step(X, y)
                    return model.score(val_X, val_y, self.metric)
            else:
                def utility(ids):
                    X, y = self._union(train, keys, ids)
                    return self._fit_utility(X, y, val_X, val_y, use_img=use_img, lr=lr)

            counts = np.zeros(n, dtype=int)
            subsets = []
            for j in range(total_subset):
                subset = self._sample_subset(j, n, counts, cap)
                for c in subset:
                    counts[c] += 1
                subsets.append(subset)
            metrics = [utility(subset) for subset in tqdm(subsets)]
            if smart_selection:
                subsets, metrics = self.subset_selection(subsets, metrics, utility, n, th, counts, cap,
                                                         max_tries=max_selection_tries)
            if show_subsets:
                subset_names.append([[keys[c] for c in sorted(subset)] for subset in subsets])

            marginal_contrib = np.zeros((total_subset, n))
            for i in tqdm(range(n)):
                for j, subset in enumerate(subsets):
                    if i in subset:
                        continue
                    weight = self.C / (n * len(subset))
                    marginal_contrib[j, i] = weight * self._gain(utility(subset | {i}), metrics[j])
            mem = np.concatenate([mem, marginal_contrib])

            error = calculate_error(mem)
            print(f'Truncation error at iteration {itter_count + 1} : {error}')
            if error < err:
                break
        else:
            print(f'Reached max_iter={max_iter} before the truncation error went below {err}')

        rounds = len(mem) / total_subset
        values = mem.sum(axis=0) / rounds
        self.values_ds_c_Dash_run = {key: float(values[i]) for i, key in enumerate(keys)}
        if show_subsets:
            return self.values_ds_c_Dash_run, subset_names
        return self.values_ds_c_Dash_run

    # baselines (Ghorbani & Zou, 2019)
    def init_score(self, metric, data_dict):
        """Score of the trivial predictor (majority class / mean) on all the data."""
        y = concat_parts([d['Y'] for d in data_dict.values()])
        return self._empty_score(y, y)

    def _tol_mean_score(self, train, keys, val_X, val_y, bootstrap=100):
        """Mean and std of the full-data model score over bootstrap samples of the validation set."""
        X, y = self._union(train, keys, range(len(keys)))
        y_np = to_numpy(y).ravel()
        model = create_model(model_type=self.model_type, problem=self.problem, max_epochs=100, batch_size=32,
                             lr=0.001, val_frac=0.1, hidden_layer_size=self.hidden_layers, use_NN=False,
                             num_classes=self.num_of_classes)
        model.fit(to_numpy(X), y_np)
        val_X_np, val_y_np = to_numpy(val_X), to_numpy(val_y).ravel()
        scores = []
        for _ in range(bootstrap):
            bag_idxs = np.random.choice(len(val_y_np), len(val_y_np))
            scores.append(get_metric(metric=self.metric, y_pred=model.predict(val_X_np[bag_idxs]),
                                     y=val_y_np[bag_idxs]))
        self.tol = np.std(scores)
        self.mean_score = np.mean(scores)

    def TMC(self, err=0.9, tolerance=0.01, MC_iter=100, val_frac=0.1, max_rounds=20):
        """Truncated Monte-Carlo Shapley over chunks."""
        data_dict = self.read_data()
        keys = list(data_dict.keys())
        n = len(keys)
        train, val_X, val_y = self._split_train_val(data_dict, val_frac)
        empty_score = self._empty_score(concat_parts([d['Y'] for d in train.values()]), val_y)
        utility = self._utility_fn(train, keys, val_X, val_y, empty_score)
        self._tol_mean_score(train, keys, val_X, val_y)
        mem_tmc = np.zeros((0, n))
        for _ in range(max_rounds):
            if calculate_error(mem_tmc) < err:
                break
            for _ in tqdm(range(MC_iter)):
                idxs = np.random.permutation(n)
                marginal_contribs = np.zeros(n)
                truncation_counter = 0
                new_score = empty_score
                for pos, idx in enumerate(idxs):
                    old_score = new_score
                    new_score = utility(idxs[:pos + 1])
                    marginal_contribs[idx] = self._gain(new_score, old_score)
                    if np.abs(new_score - self.mean_score) <= tolerance * np.abs(self.mean_score):
                        truncation_counter += 1
                        if truncation_counter > 5:
                            break
                    else:
                        truncation_counter = 0
                mem_tmc = np.concatenate([mem_tmc, marginal_contribs.reshape(1, -1)])
        values = mem_tmc.mean(axis=0)
        self.values_ds_tmc_run = {key: float(values[i]) for i, key in enumerate(keys)}
        return self.values_ds_tmc_run

    def g_shapley(self, err=0.9, Itter=100, lr=0.001, use_img=False, val_frac=0.1, max_rounds=20):
        """G-Shapley over chunks: for a random permutation of the chunks, a fresh model takes one SGD step per
        chunk; the marginal contribution of a chunk is the change of the validation metric after its step."""
        if not self._is_torch():
            raise ValueError("g_shapley needs a gradient-trained model: use model_type='MLP_Class'")
        data_dict = self.read_img_data() if use_img else self.read_data()
        keys = list(data_dict.keys())
        n = len(keys)
        train, val_X, val_y = self._split_train_val(data_dict, val_frac)
        mem_g = np.zeros((0, n))
        for _ in range(max_rounds):
            if calculate_error(mem_g) < err:
                break
            for _ in tqdm(range(Itter)):
                model = self._new_model(lr=lr, use_img=use_img)
                model.build(train[keys[0]]['X'])
                previous = model.score(val_X, val_y, self.metric)
                marginal_contribs = np.zeros(n)
                for idx in np.random.permutation(n):
                    model.sgd_step(train[keys[idx]]['X'], train[keys[idx]]['Y'])
                    current = model.score(val_X, val_y, self.metric)
                    marginal_contribs[idx] = self._gain(current, previous)
                    previous = current
                mem_g = np.concatenate([mem_g, marginal_contribs.reshape(1, -1)])
            print(f'G-Shapley error: {calculate_error(mem_g)}')
        values = mem_g.mean(axis=0)
        self.values_g_shapley_run = {key: float(values[i]) for i, key in enumerate(keys)}
        return self.values_g_shapley_run


def main():
    parser = argparse.ArgumentParser(description='C-DaSh: Chunked Data Shapley')
    parser.add_argument('--data', required=True, help='directory of .csv files (tabular) or image .csv file')
    parser.add_argument('--out', required=True, help='output directory')
    parser.add_argument('--method', default='C_DaSh', choices=['C_DaSh', 'TMC', 'G_Shapley', 'MC', 'Vanilla'])
    parser.add_argument('--split', action='store_true', help='split the data into chunks first')
    parser.add_argument('--split_by', default='random', choices=['random', 'cluster', 'tree', 'date', 'month'])
    parser.add_argument('--chunk_size', type=int, default=250)
    parser.add_argument('--k', type=int, default=50, help='number of subsets')
    parser.add_argument('--th', type=float, default=0.5, help='subset-selection threshold')
    parser.add_argument('--err', type=float, default=0.9, help='truncation-error tolerance')
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--metric', default='Accuracy')
    parser.add_argument('--problem', default='classification', choices=['classification', 'regression'])
    parser.add_argument('--model_type', default='MLP_Class')
    parser.add_argument('--hidden_layers', type=int, nargs='+', default=[32, 32])
    parser.add_argument('--hilbert', action='store_true', help='order chunks along a Hilbert curve')
    parser.add_argument('--no_perm', action='store_true', help='do not reorder the chunks')
    parser.add_argument('--img', action='store_true', help='image data')
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    ds = Data_Shapley_Dataset(datasets_path=args.data, outpath=args.out, metric=args.metric, problem=args.problem,
                              model_type=args.model_type, hidden_layers=args.hidden_layers, seed=args.seed)
    if args.method == 'C_DaSh':
        values, avg = ds.execute_per_dataset(split_data=args.split, chunk_size=args.chunk_size, k=args.k,
                                             split_by=args.split_by, use_hilbert_kernel=args.hilbert, err=args.err,
                                             th=args.th, use_img=args.img, use_perm=not args.no_perm, lr=args.lr)
        print('Average chunk value:', avg)
    elif args.method == 'TMC':
        values = ds.TMC(err=args.err)
    elif args.method == 'G_Shapley':
        values = ds.g_shapley(err=args.err, lr=args.lr, use_img=args.img)
    elif args.method == 'MC':
        values = ds.monte_carlo_Data_Shap()
    else:
        values = ds.vanilla_Data_Shapley()
    ds.save_output(method_name=args.method)
    print(values)


if __name__ == '__main__':
    main()
