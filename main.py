import matplotlib

matplotlib.use('Agg')
import numpy as np
import os
import cv2

import torch
from datetime import datetime
import random
import scipy

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import KDTree

import pandas as pd
from scipy.stats import spearmanr
import shutil
from sklearn.base import clone
import matplotlib.pyplot as plt
from tqdm import tqdm
from model import NN_model, CNN_Model

from transformers import AutoProcessor, AutoModelForZeroShotImageClassification
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer
from transformers import pipeline

import warnings
import itertools
import glob
import inspect
import _pickle as pkl
import sys

from utils_dataShapley import create_model, get_metric, calculate_error


class Data_Shapley_Dataset:

    def __init__(self, datasets_path, outpath, metric='Accuracy', problem='classification', model_type='logistic', C=1):
        self.datasets_path = datasets_path
        self.metric = metric
        self.problem = problem
        self.model_type = model_type
        self.C = C
        self.outpath = outpath

        self.hidden_layers = [20, 20]
        if self.model_type == 'logistic':
            
            self.hidden_layers = 0

        self.model = create_model(self.model_type, hidden_layer_size=self.hidden_layers)
        self.values_ds_single_run = None
        self.values_ds_tmc_run = None
        self.values_g_shapley_run = None
        self.loo_values = None
        self.mc_ds = None
        self.vanilia_ds = None
        self.datasets_filenames = {}
        self.label_to_idx = {}
        self.num_of_classes = 0

    def read_data(self, class_label="class"):
        
        if os.path.exists(self.datasets_path):
            train_files = glob.glob(self.datasets_path + "/*.csv")
            datasets_train_df = {file_.split('/')[-1].split('.')[0].upper(): {'X': None, 'Y': None} for file_ in
                                 train_files}
            self.datasets_filenames = {file_.split('/')[-1].split('.')[0].upper(): file_ for file_ in train_files}
            for file_ in train_files:
                df = pd.read_csv(file_, index_col=False)
                file_name = file_.split('/')[-1].split('.')[0].upper()
                df = df.fillna(-99)
                class_labels = df.loc[:, df.columns.str.startswith(class_label)]
                row_tuples = df.drop(columns=list(class_labels.columns))
                datasets_train_df[file_name]['X'] = row_tuples
                datasets_train_df[file_name]['Y'] = class_labels
            return datasets_train_df
        else:
            print('Error')

    def read_img_data(self, class_label="class"):
        if os.path.exists(self.datasets_path):
            train_files = glob.glob(self.datasets_path + "/*.csv")
            datasets_train_dict = {file_.split('/')[-1].split('.')[0].upper(): {'X': None, 'Y': None} for file_ in
                                 train_files}
            self.datasets_filenames = {file_.split('/')[-1].split('.')[0].upper(): file_ for file_ in train_files}

            for file_ in train_files:
                df = pd.read_csv(file_, index_col=False)
                file_name = file_.split('/')[-1].split('.')[0].upper()
                class_labels = df.loc[:, df.columns.str.startswith(class_label)]
                X_lst = []
                # (195, 32, 32, 3)
                for idx, row in df.iterrows():
                    X_lst.append(cv2.imread(row['file_path']))
                x_np = np.asarray(X_lst)
                datasets_train_dict[file_name]['X'] = x_np
                datasets_train_dict[file_name]['Y'] = class_labels
            return datasets_train_dict
        else:
            AssertionError(f'Filepath {self.datasets_path} did not exists!!')

    def prepate_chunks(self, df_dict, class_label="class", use_img=False):
        out_dict = {data_name.split('/')[-1].split('.')[0].upper(): {'X': None, 'Y': None} for data_name, _ in df_dict.items()}
        # head_absolute_path, tail = os.path.split(self.datasets_path)
        # print(hea)
        for data_name, df in df_dict.items():
            data_name = data_name.split('/')[-1].split('.')[0].upper()
            class_labels = df.loc[:, df.columns.str.startswith(class_label)]
            if use_img:
                X_lst = []
                for idx, row in df.iterrows():
                    X_lst.append(cv2.imread(row['file_path']))
                x_np = np.asarray(X_lst)
                out_dict[data_name]['X'] = x_np
            else:
                row_tuples = df.drop(columns=list(class_labels.columns))
                out_dict[data_name]['X'] = row_tuples
            out_dict[data_name]['Y'] = class_labels

        return out_dict

    def save_data_chunks(self, file_dict, filename):
        out_path_dir = os.path.join(self.outpath, filename)
        self.datasets_path = out_path_dir
        if not os.path.exists(out_path_dir):
            print(f'Create new directory {out_path_dir}')
            os.mkdir(out_path_dir)
        dataset_filenames = []
        for file_name, df_ in file_dict.items():
            df_.to_csv(os.path.join(out_path_dir, file_name), index=False)
            dataset_filenames.append(os.path.join(out_path_dir, file_name))
            self.datasets_filenames[file_name.split('.')[0].upper()] = os.path.join(out_path_dir, file_name)

    def convert_data_with_pca(self, data, k_dim=3):
        pca = PCA(n_components=k_dim)
        data_tuples_embds = pca.fit_transform(data)
        return data_tuples_embds
    
    def convert_data_using_clip(self, data):
        processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model = AutoModelForZeroShotImageClassification.from_pretrained("openai/clip-vit-base-patch32")
        out_dict = {}
        # for file_path, img in data.items():
            # print(file_path)
            # inputs = processor(text=None, images=img, return_tensors="pt", padding=True)["pixel_values"]
            # outputs = model.get_image_features(inputs)
            # img_embds = outputs
            # out_dict[file_path] = img_embds.cpu().detach().numpy()
        
        pipe = pipeline(task="image-feature-extraction", model_name="google/vit-base-patch16-224", pool=True, device='cuda', use_fast=True)
        # imgs = list(data.values())
        filenames = list(data.keys())
        outputs = pipe(filenames)
        for embd, file_path in zip(outputs, filenames):
            out_dict[file_path] = np.asarray(embd[0], dtype=np.float64)
        
        return out_dict

    def split_by_cluster(self, chunk_size, data_tuples_embds):
        # Xoris to PCA 
        num_of_clusters = np.int_(np.ceil(data_tuples_embds.shape[0] / chunk_size))
        kmeans = KMeans(n_clusters=num_of_clusters, random_state=42)
        initial_labels = kmeans.fit_predict(data_tuples_embds)
        chunks = {}
        cluster_id = 0
        for label in np.unique(initial_labels):
            indices = np.where(initial_labels == label)[0]
            cluster_data = data_tuples_embds[indices]
            if len(indices) <= chunk_size:
               chunks[cluster_id] = indices
               cluster_id += 1 
            else:
                num_of_subclusters = np.int_(np.ceil(len(indices) / chunk_size))
                if num_of_clusters <= 1:
                    print(num_of_clusters)
                    num_of_clusters = 2
                sub_kmeans = KMeans(n_clusters=num_of_subclusters, random_state=label)
                sub_labels = sub_kmeans.fit_predict(cluster_data)
                for sub_label in np.unique(sub_labels):
                    sub_indices = indices[sub_labels == sub_label]
                    chunks[cluster_id] = sub_indices
                    cluster_id += 1
        
        return chunks

    def split_by_tree(self, chunk_size, data_tuples_embds):
        chunks_idx = {}
        idxs_ = [i for i in range(data_tuples_embds.shape[0])]
        data_tuples_embds_tmp = data_tuples_embds
        chunk_id = 0
        for i in range(data_tuples_embds.shape[0]):
            flag = True
            for idxs in chunks_idx.values():
                if i in idxs:
                    flag = False

            if flag:
                tree = KDTree(data_tuples_embds_tmp, leaf_size=6)
                query_tuple = data_tuples_embds[i, :].reshape(-1, data_tuples_embds[i, :].shape[0])
                if chunk_size <= len(idxs_):
                    dist, indxs = tree.query(query_tuple, k=chunk_size)
                else:
                    chunks_idx[chunk_id] = idxs_
                    return chunks_idx
                
                chunks_idx[chunk_id] = [idxs_[i] for i in indxs[0]]
                data_tuples_embds_tmp = np.delete(data_tuples_embds_tmp, indxs[0], axis=0)
                # del idxs_[indxs[0]]
                idxs_ = [j for i, j in enumerate(idxs_) if i not in indxs[0]]

                chunk_id+=1

        return chunks_idx

    def update_img_fullpath(self, df):
        head_path, tail = os.path.split(self.datasets_path)
        for index, row in df.iterrows():
            df.at[index, 'file_path'] = os.path.normpath(os.path.join(head_path, row['file_path']))

        return df
    
    def labels_to_idx(self, df, class_label="class"):
        class_labels = df.loc[:, df.columns.str.startswith(class_label)]
        
        class_unique = class_labels.drop_duplicates()[class_label].tolist()
        # print(class_unique)
        self.label_to_idx = {label: i for i, label in enumerate(class_unique)}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}
        # print(self.label_to_idx)
        self.num_of_classes = len(class_unique)

    def split_data(self, chunk_size, split_by='random', save_it=False, use_img=False):
        print(os.path.exists(self.datasets_path))
        if os.path.exists(self.datasets_path):
            #TODO: Make the split for images
            out_dict = {}
            if use_img:
                df_img_info = pd.read_csv(self.datasets_path, index_col=False)
                df_img_info = self.update_img_fullpath(df=df_img_info)
                file_name = self.datasets_path.split('/')[-1].split('.')[0].upper()
                self.labels_to_idx(df=df_img_info)
                df_img_info['class'] = df_img_info['class'].map(self.label_to_idx)
                if split_by == 'random':
                    df_chunks = np.array_split(df_img_info, chunk_size)
                elif split_by.lower() == 'tree':
                    img_data = {row['file_path']: cv2.imread(row['file_path']) for index, row in df_img_info.iterrows()}
                    X_embds = self.convert_data_using_clip(data=img_data)
                    X_embds = [embds for path_, embds in X_embds.items()]
                    X_embds = np.asarray(X_embds, dtype=np.float64)
                    chunk_idxs = self.split_by_tree(data_tuples_embds=X_embds, chunk_size=chunk_size)
                    df_chunks = [df_img_info.iloc[idxs] for idxs in chunk_idxs.values()]
                elif split_by.lower() == 'cluster':
                    img_data = {row['file_path']: cv2.imread(row['file_path']) for index, row in df_img_info.iterrows()}
                    X_embds = self.convert_data_using_clip(data=img_data)
                    X_embds = [embds for path_, embds in X_embds.items()]
                    X_embds = np.asarray(X_embds, dtype=np.float64)
                    chunk_idxs = self.split_by_cluster(chunk_size=chunk_size, data_tuples_embds=X_embds)
                    df_chunks = [df_img_info.iloc[idxs] for idxs in chunk_idxs.values()]

                file_dict = {f'{file_name}_{i}.csv': df_ for i, df_ in enumerate(df_chunks)}
                if save_it:
                    self.save_data_chunks(file_dict=file_dict, filename=f'{file_name}_{chunk_size}')
                out_dict[file_name] = file_dict
                return out_dict
                # out_dict = {filename: self.read_img_data(df_=df_) for filename, df_ in file_dict.items()}
            else:
                files = glob.glob(self.datasets_path + "/*.csv")
                out_dict = {}
                for file in files:
                    df_file = pd.read_csv(file, index_col=False)
                    file_name = file.split('/')[-1].split('.')[0].upper()
                    df_file = df_file.fillna(-99)
                    if split_by == 'random':
                        df_chunks = np.array_split(df_file, chunk_size)
                    elif split_by == 'date':
                        try:
                            pd.to_datetime(df_file['Date'], utc=False)
                            df_chunks = [group.drop(columns=['Date']) for date, group in df_file.groupby('Date')]
                        except Exception as ex:
                            pd.to_datetime(df_file['Date'], utc=False, format="mixed")
                            df_chunks = [group.drop(columns=['Date']) for date, group in df_file.groupby('Date')]
                    elif split_by == 'month':
                        pd.to_datetime(df_file['Date'], utc=False, format="mixed")
                        df_chunks = [group.drop(columns=['Date']) for date, group in df_file.groupby(pd.to_datetime(df_file['Date'],format='mixed').dt.month)]
                    elif split_by.lower() == 'tree':
                        X_embds = self.convert_data_with_pca(data=df_file)
                        chunk_idxs = self.split_by_tree(data_tuples_embds=X_embds, chunk_size=chunk_size)
                        df_chunks = [df_file.iloc[idxs] for idxs in chunk_idxs.values()]
                    elif split_by.lower() == 'cluster':
                        X_embds = self.convert_data_with_pca(data=df_file)
                        chunk_idxs = self.split_by_cluster(chunk_size=chunk_size, data_tuples_embds=X_embds)
                        df_chunks = [df_file.iloc[idxs] for idxs in chunk_idxs.values()]
                    file_dict = {f'{file_name}_{i}.csv': df_ for i, df_ in enumerate(df_chunks)}
                    if save_it:
                        self.save_data_chunks(file_dict=file_dict, filename=f'{file_name}_{chunk_size}')
                    out_dict[file_name] = file_dict
                return out_dict
        else:
            AssertionError('Error on reading file, did not exists')

    def read_data_split_chunk(self, chunk_size, save_it=False):
        if os.path.exists(self.datasets_path):
            filename = self.datasets_path.split('/')[-1].split('.')[0].upper()
            df = pd.read_csv(self.datasets_path)
            dict_df = {f'{filename}_{c}': df.iloc[i:i+chunk_size] for c, i in enumerate(range(0, df.shape[0],chunk_size))}
            if save_it:
                self.save_data_chunks(data_chunks=dict_df)
            return dict_df
        else:
            print('error on reading file, did not exists')
            

    def save_output(self, method_name='single_run', ):
        if method_name == 'single_run':
            file_name = os.path.join(self.outpath, f'single_run_ds.pickle')
        else:
            file_name = os.path.join(self.outpath, f'ds.pickle')
        with open(os.path.join(file_name), 'wb') as handle:
            
                pkl.dump(self.values_ds_single_run, handle, protocol=pkl.HIGHEST_PROTOCOL)

    def load_values(self, filepath, method_name='single_run'):
        with open(filepath, 'rb') as handle:
            if method_name == 'single_run':
                b = pkl.load(handle)
                self.values_ds_single_run = b

    def get_score(self, X, y):

        self.model = create_model(self.model_type, hidden_layer_size=self.hidden_layers)
        self.model.fit(X, y.values.ravel())
        y_pred = self.model.predict(X)

        return get_metric(metric=self.metric, y_pred=y_pred, y=y.values.ravel())

    def vanilla_Data_Shapley(self):
        data_dict = self.read_data()

        n = len(data_dict)

        shapley_values = np.zeros(n)
        start_time = datetime.now()
        for i in tqdm(range(n)):
            total_contribution = 0

            for subset_size in range(n):
                subsets = list(itertools.combinations(set(range(n)) - {i}, subset_size))

                for subset in subsets:
                    if len(subset) > 0:
                        subset_with_i = set(subset) | {i}

                        X = [data_['X'] for j, data_ in enumerate(list(data_dict.values())) if j in subset]
                        y = [data_['Y'] for j, data_ in enumerate(list(data_dict.values())) if j in subset]

                        X_with_i = [data_['X'] for j, data_ in enumerate(list(data_dict.values())) if j in subset_with_i]
                        y_with_i = [data_['Y'] for j, data_ in enumerate(list(data_dict.values())) if j in subset_with_i]

                        X = pd.concat(X, axis=0)
                        y = pd.concat(y, axis=0)
                        X_with_i = pd.concat(X_with_i, axis=0)
                        y_with_i = pd.concat(y_with_i, axis=0)

                        value = self.itter_Data_Shapley(X=X, y=y,
                                                        X_with_i=X_with_i, y_with_i=y_with_i,
                                                        n=n, subset=subset)

                        total_contribution += value
            shapley_values[i] = total_contribution

        Shap_values_dict = {key: shapley_values[i] for i, key in enumerate(data_dict.keys())}
        self.vanilia_ds = Shap_values_dict
        # print(Shap_values_dict)
        end_time = datetime.now()
        print('Duration: {}'.format(end_time - start_time))
        return Shap_values_dict


    def itter_Data_Shapley(self, X, y, X_with_i, y_with_i, n, subset):
        perf_without_i = self.get_score(X=X, y=y)

        perf_with_i = self.get_score(X=X_with_i, y=y_with_i)

        weight = self.C / (n * (len(subset) + 1))
        value = weight * (perf_with_i - perf_without_i)
        return value

    def monte_carlo_Data_Shap(self, MC_samples=100):
        data_dict = self.read_data()

        n = len(data_dict)


        start_time = datetime.now()
        
        shapley_values = np.zeros(n)        

        for i in tqdm(range(n)):
            total_contribution = 0
            for _ in range(MC_samples):
                subset = set(random.sample(range(n), random.randint(0, n - 1)))

                if i in subset or len(subset) == 0:
                    continue

                subset_with_i = subset | {i}
                X = [data_['X'] for j, data_ in enumerate(list(data_dict.values())) if j in subset]
                y = [data_['Y'] for j, data_ in enumerate(list(data_dict.values())) if j in subset]

                X_with_i = [data_['X'] for j, data_ in enumerate(list(data_dict.values())) if j in subset_with_i]
                y_with_i = [data_['Y'] for j, data_ in enumerate(list(data_dict.values())) if j in subset_with_i]

                X = pd.concat(X, axis=0)
                y = pd.concat(y, axis=0)
                X_with_i = pd.concat(X_with_i, axis=0)
                y_with_i = pd.concat(y_with_i, axis=0)

                value = self.itter_Data_Shapley(X=X, y=y,
                                                X_with_i=X_with_i, y_with_i=y_with_i,
                                                n=n, subset=subset)

                total_contribution += value
            shapley_values[i] = total_contribution

        Shap_values_dict = {key: shapley_values[i] for i, key in enumerate(data_dict.keys())}
        self.mc_ds = Shap_values_dict
        # print(Shap_values_dict)
        end_time = datetime.now()
        print('Duration: {}'.format(end_time - start_time))
        return Shap_values_dict


    def init_score(self, metric, data_dict):
        if metric.lower() == 'accuracy':
            y = [data_['Y'] for data_ in list(data_dict.values())]
            y = pd.concat(y, axis=0)
            y = y.to_numpy().ravel()
            hist = np.bincount(y).astype(float)/len(y)
            return np.max(hist)

    def _tol_mean_score(self, data_dict):
        scores = []
        X = [data_['X'] for data_ in list(data_dict.values())]
        y = [data_['Y'] for data_ in list(data_dict.values())]

        model = create_model(self.model_type, self.hidden_layers)
        X_concat = pd.concat(X, axis=0)
        y_concat = pd.concat(y, axis=0)
        model.fit(X=X_concat, y=y_concat.values.ravel())

        for _ in range(100):
            bag_idxs = np.random.choice(len(X), len(y))
            x_bag_idxs = [data_['X'] for j, data_ in enumerate(list(data_dict.values())) if j in bag_idxs]
            y_bag_idxs = [data_['Y'] for j, data_ in enumerate(list(data_dict.values())) if j in bag_idxs]
            x_bag_idxs = pd.concat(x_bag_idxs, axis=0)
            y_bag_idxs = pd.concat(y_bag_idxs, axis=0)
            y_pred = model.predict(X=x_bag_idxs)

            scores.append(get_metric(metric=self.metric, y_pred=y_pred, y=y_bag_idxs))
        self.tol = np.std(scores)
        self.mean_score = np.mean(scores)
    
    def execute_per_dataset(self, split_data=False, chunk_size=200, k=50, split_by='random', use_hilbert_kernel=False, method_name='single_run', err=0.9,th=0.5, smart_selection=True, show_subsets=False, use_img=False):
        if split_data:
            data = self.split_data(chunk_size=chunk_size, split_by=split_by, save_it=True, use_img=use_img)
            out_avg = {}
            out_shapley_values = {}
            selected_subsets = []
            for file_name, df_dict in data.items():
                df_dict_prepared = self.prepate_chunks(df_dict=df_dict, use_img=use_img, class_label="class")
                if show_subsets:
                    Shap_values_dict, subsets_ = self.chunked_Data_Shapley(data_dict=df_dict_prepared, err=0.9, total_subset=k, use_gradient=True, chunk_size=None, th=th, smart_selection=smart_selection, show_subsets=show_subsets, use_img=use_img, use_hilbert_kernel=use_hilbert_kernel)
                    selected_subsets += subsets_
                else:
                    Shap_values_dict = self.chunked_Data_Shapley(data_dict=df_dict_prepared, err=0.9, total_subset=k, use_gradient=True, chunk_size=None, th=th, smart_selection=smart_selection, show_subsets=show_subsets, use_img=use_img, use_hilbert_kernel=use_hilbert_kernel)
                dataset_avg = np.mean(list(Shap_values_dict.values()))
                out_avg[file_name] = dataset_avg
                out_shapley_values[file_name] = Shap_values_dict
            if show_subsets:
                print(f'Selected subsets : ')
                print(selected_subsets)
            return out_shapley_values, out_avg
        else:
            print('Start Single Run on pre-divided dataset in chunk')
            if use_img:
                data_dict = self.read_img_data()
            else:
                data_dict = self.read_data()
            selected_subsets = []
            if show_subsets:
                Shap_values_dict, subsets_ = self.chunked_Data_Shapley(data_dict=data_dict, err=0.9, total_subset=k, use_gradient=True, chunk_size=None, th=th, smart_selection=smart_selection, show_subsets=show_subsets, use_img=use_img, use_hilbert_kernel=use_hilbert_kernel)
                selected_subsets += subsets_
            else:
                Shap_values_dict = self.chunked_Data_Shapley(data_dict=data_dict, err=0.9, total_subset=k, use_gradient=True, chunk_size=None, th=th, smart_selection=smart_selection, show_subsets=show_subsets,  use_img=use_img, use_hilbert_kernel=use_hilbert_kernel)
            if show_subsets:
                print(f'Selected subsets : ')
                print(selected_subsets)
            dataset_avg = np.mean(list(Shap_values_dict.values()))
            return Shap_values_dict, dataset_avg


    def chunked_Data_Shapley(self, data_dict=None, err=0.9, total_subset=50, use_gradient=False, lr=0.001, chunk_size=None, th=0.6, smart_selection=True, val_frac=0.1, show_subsets=False, use_img=False, use_hilbert_kernel=False):
        sr_shapley = True
        
        if data_dict is None:
            if use_img:
                data_dict = self.read_img_data()
            else:
                data_dict = self.read_data()
        elif not isinstance(data_dict, dict):
            data_dict = self.read_data()

        if chunk_size is not None:
            dataset_chunks = self.read_data_split_chunk(chunk_size=chunk_size)

        n = len(data_dict)
        if n <=1:
            Shap_values_dict = {key: 0 for i, key in enumerate(data_dict.keys())}
            self.values_ds_single_run = Shap_values_dict
            return Shap_values_dict
        if n < total_subset:
            print(f'Change subset size to the length of the chunks to {n/2}, because cannot be the chunk size k > n')
            total_subset = int(n/2)

        scores_tmp = {key: self.get_score(X=values['X'], y=values['Y']) for key, values in data_dict.items()}
        scores_tmp = dict(sorted(scores_tmp.items(), key=lambda item: item[1], reverse=True))
        data_dict_tmp = {key: data_dict[key] for key, value in scores_tmp.items()}
        data_dict = data_dict_tmp

        # mem_ds = np.zeros((n, ))
        mems_ds = np.zeros((n, total_subset))

        metrics = []
        itter_count = 0
        while sr_shapley:
            subsets = [set(random.sample(range(i), random.randint(0, i))) for i in range(2, total_subset+2)]
            print(f'Itteration {itter_count+1}')
            
            if use_gradient:
                data_X = []
                data_y = []
            for idx, subset in enumerate(tqdm(subsets)):
                while len(subset) == 0:
                    subset = set(random.sample(range(idx+2), random.randint(0, idx+2)))
                    subsets[idx] = subset
                    
                X = [data_['X'] for j, data_ in enumerate(list(data_dict.values())) if j in subset]
                y = [data_['Y'] for j, data_ in enumerate(list(data_dict.values())) if j in subset]
                if all(isinstance(item, pd.DataFrame) for item in X):
                    X = pd.concat(X, axis=0)
                    y = pd.concat(y, axis=0)
                elif all(isinstance(item, np.ndarray) for item in X):
                    X = np.concatenate(X, axis=0)
                    y = np.concatenate(y, axis=0)

                if use_gradient:
                    data_X.append(X)
                    data_y.append(y)
                    metrics.append(0)
                else:
                    metrics.append(self.get_score(X=X, y=y))
            if use_gradient:
                if use_img:
                    model = CNN_Model(mode_problem=self.problem, batch_size=1, max_epoch=1,
                                      lr=lr, validation_fraction=0.1, optimizer='sgd', address=None, 
                                      hidden_layers=self.hidden_layers)
                else:
                    model = NN_model(mode_problem=self.problem, batch_size=1, max_epoch=1,
                                            lr=lr, validation_fraction=0.1, optimizer='sgd', address=None, 
                                            hidden_layers=self.hidden_layers)
                model.fit(X=data_X, y=data_y, X_val=None, y_val=None, data_dict=None, batch_size=1, epochs=1, metric=self.metric)

                for i, index in enumerate(model.history['idxs']):
                    metrics[index] = model.history['metrics'][i]                
            
            # Check the performance of each subset
            if smart_selection:
                for idx in range(len(subsets)):
                    itter_smart_selection = 0
                    # while metrics[idx] < th and itter_smart_selection < 100:
                    while metrics[idx] < th:
                        new_subset = set(random.sample(range(idx+2), random.randint(0, idx+2)))
                        while len(new_subset) == 0:
                            new_subset = set(random.sample(range(idx+2), random.randint(0, idx+2)))
                        subsets[idx] = subset
                        X = [data_['X'] for j, data_ in enumerate(list(data_dict.values())) if j in new_subset]
                        y = [data_['Y'] for j, data_ in enumerate(list(data_dict.values())) if j in new_subset]

                        if use_gradient:
                            if all(isinstance(item, pd.DataFrame) for item in X):
                                X = pd.concat(X, axis=0)
                                y = pd.concat(y, axis=0)
                            elif all(isinstance(item, np.ndarray) for item in X):
                                X = np.concatenate(X, axis=0)
                                y = np.concatenate(y, axis=0)
                            # X = pd.concat(X, axis=0)
                            # y = pd.concat(y, axis=0)
                            data_X[idx] = X
                            data_y[idx] = y

                            if len(X) * val_frac < 2:
                                val_fracs = np.arange(0.01, val_frac, 0.01, dtype=np.float64)
                                for frac in val_fracs:
                                    if len(X) * val_frac > 2:
                                        val_frac = frac
                            if use_img:
                                model = CNN_Model(mode_problem=self.problem, batch_size=1, max_epoch=1,
                                      lr=lr, validation_fraction=0.1, optimizer='sgd', address=None, 
                                      hidden_layers=self.hidden_layers)
                            else:
                                model = NN_model(mode_problem=self.problem, batch_size=1, max_epoch=1,
                                                        lr=lr, validation_fraction=val_frac, optimizer='sgd', address=None, 
                                                        hidden_layers=self.hidden_layers)
                            model.fit(X=data_X, y=data_y, X_val=None, y_val=None, data_dict=None, batch_size=1, epochs=1, metric=self.metric)
                            new_metric = model.history['metrics'][idx] 
                        else:
                            new_metric = self.get_score(X=X, y=y)

                        if new_metric > metrics[idx]:
                            subsets[idx] = new_subset
                            metrics[idx] = new_metric

                        # itter_smart_selection+=1

            if show_subsets:
                subset_names = []
                for subset in subsets:
                    for k, data_name in enumerate(list(data_dict.keys())):
                        if k in subset:
                            subset_names.append(data_name)
                
            marginal_contrib = np.zeros((n, total_subset))
            if use_img:
                model = CNN_Model(mode_problem=self.problem, batch_size=1, max_epoch=1,
                                  lr=lr, validation_fraction=0.1, optimizer='sgd', address=None, 
                                  hidden_layers=self.hidden_layers)
            else:
                model = NN_model(mode_problem=self.problem, batch_size=1, max_epoch=1,
                                 lr=lr, validation_fraction=val_frac, optimizer='sgd', address=None, 
                                 hidden_layers=self.hidden_layers)
            for i in tqdm(range(n)):
                # total_contribution = 0

                for j, subset in enumerate(subsets):
                    if i in subset or len(subset) == 0:
                        continue
                    subset_with_i = subset | {i}
                    X = [data_['X'] for k, data_ in enumerate(list(data_dict.values())) if k in subset_with_i]
                    y = [data_['Y'] for k, data_ in enumerate(list(data_dict.values())) if k in subset_with_i]
                    if all(isinstance(item, pd.DataFrame) for item in X):
                        X = pd.concat(X, axis=0)
                        y = pd.concat(y, axis=0)
                    elif all(isinstance(item, np.ndarray) for item in X):
                        X = np.concatenate(X, axis=0)
                        y = np.concatenate(y, axis=0)
                    if use_gradient:

                        model.fit(X=X, y=y, X_val=None, y_val=None, data_dict=None, batch_size=1, epochs=1, metric=self.metric)
                        perf_with_i = model.history['metrics'][-1]
                    else:
                        perf_with_i = self.get_score(X=X, y=y)

                    weight = self.C / (n * (len(subset) + 1))
                    #TODO: See the diff with bion Coef of scipy package
                    value = weight * (perf_with_i - metrics[j])
                    marginal_contrib[i, j] = value
                    # total_contribution += value
                    
                # mems_ds[i] = total_contribution
            if itter_count == 0:
                mems_ds = marginal_contrib
            else:
                mems_ds = np.concatenate([mems_ds, marginal_contrib]) 
                print(mems_ds.shape)
            
            print(calculate_error(mems_ds))
            if calculate_error(mems_ds) < err:
                break
            itter_count += 1

        print(calculate_error(mems_ds))
        Shap_values_dict = {key: np.mean(mems_ds[i]) for i, key in enumerate(data_dict.keys())}
        self.values_ds_single_run = Shap_values_dict
        if show_subsets:
            return Shap_values_dict, subset_names
        else:
            return Shap_values_dict


    def TMC(self, err, tolerance=0.01, MC_iter=100):
        tmc = True
        data_dict = self.read_data()

        n = len(data_dict)

        mem_tmc = np.zeros((0, n))
        idxs_tmc = np.zeros((0, n), int)
        random_score = self.init_score(self.metric, data_dict=data_dict)
        vals_tmc = 0
        while tmc:
            if calculate_error(mem_tmc) < err:
                break
            else:
                try:
                    self.mean_score
                except:
                    self._tol_mean_score(data_dict=data_dict)
                for iteration in tqdm(range(MC_iter)):
                    idxs = np.random.permutation(n)
                    marginal_contribs = np.zeros(n)
                    truncation_counter = 0
                    new_score = random_score
                    X_batch = []
                    y_batch = []
                    for i, idx in enumerate(idxs):
                        old_score = new_score
                        X_idx = [data_['X'] for j, data_ in enumerate(list(data_dict.values())) if idx == j]
                        y_idx = [data_['Y'] for j, data_ in enumerate(list(data_dict.values())) if idx == j]
                        X_batch += X_idx
                        y_batch += y_idx

                        X = pd.concat(X_batch, axis=0)
                        y = pd.concat(y_batch, axis=0)

                        new_score = self.get_score(X=X, y=y)
                        marginal_contribs[idx] = (new_score - old_score)/n
                        distance_to_full_score = np.abs(new_score - self.mean_score)
                        
                        if distance_to_full_score <= tolerance * self.mean_score:
                            truncation_counter += 1
                            if truncation_counter > 5:
                                break
                        else:
                            truncation_counter = 0
                    
                    mem_tmc = np.concatenate([mem_tmc, np.reshape(marginal_contribs, (1,-1))])
                    idxs_tmc = np.concatenate([idxs_tmc, np.reshape(idxs, (1,-1))])
                    print(mem_tmc.shape)
                vals_tmc = np.mean(mem_tmc, 0)
        Shap_values_dict = {key: np.mean(mem_tmc[i]) for i, key in enumerate(data_dict.keys())}
        self.values_ds_tmc_run = Shap_values_dict
        print(calculate_error(mem_tmc))
        return Shap_values_dict
        
    def g_shapley(self, err, Itter=100, lr=0.001):
        g_shapley = True

        data_dict = self.read_data()

        n = len(data_dict)

        mem_g = np.zeros((0, n))
        idxs_g = np.zeros((0, n), int)
        
        while g_shapley:
            print(calculate_error(mem_g))
            if calculate_error(mem_g) < err:
                break
            else:
                pass
            model = NN_model(mode_problem=self.problem, batch_size=1, max_epoch=1,
                             lr=lr, validation_fraction=0.1, optimizer='sgd', address=None, 
                             hidden_layers=self.hidden_layers)
            for i in tqdm(range(Itter)):
                marginal_contribs = np.zeros(len(data_dict.keys()))
                X = [data_['X'] for data_ in data_dict.values()]
                y = [data_['Y'] for data_ in data_dict.values()]
                model.fit(X=X, y=y, X_val=None, y_val=None, data_dict=data_dict, batch_size=1, epochs=1, metric=self.metric)

                val_result = model.history['metrics']

                marginal_contribs[1:] += val_result[1:]
                marginal_contribs[1:] -= val_result[:-1]
                individual_contribs = np.zeros(n)
                for i, index in enumerate(model.history['idxs']):
                    individual_contribs[index] += marginal_contribs[i]
                    individual_contribs[index] /= n
                mem_g = np.concatenate([mem_g, np.reshape(individual_contribs, (1,-1))])
                idxs_g = np.concatenate([idxs_g, np.reshape(model.history['idxs'], (1,-1))])
        Shap_values_dict = {key: np.mean(mem_g[i]) for i, key in enumerate(data_dict.keys())}
        self.values_g_shapley_run = Shap_values_dict
        # print(Shap_values_dict)
        print(calculate_error(mem_g))
        return Shap_values_dict

# DS = Data_Shapley_Dataset(datasets_path='/opt/dlami/nvme/Results/Image_Data/CIFAR10/cifar.csv',
#                           outpath='/home/ubuntu/Projects/Data_Shapley_Datasets/Output/results/cifar_dataset', 
#                           model_type='MLP_Class',
#                           problem='classification',
#                           metric='Accuracy',)
# Shap_values_dict_1000, dataset_avg_1000 = DS.execute_per_dataset(split_data=True, chunk_size=256, use_img=True, th=0.05, split_by='cluster')

# DS.execute_per_dataset()
# import time
# start_time = time.time()
# DS.single_run_DS(err=0.9, use_gradient=True)
# print(f'Execution time : {time.time()-start_time}')

# DS.vanilla_Data_Shapley()
# DS.monte_carlo_Data_Shap()
# DS.TMC(err=0.9)
# DS.g_shapley(err=0.9)
# for i in range(50, 150, 10):
#     DS.single_run_DS(err=0.9, use_gradient=True, total_subset=i)

# DS_all_adult_cs1000 = Data_Shapley_Dataset(datasets_path='/home/ubuntu/Projects/Data_Shapley_Datasets/Data/Adult_no_split',
#                                     outpath='/home/ubuntu/Projects/Data_Shapley_Datasets/Output/results',
#                                     metric='Accuracy',
#                                     problem='classification',
#                                     model_type='MLP_Class')
# Shap_values_dict_1000, dataset_avg_1000 = DS_all_adult_cs1000.execute_per_dataset(split_data=True, chunk_size=256, split_by='tree')
