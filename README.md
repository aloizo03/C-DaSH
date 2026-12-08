# C-DaSh: Chunked Data Shapley

Official implementation of

> **Chunked Data Shapley: A Scalable Dataset Quality Assessment for Machine Learning**
> Andreas Loizou and Dimitrios Tsoumakos. *CIKM 2025*, the 34th ACM International Conference on Information and
> Knowledge Management. [ACM DL](https://doi.org/10.1145/3746252.3761305) · [arXiv:2508.16255](https://arxiv.org/abs/2508.16255)

C-DaSh approximates Data Shapley at the level of **chunks** (groups of data tuples) rather than single tuples.
The dataset is divided into chunks, and the value of each chunk is estimated from a small set of `k`
randomly selected and optimised subsets of chunks. Each utility comes from a **single SGD iteration**. On the
paper's datasets this is 80×–2300× faster than TMC-Shapley and G-Shapley, and it is better at finding low-quality data.

## Method

For a dataset `D` split into `n` chunks `ch_1 … ch_n` and a set `S` of `k << n` subsets of chunks:

```
ds(ch_j) = Σ_{Z ∈ S, ch_j ∉ Z}  C / (|D|·|Z|) · ( M(w(Z ∪ {ch_j})) − M(w(Z)) )       (Eq. 2)
w(Z)     = w − η · Σ_{x ∈ Z} ∇L(w, x)                                              (Eq. 3)
```

`M` is the performance metric (accuracy, RMSE, …) on a validation set. `w(Z)` is the model checkpoint `w`
after one SGD step on the tuples of `Z`. The algorithm (Algorithm 1 of the paper) has four steps:

1. **Chunking.** Split the data into chunks of size `l` (`chunk_size`). The strategies are `random`,
   `cluster` (KMeans), `tree` (KD-tree), `date` (one chunk per day) and `month` (one chunk per month).
2. **Ordering (optional).** Order the chunks by a sampling-rate score (`SR`: a model trained on a random `SR`
   fraction of each chunk, best first). The alternative is a Hilbert curve over the mean (PCA) embedding of
   each chunk (`use_hilbert_kernel=True`).
3. **Subset selection (Algorithm 2).** Draw `k` random non-empty subsets. Subset `j` is drawn from the first
   `j+2` chunks of the order. No chunk may appear in more than 25% of the subsets. While a subset's model
   scores worse than the threshold `th`, re-draw that subset.
4. **Valuation.** For every chunk and every subset that does not contain it, compute the weighted marginal
   contribution of Eq. 2. Repeat with new subsets and a new random `w₀` until the truncation error
   (Ghorbani & Zou, 2019) drops below `err`. The value of a chunk is Eq. 2 averaged over the repetitions.

Higher values mean more useful chunks. Remove the lowest-valued chunks to clean the dataset.

## Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.8 is required. `transformers` is needed only for image datasets that use ViT embeddings
(`split_by='cluster'`/`'tree'` or Hilbert ordering). `opencv-python` is needed only for image datasets.

## Data format

* **Tabular, already chunked.** A directory with one `.csv` file per chunk.
* **Tabular, to be chunked.** A directory of `.csv` files. With `split_data=True`, each file is split
  separately and the chunks are saved to `<outpath>/<FILE>_<chunk_size>/`.
* **Images.** A `.csv` file with a `file_path` column (paths relative to the `.csv` folder) and a label column.

The label column is `class` by default (`class_label=...`). For PyTorch models, classification labels must be
integers `0..K-1`. Pass `convert_label=True` to map other labels, such as strings, to integers. Missing values
in tabular data are filled with `-99`. Use `split_by='date'` or `'month'` only with a `Date` column.

## Usage

### Python

```python
from main import Data_Shapley_Dataset

ds = Data_Shapley_Dataset(datasets_path='Data/Adult',        # directory of .csv files
                          outpath='Output/adult',
                          model_type='MLP_Class',             # PyTorch MLP (CNN for images)
                          problem='classification',
                          metric='Accuracy',
                          hidden_layers=[32, 32],
                          seed=0)

# C-DaSh, splitting every file into chunks of 250 tuples
values, avg = ds.execute_per_dataset(split_data=True, chunk_size=250, split_by='random',
                                     k=50, th=0.5, err=0.9, lr=0.001)
# values = {dataset_name: {chunk_name: value}}
ds.save_output('C_DaSh')                                      # Output/adult/C_DaSh.pickle

# Directory where every .csv file is already one chunk
values, avg = ds.execute_per_dataset(split_data=False, k=50, th=0.5)

# Baselines (computed over the same chunks)
tmc = ds.TMC(err=0.9)                # Truncated Monte-Carlo Shapley
g = ds.g_shapley(err=0.9)            # G-Shapley (needs model_type='MLP_Class')
mc = ds.monte_carlo_Data_Shap()      # Monte-Carlo Data Shapley
exact = ds.vanilla_Data_Shapley()    # exact Data Shapley (Eq. 1), small numbers of chunks only
```

For regression use `problem='regression'` and `metric='RMSE'` (or `'MSE'`). For the threshold, use the paper's
`th=25`. For error metrics a model meets the threshold when its error is `<= th`, and a positive marginal
contribution means the chunk lowers the error.

Images:

```python
ds = Data_Shapley_Dataset('Data/cifar/cifar.csv', 'Output/cifar', model_type='MLP_Class',
                          hidden_layers=[1024, 1024, 1024])
values, avg = ds.execute_per_dataset(split_data=True, chunk_size=256, split_by='cluster', use_img=True,
                                     convert_label=True, k=50, th=0.05)
```

### Command line

```bash
python main.py --data Data/Adult --out Output/adult --split --chunk_size 250 --k 50 --th 0.5 --seed 0
python main.py --data Data/Adult_chunks --out Output/adult --method TMC
python main.py --help
```

### Main parameters of `execute_per_dataset` / `chunked_Data_Shapley`

| parameter | default | meaning |
|---|---|---|
| `chunk_size` | 200 | chunk size `l` (the paper uses 250; 50–1000 in the ablation) |
| `split_by` | `random` | `random`, `cluster`, `tree`, `date`, `month` |
| `k` / `total_subset` | 50 | number of subsets `k`. It must be `< n`; otherwise it is set to `n // 2` |
| `th` | 0.5 | subset-selection threshold of Algorithm 2 (paper: 0.5 accuracy, 25 RMSE) |
| `smart_selection` | True | apply Algorithm 2 (25% rule and threshold) |
| `max_selection_tries` | 20 | maximum re-draws of a subset that fails `th` (the best subset found is kept) |
| `lr` | 0.001 | SGD learning rate η of Eq. 3 |
| `err` | 0.9 | truncation-error tolerance |
| `max_iter` | 50 | maximum truncation rounds |
| `val_frac` | 0.1 | fraction of every chunk held out as the validation set of `M` |
| `use_perm` / `use_hilbert_kernel` / `SR` | True / False / 0.1 | chunk ordering: sampling-rate score or Hilbert curve |
| `warm_start` | True | before valuation, take one SGD step per chunk (random order) from `w₀` to obtain `w` |

`model_type` can be `MLP_Class` (PyTorch MLP/CNN, needed for the single-step SGD utility), `logistic`, `Tree`,
`RandomForest` or `MLP_Regression`. scikit-learn models are retrained from scratch for every utility
(`use_gradient` is then ignored), which is much slower.

## Files

| file | content |
|---|---|
| `main.py` | `Data_Shapley_Dataset`: chunking, C-DaSh, baselines, command-line interface |
| `model.py` | PyTorch `NN_model` (MLP) and `CNN_Model`, including checkpoints and the single SGD step of Eq. 3 |
| `utils_dataShapley.py` | model factory, truncation error, Hilbert-curve grid scaling |
| `utils.py` | metrics and data-conversion helpers |

## Citation

If you use C-DaSh, please cite:

```bibtex
@inproceedings{loizou2025chunked,
  title={Chunked Data shapley: a scalable dataset quality assessment for machine learning},
  author={Loizou, Andreas and Tsoumakos, Dimitrios},
  booktitle={Proceedings of the 34th ACM International Conference on Information and Knowledge Management},
  pages={1958--1967},
  year={2025}
}
```
