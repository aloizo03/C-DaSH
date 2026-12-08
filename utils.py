import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, roc_auc_score

# Metrics for which a *lower* value means a better model.
LOWER_IS_BETTER = {'mse', 'rmse'}


def is_lower_better(metric):
    return metric.lower() in LOWER_IS_BETTER


def to_numpy(arr):
    """Return ``arr`` as a numpy array (DataFrames / Series / lists / tensors)."""
    if isinstance(arr, (pd.DataFrame, pd.Series)):
        return arr.to_numpy()
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def concat_parts(parts):
    """Concatenate a list of chunk parts (all DataFrames or all numpy arrays) along the rows."""
    if len(parts) == 0:
        raise ValueError('Cannot concatenate an empty list of chunks')
    if all(isinstance(item, (pd.DataFrame, pd.Series)) for item in parts):
        return pd.concat(parts, axis=0)
    return np.concatenate([to_numpy(item) for item in parts], axis=0)


def transform_to_torch(arr):
    if isinstance(arr, (pd.DataFrame, pd.Series)):
        arr = arr.to_numpy()
    if isinstance(arr, list):
        arr = np.array(arr)
    tens = torch.tensor(np.asarray(arr, dtype=np.float32), dtype=torch.float)
    if tens.dim() == 5 and tens.size(0) == 1:
        tens = tens.squeeze(0)
    return tens


def get_metric(metric, y_pred, y, clf=None, X=None):
    y = to_numpy(y).ravel()
    y_pred = to_numpy(y_pred)
    metric = metric.lower()
    if metric != 'auc':
        y_pred = y_pred.ravel()
    if metric == 'accuracy':
        return accuracy_score(y, y_pred)
    elif metric in ('f1-score', 'f1'):
        if len(set(y)) > 2:
            return f1_score(y_true=y, y_pred=y_pred, average='macro')
        return f1_score(y_true=y, y_pred=y_pred, average='binary')
    elif metric == 'auc':
        if clf is None or X is None:
            raise ValueError("The 'auc' metric needs the fitted classifier (clf) and the inputs (X)")
        if len(set(y)) > 2:
            return roc_auc_score(y, clf.predict_proba(X), multi_class='ovr')
        return roc_auc_score(y, clf.predict_proba(X)[:, 1])
    elif metric == 'mse':
        return mean_squared_error(y, y_pred)
    elif metric == 'rmse':
        # Computed from the MSE so it also works with scikit-learn < 1.4
        return float(np.sqrt(mean_squared_error(y, y_pred)))
    elif metric == 'r2':
        return r2_score(y, y_pred)
    raise ValueError(f'Unknown metric {metric}')
