import pandas as pd
import torch
import numpy as np
from sklearn.metrics import r2_score, f1_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_squared_error, roc_auc_score, root_mean_squared_error

def transform_to_torch(arr):
    if isinstance(arr, (pd.DataFrame, pd.Series)):
        arr = arr.to_numpy()
    if isinstance(arr, list):
        arr = np.array(arr)

    tens = torch.tensor(arr, dtype=torch.float)
    if tens.dim() == 5 and tens.size(0) == 1:
        tens = tens.squeeze(0)
    return tens

def get_metric(metric, y_pred, y, clf=None, X=None):
    if metric.lower() == 'accuracy':
        return accuracy_score(y, y_pred)
    elif metric.lower() == 'f1-score':
        if len(set(y)) > 2:
            return f1_score(y_true=y, y_pred=y_pred, average='macro') ### TODO: Check diferences between macro and micro
        else:
            return f1_score(y_true=y, y_pred=y_pred, average='binary')
    elif metric.lower() == 'auc':
        if len(set(y)) > 2:
            return roc_auc_score(y, clf.predict_proba(X), multi_class='ovr')
        else:
            return roc_auc_score(y, clf.predict_proba(X)[:, 1])
    elif metric.lower() == 'mse':
        return mean_squared_error(y, y_pred)
    elif metric.lower() == 'rmse':
        return root_mean_squared_error(y, y_pred)
    
