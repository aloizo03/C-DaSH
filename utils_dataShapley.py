from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import r2_score, f1_score
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.tree import DecisionTreeClassifier
# from model import *

from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_squared_error, roc_auc_score, root_mean_squared_error
import numpy as np
import pandas as pd
import torch


def create_model(model_type, hidden_layer_size=(20,), use_img=False):
    if model_type == 'logistic':
        model = LogisticRegression(n_jobs=2,
                                   max_iter=3000,
                                   random_state=666)
    elif model_type == 'Tree':
        model = DecisionTreeClassifier(random_state=666)
    elif model_type == 'MLP_Regression':
        if isinstance(hidden_layer_size, list):
            hidden_layer_size = list(hidden_layer_size)
        model = MLPRegressor(hidden_layer_sizes=hidden_layer_size,
                             activation='relu', 
                             solver='sgd',
                             warm_start=False,
                             max_iter=5000,
                             early_stopping=False)
    elif model_type == 'RandomForest':
        model = RandomForestClassifier(n_estimators=100, random_state=666)
    elif model_type == 'MLP_Class':

        if isinstance(hidden_layer_size, list):
            hidden_layer_size = list(hidden_layer_size)
        if use_img:
            # model = CNN_Model(mode_problem='classification', 
            #                   batch_size=1, 
            #                   max_epoch=1, 
            #                   validation_fraction=0.1, 
            #                   optimizer='sgd', 
            #                   address=None, 
            #                   hidden_layers=hidden_layer_size)
            pass
        else:
            model = MLPClassifier(hidden_layer_sizes=hidden_layer_size,
                                activation='relu',
                                solver='sgd',
                                learning_rate_init=0.001,
                                warm_start=False,
                                max_iter=3000,
                                early_stopping=True, 
                                learning_rate='adaptive')

    return model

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

def calculate_error(error_):
    if len(error_) <= 15:
        return 1.0
    
    all_vals = (np.cumsum(error_, 0)/np.reshape(np.arange(1, len(error_)+1), (-1,1)))[-100:]
    errors = np.mean(np.abs(all_vals[-100:] - all_vals[-1:])/(np.abs(all_vals[-1:]) + 1e-12), -1)
    return np.max(errors)

def transform_to_torch(arr):
    if isinstance(arr, pd.DataFrame):
        arr = arr.to_numpy()
    
    return torch.tensor(arr, dtype=torch.float)