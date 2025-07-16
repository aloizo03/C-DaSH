import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
from sklearn import preprocessing
from sklearn.preprocessing import scale
from sklearn.preprocessing import minmax_scale

from utils_dataShapley import transform_to_torch, get_metric


class NN_model(nn.Module):

    def __init__(self, mode_problem='classification', use_img=False, hidden_layers=[100], optimizer='sgd', batch_size=128, max_epoch=100,  validation_fraction=0.1,
                 early_stopping=0, address=None, test_batch_size=1000, random_seed=666, lr=0.001, normalize=True, device=None):
        super().__init__()
        self.problem = mode_problem
        self.hidden_layers=hidden_layers
        self.optimizer = optimizer
        self.lr = lr
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.epochs = max_epoch
        self.val_fraction = validation_fraction
        self.early_stop = early_stopping
        self.address = address
        self._extra_train_ops = []
        self.random_seed = random_seed
        self.normalize = normalize 
        self.use_img=use_img
        if device is None:
            self.device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        if self.problem.lower() != 'classification' and self.problem.lower() != 'regression':
            raise ValueError('Problem must be either classification or regression')
        self.is_built = False

    def fit(self, X, y, X_val, y_val, use_val=True, epochs=None, batch_size=None, save=False, load=False, sample_weight=None, data_dict=None, use_datasets=True, metric='accuracy'):

        if isinstance(y, list):
            # all_y = pd.concat(y, axis=0).to_numpy().ravel().tolist()
            if all(isinstance(item, pd.DataFrame) for item in y):
                all_y = pd.concat(y, axis=0)
                self.num_classes = len(set(all_y))
            elif all(isinstance(item, np.ndarray) for item in y):
                all_y = np.concatenate(y, axis=0)
                unique_values = np.unique(all_y)
                self.num_classes = unique_values.shape[0]
        elif isinstance(y, pd.DataFrame):
            all_y = y.to_numpy().ravel().tolist()
            self.num_classes = len(set(all_y))
        else:
            all_y = y.ravel().tolist()
            self.num_classes = len(set(all_y))
       
        self.metric = metric

        if epochs is None:
            epochs = self.epochs
        if batch_size is None:
            batch_size = self.batch_size
        if not self.is_built:
            if isinstance(X, list): 
                if all(isinstance(item, pd.DataFrame) for item in X):
                    all_X = pd.concat(X, axis=0).to_numpy()
                elif all(isinstance(item, np.ndarray) for item in X):
                    all_X = np.concatenate(X, axis=0)
            elif isinstance(X, pd.DataFrame):
                all_X = X.to_numpy()
            else:
                all_X = X

            if isinstance(y, list): 
                if all(isinstance(item, pd.DataFrame) for item in y):
                    all_y = pd.concat(y, axis=0).to_numpy().ravel().tolist()
                elif all(isinstance(item, np.ndarray) for item in y):
                    all_y = np.concatenate(y, axis=0).ravel().tolist()
            elif isinstance(y, np.ndarray):
                all_y = y
            else:
                all_y = y.to_numpy()   
            
            self.build(all_X, all_y)

        if len(X) > 0 and not X is None:
            if use_datasets:
                
                if X_val is None and use_val:
                    X_train_lst = []
                    X_val_lst = []
                    y_train_lst = []
                    y_val_lst = []
                    
                    if isinstance(X, pd.DataFrame) and isinstance(y, pd.DataFrame):
                        X_np = X.to_numpy()
                        y_np = y.to_numpy()
                        X_train, X_val, y_train, y_val = train_test_split(X_np, y_np, test_size=self.val_fraction)
                        X_train_lst.append(X_train)
                        X_val_lst.append(X_val)
                        y_train_lst.append(y_train)
                        y_val_lst.append(y_val)
                    elif isinstance(X, np.ndarray) and isinstance(y, np.ndarray):
                        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=self.val_fraction)
                        X_train_lst.append(X_train)
                        X_val_lst.append(X_val)
                        y_train_lst.append(y_train)
                        y_val_lst.append(y_val)
                    elif isinstance(X, list) and isinstance(y, list):
                        for X_, y_ in zip(X, y):
                            X_np = X_
                            y_np = y_
                            X_train, X_val, y_train, y_val = train_test_split(X_np, y_np, test_size=self.val_fraction)

                            X_train_lst.append(X_train)
                            X_val_lst.append(X_val)
                            y_train_lst.append(y_train)
                            y_val_lst.append(y_val)            
                else:
                    X_train_lst, y_train_lst, X_val_lst, y_val_lst = X, y, X_val, y_val
            else:
                print(X_val is None and self.val_fraction * len(X) > 2 and use_val)
                print(self.val_fraction * len(X))
                if X_val is None and self.val_fraction * len(X) > 2 and use_val:
                    if isinstance(X, pd.DataFrame) and isinstance(y, pd.DataFrame):
                        X_np = X.to_numpy()
                        y_np = y.to_numpy()
                        X_train_lst, X_val_lst, y_train_lst, y_val_lst = train_test_split(X_np, y_np, test_size=self.val_fraction)
                        X_train_lst, y_train_lst = X_np, y_np
                    elif isinstance(X, np.ndarray) and isinstance(y, np.ndarray):
                        
                        X_train_lst, X_val_lst, y_train_lst, y_val_lst = train_test_split(X, y, test_size=self.val_fraction)
                        X_train_lst, y_train_lst = X, y
                    elif isinstance(X, list) and isinstance(y, list):
                        X_np = np.array(X)
                        y_np = np.array(y)
                        X_train_lst, X_val_lst, y_train_lst, y_val_lst = train_test_split(X_np, y_np, test_size=self.val_fraction)
                        X_train_lst, y_train_lst = X_np, y_np
                else:
                    if isinstance(X, pd.DataFrame) and isinstance(y, pd.DataFrame):
                        X = X.to_numpy()
                        y = y.to_numpy()
                    if isinstance(X_val, pd.DataFrame) and isinstance(y_val, pd.DataFrame):
                        X_val = X_val.to_numpy()
                        y_val = y_val.to_numpy()
                    X_train_lst, y_train_lst, X_val_lst, y_val_lst = X, y, X_val, y_val

            
            self.training_(X=X_train_lst, y=y_train_lst, X_val=X_val_lst, y_val=y_val_lst, use_val=use_val, max_epochs=epochs, batch_size=batch_size, data_dict=data_dict)

    def build(self, X, y, bias=True, init_=True, data_dict=None):
        self.is_built = True
        if isinstance(y, np.ndarray):
            y = y.ravel().tolist()
        else:
            self.num_classes = len(set(y))
        self.input_dim = X.shape[1]
        self.layers_ = nn.Sequential()

        hidden_dim = self.hidden_layers[0]
        input_layer = nn.Linear(self.input_dim, hidden_dim, bias=bias, device=self.device, dtype=torch.float)
        if init_:
            nn.init.kaiming_uniform_(input_layer.weight, a=np.sqrt(5))

        self.layers_.add_module('linear_0', input_layer)
        self.layers_.add_module('activation_0', nn.ReLU())

        for i, layer_dim in enumerate(self.hidden_layers):
            linear = nn.Linear(hidden_dim, layer_dim, bias=bias,
                               device=self.device, dtype=torch.float)
            hidden_dim = layer_dim
            if init_:
                nn.init.kaiming_uniform_(linear.weight, a=np.sqrt(5))
            self.layers_.add_module(f'linear_{i + 1}', linear)
            self.layers_.add_module(f'activation_{i + 1}', nn.ReLU())
        if self.problem == 'classification':
            out_layer = nn.Linear(hidden_dim, self.num_classes, bias=bias, device=self.device, dtype=torch.float)
        elif self.problem == 'regression':
            out_layer = nn.Linear(hidden_dim, 1, bias=bias, device=self.device, dtype=torch.float)

        if init_:
                nn.init.kaiming_uniform_(out_layer.weight, a=np.sqrt(5))
        
        self.layers_.add_module('out_layer', out_layer)
        if self.problem == 'classification':
            self.layers_.add_module('Sigmoid', nn.Sigmoid())
        elif self.problem == 'regression':
            pass

    def training_(self, X, y, X_val, y_val, use_val, max_epochs, batch_size, data_dict):
        assert len(X)==len(y), 'Input and labels not the same size'
        self.history = {'metrics':[], 'idxs':[], 'keys':[]}
        stop_counter = 0
        best_performance = None

        if self.optimizer.lower() == 'sgd':
            optimiser = torch.optim.SGD(self.layers_.parameters(), lr=self.lr)
        else:
            optimiser = torch.optim.Adam(self.layers_.parameters(), lr=self.lr)

        for epoch in range(max_epochs):
            if self.normalize:
                if isinstance(X, list):
                    # TODO: Image normalisation
                    
                    if self.use_img:
                        for i, x in enumerate(X):
                            shape_ = x.shape
                            # X = scale(X, axis=0, with_mean=True, with_std=True, copy=True)
                            X[i] =  minmax_scale(x.ravel(), feature_range=(0,255)).reshape(shape_)
                    else: 
                        X = [preprocessing.normalize(arr) for arr in X]
                        
                    if X_val is not None:
                        if self.use_img:
                            pass
                        else:
                            X_val = [preprocessing.normalize(arr) for arr in X_val]
                else:
                    X = preprocessing.normalize(X)
                    if X_val is not None:
                        X_val = preprocessing.normalize(X_val)
            
            idxs, val_metrics, keys_lst = self.one_epoch_iter(X=X, y=y, X_val=X_val, y_val=y_val, use_val=use_val, batch_size=batch_size, data_dict=data_dict, optimiser=optimiser)
            self.history['metrics'] = val_metrics
            self.history['idxs'] = idxs
            self.history['keys'] = keys_lst

            if self.early_stop and X_val is not None:
                pass
            

    def one_epoch_iter(self, X, y, X_val, y_val, use_val, batch_size, optimiser, data_dict=None):
        val_metrics = []
        keys_lst = []

        if data_dict is None:
            idxs = np.random.permutation(len(X))
            if isinstance(X_val, np.ndarray) or isinstance(X_val, pd.DataFrame):
                batches = [(idxs[k*batch_size : (k+1)*batch_size], X[k], y[k], X_val, y_val) for k in range(int(np.ceil(len(idxs)/batch_size)))]
            elif isinstance(X_val, list) and isinstance(y_val, list):
                batches = [(idxs[k*batch_size : (k+1)*batch_size], X[k], y[k], X_val[k], y_val[k]) for k in range(int(np.ceil(len(idxs)/batch_size)))]
            else:
                print(type(X_val))
                print(type(y_val))
            
        else:
            idxs = np.random.permutation(len(data_dict.keys()))
            keys_lst = list(data_dict.keys())    
        
            batches = [(keys_lst[int(i)], X[i], y[i], X_val[i], y_val[i]) for i in idxs]
        if self.problem == "classification":
            loss_fn = nn.CrossEntropyLoss().to(self.device)
        elif self.problem == "regression":
            loss_fn = nn.MSELoss()

        for idx, batch in enumerate(batches):
            key_, X_batch, y_batch, X_val_batch, y_val_batch = batch
            self.layers_.train(mode=True)

            X_batch = transform_to_torch(X_batch).to(self.device)
            y_batch = transform_to_torch(y_batch).to(self.device)
            
            X_val_batch = transform_to_torch(X_val_batch).to(self.device)
            y_val_batch = transform_to_torch(y_val_batch).to(self.device)

            y_batch = y_batch.ravel()
            y_val_batch = y_val_batch.ravel()

            y_pred = self.predict(X_batch)
            if self.problem == "classification":
                if len(y_pred.shape) == 2:
                    y_pred_max = torch.argmax(y_pred ,axis=1).type(torch.float)
                else:
                    y_pred_max = torch.argmax(y_pred.reshape(1, -1), axis=1).type(torch.float)
            else:
                y_pred_max = y_pred
                y_batch = y_batch.reshape(-1, 1)
            
            
            loss = loss_fn(y_pred_max, y_batch)
            if self.problem == "classification":
                loss.requires_grad = True
            optimiser.zero_grad()
            self.layers_.train(mode=True)
            loss.backward()
            optimiser.step()

            keys_lst.append(key_)

            if use_val:
                # X_val_batch = transform_to_torch(X).to(self.device)
                # y_val_batch = transform_to_torch(y).to(self.device)
                val_metric = self.validation(X=X_val_batch, y=y_val_batch)
                val_metrics.append(val_metric)

        return idxs, val_metrics, keys_lst

    def validation(self, X, y):
        self.layers_.train(mode=False)
        with torch.no_grad():
            y_pred = self.predict(X)
            y_pred_max = torch.argmax(y_pred ,axis=1).type(torch.float)
            y = y.cpu().detach().numpy()
            y_pred = y_pred_max.cpu().detach().numpy()
            return get_metric(metric=self.metric, y_pred=y_pred, y=y)
        

    def predict(self, X):

        y_pred = self.layers_(X)
        # y_pred = y_pred.argmax(1, keepdim=True)
        return y_pred

class CNN_Model(NN_model):

    def __init__(self, mode_problem='classification', hidden_layers=[100], optimizer='sgd', batch_size=128, max_epoch=100, validation_fraction=0.1, early_stopping=0, address=None, test_batch_size=1000, random_seed=666, lr=0.001, normalize=True, device=None, strides=[2], kernel_sizes=[2], channels=[1], global_averaging=False, dropout=0):

        super().__init__(mode_problem, True, hidden_layers, optimizer, batch_size, max_epoch, validation_fraction, early_stopping, address, test_batch_size, random_seed, lr, normalize, device)
        if strides is None:
            self.strides = [1] * len(kernel_sizes)
        else:
            self.strides = strides

        self.kernel_sizes = kernel_sizes
        self.channels = channels
        assert len(channels)==len(kernel_sizes), 'Invalid channels or kernel_sizes'
        self.global_averaging = global_averaging
        self.dropout = 0
        

    def build(self, X, y, bias=True, init_=True, data_dict=None):
        self.is_built = True
        self.input_dim = X.shape[1:]
        if isinstance(y, np.ndarray):
            y = y.ravel().tolist()
            self.num_classes = len(set(y))
        else:
            self.num_classes = len(set(y))
        
        # self.layers_.add_module('linear_0', input_layer)
        # self.layers_.add_module('activation_0', nn.ReLU())
        # self.layers_ = nn.Sequential()
        # input_layer = nn.Conv2d(self.input_dim, kernel_size=(3, 3),
        #                           stride=(1, 1),
        #                           padding=(1, 1))
        # self.layers_.add_module('layer_0', )
        conv_layers = []
        in_channels = 1 if len(self.input_dim ) == 2 else self.input_dim[0]

        self.layers_ = nn.Sequential()
        for i, (k_size, out_ch, stride) in enumerate(zip(self.kernel_sizes, self.channels, self.strides)):
            conv_layer = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_ch,
                kernel_size=k_size,
                stride=stride,
                device=self.device)
            # We add a 'CW' to the name to mimic the original's weight decay logic
            self.layers_.add_module(f'conv_{i}_CW', conv_layer)
            self.layers_.add_module('activation_{i}', nn.ReLU())

            conv_layers.append(conv_layer)
            conv_layers.append(nn.ReLU)
            in_channels = out_ch
        # self.layers_ = nn.Sequential(*conv_layers)

        # --- Flattening or Pooling ---
        # Calculate the size of the flattened features after conv layers
        with torch.no_grad():
            dummy_input_shape = (1, 1, self.input_dim[0], self.input_dim[1]) if len(self.input_dim) == 2 else (1,) + self.input_dim
            dummy_input = torch.zeros(dummy_input_shape, device=self.device)
            conv_output = self.layers_(dummy_input)
            if self.global_averaging:
                flattened_dim = conv_output.shape[1]
            else:
                flattened_dim = np.prod(conv_output.shape[1:])

        dense_layers = []
        current_dim = flattened_dim
        # linear = nn.Linear(hidden_dim, layer_dim, bias=bias,
        #                        device=self.device, dtype=torch.float)
        self.dense_net = nn.Sequential()
        for i, hidden_layer in enumerate(self.hidden_layers):
            self.dense_net.add_module(f'Dropout_{i}', nn.Dropout(p=self.dropout))
            self.dense_net.add_module(f'Relu_{i}', nn.ReLU())
            self.dense_net.add_module(f'linear_layer_{i}', nn.Linear(current_dim, hidden_layer, bias=False, device=self.device, dtype=torch.float))
            # dense_layers.append(nn.Dropout(p=self.dropout))
            # dense_layers.append(nn.ReLU)
            # linear_layer = nn.Linear(current_dim, hidden_layer, bias=False, device=self.device, dtype=torch.float)
            # self.add_module(f'dense_{i}_DW', linear_layer)
            # dense_layers.append(linear_layer)
            current_dim = hidden_layer
        
        # --- Final Layer ---
        self.final_layer = nn.Linear(current_dim, 1 if self.problem == 'regression' else self.num_classes, device=self.device, dtype=torch.float)


    def predict(self, x):
        # Reshape if input is flat (e.g., MNIST 784 -> 1x28x28)
        if x.dim() == 2:
            side = int(np.sqrt(x.shape[1]))
            x = x.view(-1, 1, side, side)
        
        x = self.layers_(x)
        
        if self.global_averaging:
            # Global average pooling
            x = x.mean(dim=[2, 3])
        else:
            x = x.view(x.size(0), -1) # Flatten
        
        prelogits = self.dense_net(x)
        logits = self.final_layer(prelogits)
        
        if self.problem == 'regression':
            return logits.squeeze(-1)
        return logits