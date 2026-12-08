import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn import preprocessing

from utils import concat_parts, get_metric, is_lower_better, to_numpy


def default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def infer_num_classes(y):
    """Number of output units for class labels encoded as 0..K-1 (falls back to the number of unique labels)."""
    y = to_numpy(y).ravel()
    try:
        y_num = y.astype(np.float64)
        if np.all(y_num >= 0) and np.all(np.mod(y_num, 1) == 0):
            return int(y_num.max()) + 1
    except (TypeError, ValueError):
        pass
    return len(np.unique(y))


class NN_model(nn.Module):
    """Multi-layer perceptron trained with SGD (the learning algorithm A of C-DaSh).

    Besides a classic ``fit`` / ``predict`` interface it exposes the primitives needed by C-DaSh:
    ``get_state`` / ``set_state`` (model checkpoints w_j), ``sgd_step`` (one gradient update, Eq. 3)
    and ``score`` (the performance metric M on a validation set).
    """

    def __init__(self, mode_problem='classification', use_img=False, hidden_layers=[100], optimizer='sgd',
                 batch_size=128, max_epoch=100, validation_fraction=0.1, early_stopping=15, address=None,
                 test_batch_size=1000, random_seed=666, lr=0.001, num_of_classes=None, normalize=True, device=None):
        super().__init__()
        self.problem = mode_problem.lower()
        if self.problem not in ('classification', 'regression'):
            raise ValueError('Problem must be either classification or regression')
        self.hidden_layers = list(hidden_layers) if hidden_layers else [100]
        self.optimizer = optimizer
        self.lr = lr
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.epochs = max_epoch
        self.val_fraction = validation_fraction
        self.early_stop = early_stopping
        self.address = address
        self.random_seed = random_seed
        self.normalize = normalize
        self.use_img = use_img
        self.num_classes = num_of_classes
        self.metric = 'accuracy' if self.problem == 'classification' else 'mse'
        self.device = default_device() if device is None else torch.device(device)
        self.history = {'metrics': [], 'idxs': [], 'keys': []}
        self.is_built = False

    # data helpers
    def _preprocess_np(self, X):
        X = to_numpy(X).astype(np.float32)
        if self.normalize and X.ndim == 2 and len(X) > 0:
            X = preprocessing.normalize(X).astype(np.float32)
        return X

    def _to_tensor(self, X):
        if isinstance(X, torch.Tensor):
            return X.to(self.device, dtype=torch.float)
        return torch.as_tensor(self._preprocess_np(X), dtype=torch.float, device=self.device)

    def _targets(self, y):
        y = to_numpy(y).ravel()
        if self.problem == 'classification':
            return torch.as_tensor(y.astype(np.int64), dtype=torch.long, device=self.device)
        return torch.as_tensor(y.astype(np.float32), dtype=torch.float, device=self.device)

    # network
    def build(self, X, y=None, bias=True, init_=True, data_dict=None):
        X = self._preprocess_np(X)
        if self.problem == 'classification' and self.num_classes is None:
            if y is None:
                raise ValueError('num_of_classes is unknown: pass y to build()')
            self.num_classes = infer_num_classes(y)
        self.input_dim = X.shape[1]
        self.layers_ = nn.Sequential()
        dims = [self.input_dim] + self.hidden_layers
        for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
            linear = nn.Linear(d_in, d_out, bias=bias)
            if init_:
                nn.init.kaiming_uniform_(linear.weight, a=np.sqrt(5))
            self.layers_.add_module(f'linear_{i}', linear)
            self.layers_.add_module(f'activation_{i}', nn.ReLU())
        out_layer = nn.Linear(dims[-1], 1 if self.problem == 'regression' else self.num_classes, bias=bias)
        if init_:
            nn.init.kaiming_uniform_(out_layer.weight, a=np.sqrt(5))
        self.layers_.add_module('out_layer', out_layer)
        self.to(self.device)
        self.is_built = True

    def forward(self, X):
        out = self.layers_(X)
        if self.problem == 'regression':
            return out.squeeze(-1)
        return out

    def predict(self, X):
        """Raw network output (logits for classification). Accepts tensors, numpy arrays or DataFrames."""
        return self.forward(self._to_tensor(X))

    def predict_labels(self, X):
        """Predicted class labels (classification) or values (regression) as a numpy array."""
        self.eval()
        with torch.no_grad():
            out = self.predict(X)
        if self.problem == 'classification':
            return out.argmax(dim=1).cpu().numpy()
        return out.cpu().numpy()

    def _loss(self, out, y_t, reduction='mean'):
        if self.problem == 'classification':
            return nn.functional.cross_entropy(out, y_t, reduction=reduction)
        return nn.functional.mse_loss(out, y_t, reduction=reduction)

    # C-DaSh primitives
    def get_state(self):
        return copy.deepcopy(self.state_dict())

    def set_state(self, state):
        self.load_state_dict(state)

    def sgd_step(self, X, y, lr=None, reduction='sum'):
        """One SGD update on all tuples of Z = (X, y) (Eq. 3 of the paper): w <- w - lr * sum_{x in Z} grad L(w, x).

        ``reduction='sum'`` follows Eq. 3 (the per-tuple gradients are summed, so the step grows with |Z|);
        ``reduction='mean'`` uses the gradient of the mean loss instead.
        """
        if not self.is_built:
            self.build(X, y)
        self.train()
        self.zero_grad()
        loss = self._loss(self.predict(X), self._targets(y), reduction=reduction)
        loss.backward()
        step = self.lr if lr is None else lr
        with torch.no_grad():
            for p in self.parameters():
                if p.grad is not None:
                    p -= step * p.grad
        return float(loss.detach().cpu())

    def score(self, X, y, metric=None):
        return get_metric(metric=metric or self.metric, y_pred=self.predict_labels(X), y=y)

    # classic training
    def fit(self, X, y, X_val=None, y_val=None, use_val=True, epochs=None, batch_size=None, metric=None,
            show_progr=False, **kwargs):
        """Mini-batch SGD for ``epochs`` epochs. Lists of chunks are concatenated.

        If (X_val, y_val) is given and ``use_val`` is True, ``history['metrics']`` holds the validation metric
        after every epoch and early stopping (``early_stopping`` epochs without improvement) is applied.
        """
        if isinstance(X, list):
            X = concat_parts(X)
        if isinstance(y, list):
            y = concat_parts(y)
        if isinstance(X_val, list):
            X_val = concat_parts(X_val)
        if isinstance(y_val, list):
            y_val = concat_parts(y_val)
        if metric is not None:
            self.metric = metric
        epochs = self.epochs if epochs is None else epochs
        batch_size = self.batch_size if batch_size is None else batch_size
        if not self.is_built:
            self.build(X, y)

        X_t, y_t = self._to_tensor(X), self._targets(y)
        has_val = use_val and X_val is not None and y_val is not None and len(X_val) > 0
        if self.optimizer.lower() == 'sgd':
            optimiser = torch.optim.SGD(self.parameters(), lr=self.lr)
        else:
            optimiser = torch.optim.Adam(self.parameters(), lr=self.lr)
        lower_better = is_lower_better(self.metric)
        best, stop_counter = (np.inf if lower_better else -np.inf), 0
        self.history = {'metrics': [], 'idxs': [], 'keys': []}

        for epoch in range(epochs):
            self.train()
            perm = torch.randperm(len(X_t), device=self.device)
            for start in range(0, len(X_t), batch_size):
                idx = perm[start:start + batch_size]
                optimiser.zero_grad()
                loss = self._loss(self.forward(X_t[idx]), y_t[idx])
                loss.backward()
                optimiser.step()
            if has_val:
                current = self.score(X_val, y_val)
                self.history['metrics'].append(current)
                improved = current < best if lower_better else current > best
                if improved:
                    best, stop_counter = current, 0
                else:
                    stop_counter += 1
                    if 0 < self.early_stop < stop_counter:
                        break
                if show_progr and epoch % 10 == 0:
                    print(f'Epoch {epoch}/{epochs}, validation {self.metric}: {current}, best: {best}')
        return self


class CNN_Model(NN_model):
    """Small convolutional network for image chunks. Accepts NHWC (OpenCV) or NCHW images."""

    def __init__(self, mode_problem='classification', hidden_layers=[100], optimizer='sgd', batch_size=128,
                 max_epoch=100, validation_fraction=0.1, early_stopping=0, address=None, test_batch_size=1000,
                 random_seed=666, lr=0.001, normalize=True, device=None, strides=[2], kernel_sizes=[2],
                 channels=[1], global_averaging=False, dropout=0, num_of_classes=None):
        super().__init__(mode_problem, True, hidden_layers, optimizer, batch_size, max_epoch, validation_fraction,
                         early_stopping, address, test_batch_size, random_seed, lr, num_of_classes, normalize, device)
        self.strides = [1] * len(kernel_sizes) if strides is None else strides
        self.kernel_sizes = kernel_sizes
        self.channels = channels
        assert len(channels) == len(kernel_sizes) == len(self.strides), 'Invalid channels, kernel_sizes or strides'
        self.global_averaging = global_averaging
        self.dropout = dropout

    def _preprocess_np(self, X):
        X = to_numpy(X).astype(np.float32)
        if self.normalize:
            X = X / 255.0
        if X.ndim == 2:                       # flattened square gray images, e.g. MNIST 784 -> 1x28x28
            side = int(np.sqrt(X.shape[1]))
            X = X.reshape(-1, 1, side, side)
        elif X.ndim == 3:                     # (N, H, W) gray images
            X = X[:, None, :, :]
        elif X.ndim == 4 and X.shape[-1] in (1, 3, 4) and X.shape[1] not in (1, 3, 4):
            X = X.transpose(0, 3, 1, 2)       # NHWC (cv2.imread) -> NCHW (PyTorch)
        return np.ascontiguousarray(X)

    def build(self, X, y=None, bias=True, init_=True, data_dict=None):
        X = self._preprocess_np(X)
        if self.problem == 'classification' and self.num_classes is None:
            if y is None:
                raise ValueError('num_of_classes is unknown: pass y to build()')
            self.num_classes = infer_num_classes(y)
        self.input_dim = X.shape[1:]
        in_channels = self.input_dim[0]
        self.layers_ = nn.Sequential()
        for i, (k_size, out_ch, stride) in enumerate(zip(self.kernel_sizes, self.channels, self.strides)):
            conv_layer = nn.Conv2d(in_channels=in_channels, out_channels=out_ch, kernel_size=k_size, stride=stride)
            if init_:
                nn.init.kaiming_uniform_(conv_layer.weight, a=np.sqrt(5))
            self.layers_.add_module(f'conv_{i}_CW', conv_layer)
            self.layers_.add_module(f'activation_{i}', nn.ReLU())
            in_channels = out_ch
        with torch.no_grad():
            conv_output = self.layers_(torch.zeros((1,) + tuple(self.input_dim)))
            flattened_dim = conv_output.shape[1] if self.global_averaging else int(np.prod(conv_output.shape[1:]))

        self.dense_net = nn.Sequential()
        current_dim = flattened_dim
        for i, hidden_layer in enumerate(self.hidden_layers):
            if self.dropout:
                self.dense_net.add_module(f'Dropout_{i}', nn.Dropout(p=self.dropout))
            self.dense_net.add_module(f'linear_layer_{i}', nn.Linear(current_dim, hidden_layer, bias=False))
            self.dense_net.add_module(f'Relu_{i}', nn.ReLU())
            current_dim = hidden_layer
        self.final_layer = nn.Linear(current_dim, 1 if self.problem == 'regression' else self.num_classes)
        self.to(self.device)
        self.is_built = True

    def forward(self, X):
        X = self.layers_(X)
        X = X.mean(dim=[2, 3]) if self.global_averaging else X.reshape(X.size(0), -1)
        logits = self.final_layer(self.dense_net(X))
        if self.problem == 'regression':
            return logits.squeeze(-1)
        return logits
