import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier

from model import CNN_Model, NN_model

# Model types that are trained with PyTorch and support the single-step SGD utility of C-DaSh (Eq. 3)
TORCH_MODEL_TYPES = {'MLP_Class', 'MLP'}
SUPPORTED_MODEL_TYPES = {'logistic', 'Tree', 'RandomForest', 'MLP_Regression', 'MLP_Class', 'MLP'}


def align_direction(v1, v2):
    v1_norm = v1 / np.linalg.norm(v1)
    v2_norm = v2 / np.linalg.norm(v2)
    cos_angle = np.dot(v1_norm, v2_norm)
    return v1_norm, v2_norm, cos_angle


def align_vectors_kabsch(A, B):
    A = A / np.linalg.norm(A)
    B = B / np.linalg.norm(B)
    H = np.outer(A, B)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)
    return R @ A, R


def angle_between(v1, v2):
    v1_u = v1 / np.linalg.norm(v1)
    v2_u = v2 / np.linalg.norm(v2)
    cos_theta = np.dot(v1_u, v2_u)
    return np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))


def _hidden_tuple(hidden_layer_size):
    if hidden_layer_size is None or hidden_layer_size == 0:
        return (100,)
    if isinstance(hidden_layer_size, int):
        return (hidden_layer_size,)
    return tuple(hidden_layer_size)


def create_model(model_type, problem='classification', max_epochs=1, batch_size=1, lr=0.001, val_frac=0.1,
                 hidden_layer_size=(20,), use_img=False, use_NN=True, num_classes=None):
    """Create the learning algorithm A.

    ``MLP_Class`` (alias ``MLP``) returns a PyTorch model (``NN_model`` for tabular data and ``CNN_Model`` for
    images) when ``use_NN`` is True; it works for classification and regression depending on ``problem``.
    The other model types are scikit-learn estimators.
    """
    if model_type == 'logistic':
        return LogisticRegression(n_jobs=2, max_iter=3000, random_state=666)
    if model_type == 'Tree':
        return DecisionTreeClassifier(random_state=666)
    if model_type == 'RandomForest':
        return RandomForestClassifier(n_estimators=100, random_state=666)
    if model_type == 'MLP_Regression':
        return MLPRegressor(hidden_layer_sizes=_hidden_tuple(hidden_layer_size), activation='relu', solver='sgd',
                            learning_rate_init=lr, warm_start=False, max_iter=5000, early_stopping=False)
    if model_type in TORCH_MODEL_TYPES:
        hidden = list(_hidden_tuple(hidden_layer_size))
        if use_img:
            return CNN_Model(mode_problem=problem, batch_size=batch_size, max_epoch=max_epochs,
                             validation_fraction=val_frac, optimizer='sgd', lr=lr, hidden_layers=hidden,
                             early_stopping=0, normalize=True, num_of_classes=num_classes)
        if use_NN:
            return NN_model(mode_problem=problem, batch_size=batch_size, max_epoch=max_epochs, lr=lr,
                            validation_fraction=val_frac, optimizer='sgd', hidden_layers=hidden,
                            num_of_classes=num_classes)
        if problem == 'regression':
            return MLPRegressor(hidden_layer_sizes=tuple(hidden), activation='relu', solver='sgd',
                                learning_rate_init=lr, max_iter=max(max_epochs, 200), early_stopping=False)
        return MLPClassifier(hidden_layer_sizes=tuple(hidden), activation='relu', solver='sgd',
                             learning_rate_init=lr, warm_start=False, max_iter=max(max_epochs, 200),
                             early_stopping=False, learning_rate='adaptive')
    raise ValueError(f'Unknown model_type {model_type!r}; choose one of {sorted(SUPPORTED_MODEL_TYPES)}')


def calculate_error(mem):
    """Convergence (truncation) criterion of Ghorbani & Zou (2019).

    ``mem`` has one row per sample (marginal-contribution vector) and one column per chunk.  The error is the
    maximum, over the last 100 running means, of the mean relative change w.r.t. the latest running mean.
    """
    mem = np.asarray(mem)
    if mem.ndim != 2 or len(mem) <= 15:
        return 1.0
    all_vals = (np.cumsum(mem, 0) / np.reshape(np.arange(1, len(mem) + 1), (-1, 1)))[-100:]
    errors = np.mean(np.abs(all_vals - all_vals[-1:]) / (np.abs(all_vals[-1:]) + 1e-12), -1)
    return np.max(errors)


def scale_to_grid(vectors, bits):
    """Scale every dimension of ``vectors`` to the integer grid [0, 2**bits - 1] used by the Hilbert curve."""
    max_val = np.max(vectors, axis=0)
    min_val = np.min(vectors, axis=0)
    scaled = (vectors - min_val) / (max_val - min_val + 1e-9)
    scaled *= (2 ** bits - 1)
    return np.floor(scaled).astype(int)
