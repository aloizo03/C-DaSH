from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestClassifier

from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from model import CNN_Model, NN_model
import numpy as np

from CNN_Test_model import Cnn_Model_3Layers

def align_direction(v1, v2):
    # Normalize both vectors
    v1_norm = v1 / np.linalg.norm(v1)
    v2_norm = v2 / np.linalg.norm(v2)

    # Dot product gives cosine of the angle
    cos_angle = np.dot(v1_norm, v2_norm)

    return v1_norm, v2_norm, cos_angle  # Aligned in direction

def align_vectors_kabsch(A, B):
    A = A / np.linalg.norm(A)
    B = B / np.linalg.norm(B)
    
    # Create a covariance matrix (outer product)
    H = np.outer(A, B)
    
    # Singular Value Decomposition
    U, S, Vt = np.linalg.svd(H)
    
    # Rotation matrix
    R = np.dot(Vt.T, U.T)
    
    # Rotate A to align with B
    A_rotated = R @ A
    
    return A_rotated, R

def angle_between(v1, v2):
    v1_u = v1 / np.linalg.norm(v1)
    v2_u = v2 / np.linalg.norm(v2)
    cos_theta = np.dot(v1_u, v2_u)
    angle = np.arccos(np.clip(cos_theta, -1.0, 1.0))  # radians
    return np.degrees(angle)

def create_model(model_type, problem, max_epochs, batch_size, lr, val_frac, hidden_layer_size=(20,), use_img=False, use_NN=True, num_classes=10):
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
            model = CNN_Model(mode_problem=problem, 
                                batch_size=batch_size, 
                                max_epoch=max_epochs, 
                                validation_fraction=val_frac, 
                                optimizer='sgd', 
                                address=None, 
                                hidden_layers=hidden_layer_size, 
                                early_stopping=0, 
                                normalize=False,
                                num_of_classes=num_classes)
        else:
            if use_NN:
               model =  NN_model(mode_problem=problem, batch_size=batch_size, max_epoch=max_epochs,
                                            lr=lr, validation_fraction=val_frac, optimizer='sgd', address=None, 
                                            hidden_layers=hidden_layer_size,
                                            num_of_classes=num_classes)
            else:
                model = MLPClassifier(hidden_layer_sizes=hidden_layer_size,
                                    activation='relu',
                                    solver='sgd',
                                    learning_rate_init=lr,
                                    warm_start=False,
                                    max_iter=max_epochs,
                                    early_stopping=False, 
                                    learning_rate='adaptive')

    return model

def calculate_error(error_):
    if len(error_) <= 15:
        return 1.0
    
    all_vals = (np.cumsum(error_, 0)/np.reshape(np.arange(1, len(error_)+1), (-1,1)))[-100:]
    errors = np.mean(np.abs(all_vals[-100:] - all_vals[-1:])/(np.abs(all_vals[-1:]) + 1e-12), -1)
    return np.max(errors)


def scale_to_grid(vectors, bits):
    max_val = np.max(vectors, axis=0)
    min_val = np.min(vectors, axis=0)
    scaled = (vectors - min_val) / (max_val - min_val + 1e-9)
    scaled *= (2 ** bits - 1)
    return np.floor(scaled).astype(int)
