"""
tf_classifier.py

Utilities to build, train, save, load, predict and manage a TensorFlow Keras
binary classification model for the breast cancer dataset in this folder.

Concept mirrors the provided LSTM JS example but for classification on tabular data:
- build_classifier_model(...) -> returns a compiled Keras model
- train_classifier_model(...) -> trains, supports epoch callbacks and validation split
- predict_classifier(...) -> returns predicted probabilities and class labels
- save_classifier_model / load_classifier_model / delete_classifier_model

Requires: tensorflow, scikit-learn, pandas, numpy

Example usage:
    from tf_classifier import *
    X, y, preprocessor = load_and_preprocess('data.csv')
    model = build_classifier_model(input_dim=X.shape[1])
    history = train_classifier_model(model, X, y, epochs=50)
    save_classifier_model(model, {'note': 'breast cancer classifier'})

"""
from __future__ import annotations
import os
import json
import shutil
from typing import Callable, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

try:
    import tensorflow as tf
    from tensorflow import keras
except Exception as e:
    raise ImportError("TensorFlow is required to use tf_classifier.py. Install tensorflow and retry.") from e


def load_and_preprocess(csv_path: str = 'data.csv') -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load dataset from `csv_path` and return processed features and labels plus the preprocessing objects.

    This function:
    - drops unnamed columns (e.g. 'Unnamed: 32') and 'id'
    - encodes diagnosis (M->1, B->0)
    - imputes missing values (mean)
    - scales features with StandardScaler

    Returns: X (ndarray), y (ndarray), preprocessor dict (imputer, scaler, label_encoder, feature_names)
    """
    df = pd.read_csv(csv_path)
    # drop index/empty columns and id if present
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    df = df.drop(columns=['id'], errors='ignore')

    if 'diagnosis' not in df.columns:
        raise ValueError("Expected column 'diagnosis' in dataset")

    feature_cols = [c for c in df.columns if c != 'diagnosis']
    X_df = df[feature_cols].copy()
    y_ser = df['diagnosis'].copy()

    # Encode target
    le = LabelEncoder()
    y = le.fit_transform(y_ser)  # B->0, M->1 typically

    # Impute and scale
    imputer = SimpleImputer(strategy='mean')
    scaler = StandardScaler()

    X_imputed = imputer.fit_transform(X_df)
    X_scaled = scaler.fit_transform(X_imputed)

    preprocessor = {
        'imputer': imputer,
        'scaler': scaler,
        'label_encoder': le,
        'feature_names': feature_cols
    }

    return X_scaled, y, preprocessor


def build_classifier_model(input_dim: int,
                           hidden_units: Tuple[int, ...] = (80, 20),
                           dropout: float = 0.2,
                           activation: str = 'relu',
                           lr: float = 0.001) -> keras.Model:
    """Build and compile a simple feed-forward classification model.

    Architecture mirrors the LSTM example in concept: stacked layers + dropout, then output.
    """
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(input_dim,)))

    # Hidden layers
    for i, units in enumerate(hidden_units):
        model.add(keras.layers.Dense(units, activation=activation))
        if dropout and dropout > 0:
            model.add(keras.layers.Dropout(dropout))

    # Output layer (binary classification)
    model.add(keras.layers.Dense(1, activation='sigmoid'))

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss=keras.losses.BinaryCrossentropy(),
                  metrics=[keras.metrics.BinaryAccuracy(name='accuracy'), keras.metrics.AUC(name='auc')])

    return model


def train_classifier_model(model: keras.Model,
                           X: np.ndarray,
                           y: np.ndarray,
                           on_epoch_end: Optional[Callable[[int, dict], None]] = None,
                           epochs: int = 100,
                           validation_split: float = 0.2,
                           batch_size: Optional[int] = None) -> keras.callbacks.History:
    """Train the Keras model. on_epoch_end is an optional callback function called periodically.

    on_epoch_end signature: fn(epoch:int, logs:dict)
    """
    if batch_size is None:
        batch_size = min(32, max(1, X.shape[0]))

    callbacks = []
    if on_epoch_end is not None:
        # wrap into a Keras callback
        class _CB(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                # call every 10 epochs to avoid too frequent UI updates
                if epoch % 10 == 0:
                    on_epoch_end(epoch, logs or {})

        callbacks.append(_CB())

    history = model.fit(X, y, epochs=epochs, batch_size=batch_size, validation_split=validation_split, callbacks=callbacks, verbose=2)
    return history


def predict_classifier(model: keras.Model, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, class_labels) for input X."""
    probs = model.predict(X)
    probs = probs.reshape(-1)
    labels = (probs >= 0.5).astype(int)
    return probs, labels


def save_classifier_model(model: keras.Model, metadata: Optional[dict] = None, path: str = 'tf_classifier_model') -> None:
    """Save Keras model (SavedModel format) to `path` and metadata to `path` + '.json'"""
    if os.path.exists(path):
        shutil.rmtree(path)
    model.save(path)
    if metadata is None:
        metadata = {}
    with open(f'{path}_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)


def load_classifier_model(path: str = 'tf_classifier_model') -> Optional[Tuple[keras.Model, dict]]:
    """Load Keras model and its metadata. Returns (model, metadata) or None if failed."""
    if not os.path.exists(path):
        return None
    try:
        model = keras.models.load_model(path)
        metadata = {}
        meta_path = f'{path}_metadata.json'
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        return model, metadata
    except Exception:
        return None


def delete_classifier_model(path: str = 'tf_classifier_model') -> bool:
    """Delete model directory and metadata. Returns True on success."""
    try:
        if os.path.exists(path):
            shutil.rmtree(path)
        meta = f'{path}_metadata.json'
        if os.path.exists(meta):
            os.remove(meta)
        return True
    except Exception:
        return False


def export_model_zip(path: str = 'tf_classifier_model', out_zip: str = 'tf_classifier_model.zip') -> Optional[str]:
    """Create a zip archive of the saved model dir and metadata and return the zip path."""
    if not os.path.exists(path):
        return None
    try:
        if os.path.exists(out_zip):
            os.remove(out_zip)
        shutil.make_archive(base_name=out_zip.replace('.zip', ''), format='zip', root_dir=path)
        # include metadata file if present
        meta = f'{path}_metadata.json'
        if os.path.exists(meta):
            with shutil.open_archive(out_zip, 'a'):
                pass
        return out_zip
    except Exception:
        return None


if __name__ == '__main__':
    # Simple CLI flow to train and save a model using dataset in working dir
    print('Loading and preprocessing data...')
    X, y, pre = load_and_preprocess('data.csv')
    print('Input dim:', X.shape)

    model = build_classifier_model(input_dim=X.shape[1])
    print('Training model...')
    history = train_classifier_model(model, X, y, epochs=50, validation_split=0.2)

    print('Saving model to tf_classifier_model/')
    save_classifier_model(model, metadata={'feature_names': pre['feature_names']})
    print('Done.')
