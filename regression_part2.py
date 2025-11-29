import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
import joblib


def _regression_metrics(y_true, y_pred):
    return {
        'MSE': float(mean_squared_error(y_true, y_pred)),
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'R2': float(r2_score(y_true, y_pred))
    }


def compute_model_a(X, y, test_size=0.2, random_state=None):
    """Model A: single train/test split using LinearRegression.

    Returns metrics dict and the trained model (sklearn LinearRegression).
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = _regression_metrics(y_test, preds)
    return metrics, model


def compute_model_b(X, y, test_size=0.2, n_repeats=30, random_state=None):
    """Model B: repeated random train/test splits. Returns aggregated metrics and per-split metrics list."""
    rng = np.random.RandomState(random_state)
    mse_list = []
    mae_list = []
    r2_list = []
    for i in range(n_repeats):
        rs = None if random_state is None else int(rng.randint(0, 2**31 - 1))
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=rs)
        m = LinearRegression()
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        mse_list.append(float(mean_squared_error(y_te, p)))
        mae_list.append(float(mean_absolute_error(y_te, p)))
        r2_list.append(float(r2_score(y_te, p)))

    metrics = {
        'MSE_mean': float(np.mean(mse_list)),
        'MSE_std': float(np.std(mse_list, ddof=1)),
        'MAE_mean': float(np.mean(mae_list)),
        'MAE_std': float(np.std(mae_list, ddof=1)),
        'R2_mean': float(np.mean(r2_list)),
        'R2_std': float(np.std(r2_list, ddof=1)),
        'per_split': {
            'MSE': mse_list,
            'MAE': mae_list,
            'R2': r2_list
        }
    }
    return metrics


def build_preprocessor(df, categorical_cols=None, numeric_strategy='mean'):
    """Build a ColumnTransformer preprocessor that imputes numerics and one-hot encodes categoricals.

    Returns a fitted ColumnTransformer (must be fit on a DataFrame) and list of numeric/cat columns used.
    """
    if categorical_cols is None:
        # guess categorical columns (object or category dtype)
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # do not include target if present in numeric_cols caller should drop target
    num_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy=numeric_strategy)), ('scaler', StandardScaler())])
    cat_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, numeric_cols),
        ('cat', cat_transformer, categorical_cols)
    ], remainder='drop')
    # fit the preprocessor on the df (caller should pass df without target column)
    preprocessor.fit(df)
    return preprocessor, numeric_cols, categorical_cols


def save_artifacts(model, preprocessor, prefix='part2'):
    try:
        joblib.dump(model, f'{prefix}_model.pkl')
    except Exception:
        pass
    try:
        joblib.dump(preprocessor, f'{prefix}_preprocessor.pkl')
    except Exception:
        pass


def run_part2(df, target_col='Rings', test_size=0.2, n_repeats=30, random_state=42, save_artifact=True):
    """Convenience runner for Part 2 experiments on the provided DataFrame.

    Parameters:
    - df: pandas DataFrame containing features and the target column
    - target_col: name of the regression target (default 'Rings' for Abalone)
    - test_size: test set proportion
    - n_repeats: number of repeated random splits for Model B
    - random_state: RNG seed

    Returns a dict with 'model_a' and 'model_b' metrics and a small summary.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe columns")

    # drop rows with missing target only; keep rows with missing features to impute
    df_clean = df.dropna(subset=[target_col])
    y = df_clean[target_col].values
    X_df = df_clean.drop(columns=[target_col])

    # Build and fit a preprocessor to handle numeric/categorical columns
    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_df)
    X = preprocessor.transform(X_df)

    ma_metrics, ma_model = compute_model_a(X, y, test_size=test_size, random_state=random_state)
    mb_metrics = compute_model_b(X, y, test_size=test_size, n_repeats=n_repeats, random_state=random_state)

    # selection logic: prefer the model with lower MSE (Model B reports mean MSE)
    mse_a = ma_metrics.get('MSE')
    mse_b = mb_metrics.get('MSE_mean')
    selected = 'A' if (mse_a is not None and (mse_b is None or mse_a <= mse_b)) else 'B'

    # Save artifacts if requested
    if save_artifact:
        try:
            # save the Model A trained on the single split's model as an example final model
            save_artifacts(ma_model, preprocessor, prefix='part2')
        except Exception:
            pass

    out = {
        'model_a': ma_metrics,
        'model_b': mb_metrics,
        'n_samples': int(df_clean.shape[0]),
        'n_features': int(X.shape[1]),
        'target': target_col,
        'numeric_columns': numeric_cols,
        'categorical_columns': categorical_cols,
        'test_size': float(test_size),
        'n_repeats': int(n_repeats),
        'selected_model': selected
    }
    # Save a JSON summary to disk for the app to load quickly
    try:
        with open('part2_metrics.json', 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2)
    except Exception:
        pass

    return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run Part 2 regression experiments (Abalone)')
    parser.add_argument('--csv', default='abalone.csv', help='Path to abalone CSV (default: abalone.csv)')
    parser.add_argument('--target', default='Rings', help='Target column name (default: Rings)')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--n_repeats', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    res = run_part2(df, target_col=args.target, test_size=args.test_size, n_repeats=args.n_repeats, random_state=args.seed)
    print(json.dumps(res, indent=2))
