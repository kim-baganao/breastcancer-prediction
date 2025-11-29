import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json
import plotly.graph_objects as go

# Inject custom CSS if available
def _inject_css(path='App.css'):
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                css = f.read()
            st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)
        except Exception:
            pass

_inject_css()

# Helper to load artifacts with graceful errors
def safe_load(path):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None

# Try primary artifact names used by training
model = safe_load('breast_cancer_model.pkl') or safe_load('final_model.pkl')
preprocessor = safe_load('preprocessor.pkl') or safe_load('scaler.pkl')
le = safe_load('label_encoder.pkl') or safe_load('label_encoder.pickle')

if model is None or preprocessor is None or le is None:
    st.warning("Saved model artifacts not found or corrupted. Predictions will be disabled until artifacts are generated. You can still preview the dataset.")

# Load feature names saved during training (preferred)
feature_names = None
if os.path.exists('feature_names.json'):
    try:
        with open('feature_names.json', 'r', encoding='utf-8') as f:
            feature_names = json.load(f)
    except Exception:
        feature_names = None

if feature_names is None:
    # Fallback generic list
    feature_names = [
        'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 
        'smoothness_mean', 'compactness_mean', 'concavity_mean', 
        'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
        'radius_se', 'texture_se', 'perimeter_se', 'area_se', 
        'smoothness_se', 'compactness_se', 'concavity_se', 
        'concave points_se', 'symmetry_se', 'fractal_dimension_se',
        'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
        'smoothness_worst', 'compactness_worst', 'concavity_worst',
        'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
    ]

# Helpers

def prepare_input_df(df):
    inp = pd.DataFrame(df)
    inp = inp.reindex(columns=feature_names)
    return inp


def display_confusion_matrix(cm, title: str = 'Confusion Matrix'):
    try:
        arr = np.array(cm)
        if arr.size == 0:
            st.write('Confusion matrix empty')
            return
        z = arr.tolist()
        x = ['Pred 0', 'Pred 1']
        y = ['Actual 0', 'Actual 1']
        fig = go.Figure(data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale='Blues',
            hoverongaps=False,
            text=z,
            texttemplate='%{text}',
            showscale=True
        ))
        fig.update_layout(title=title, xaxis_title='Predicted label', yaxis_title='True label')
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.write('Error displaying confusion matrix:', e)


def _safe_float(d, *keys):
    for k in keys:
        if isinstance(d, dict) and k in d:
            try:
                return float(d[k])
            except Exception:
                try:
                    return float(np.asarray(d[k]).item())
                except Exception:
                    return None
    return None


def display_metric_interpretations():
    st.subheader('Performance Metric Interpretations')
    with st.expander('Click to expand metric explanations'):
        st.write("""
**Accuracy**: Proportion of correct predictions (both TP and TN) out of all predictions.

**Log Loss (Logarithmic Loss)**: Penalizes confident incorrect predictions heavily.

**Confusion Matrix**: 2×2 table showing TP/TN/FP/FN.

**Classification Report**: Precision, recall, F1, support.

**Area Under ROC Curve (AUC)**: Overall discriminative ability across thresholds.
        """)


def display_model_selection_reasoning():
    st.subheader('Model Selection & Reasoning')
    with st.expander('Click to see model selection reasoning'):
        st.write("""
**Model A (K-Fold Cross-Validation)** — stable, efficient.

**Model B (Leave-One-Out Cross-Validation)** — low bias, expensive.

Selection Logic: prefer lower MSE / practical tradeoffs.
        """)

# Cached metrics computation wrapper
@st.cache_data(ttl=3600)
def _cached_compute_metrics():
    from Train_Classification import compute_metrics
    return compute_metrics()

# Create tabs
tabs = st.tabs(["Part 1 — Breast Cancer", "Part 2 — Abalone Regression"])
tab1, tab2 = tabs

# Part 1 UI
with tab1:
    st.markdown('<div class="original-section">', unsafe_allow_html=True)
    st.title("Breast Cancer Classification App")
    st.write("Upload a CSV to run predictions and inspect metrics.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"]) 

    # Sidebar metrics controls
    st.sidebar.header('Metrics')
    if os.path.exists('metrics.json'):
        st.sidebar.write('Cached metrics found.')
        if st.sidebar.button('Load cached metrics'):
            try:
                with open('metrics.json', 'r', encoding='utf-8') as f:
                    metrics = json.load(f)
                st.sidebar.success('Loaded cached metrics.')
            except Exception as e:
                st.sidebar.error(f'Could not load metrics.json: {e}')

    if st.sidebar.button('Compute / Refresh Metrics'):
        if model is None:
            st.sidebar.error('Model artifacts missing — cannot compute metrics. Run training first.')
        else:
            with st.spinner('Computing metrics (this may take a while for LOOCV)...'):
                try:
                    ra, rb, sel = _cached_compute_metrics()
                    try:
                        out = {
                            'model_a': {
                                'Accuracy': float(ra['Accuracy']),
                                'Log Loss': float(ra['Log Loss']),
                                'ROC AUC': float(ra['ROC AUC']),
                                'Confusion Matrix': ra['Confusion Matrix'].tolist(),
                                'Classification Report': ra['Classification Report']
                            },
                            'model_b': {
                                'Accuracy': float(rb['Accuracy']),
                                'Log Loss': float(rb['Log Loss']),
                                'ROC AUC': float(rb['ROC AUC']),
                                'Confusion Matrix': rb['Confusion Matrix'].tolist(),
                                'Classification Report': rb['Classification Report']
                            },
                            'selected_model': sel
                        }
                        with open('metrics.json', 'w', encoding='utf-8') as f:
                            json.dump(out, f, indent=2)
                        st.sidebar.success('Metrics computed and saved to metrics.json')
                    except Exception:
                        st.sidebar.warning('Computed metrics but failed to save metrics.json')
                except Exception as e:
                    st.sidebar.error(f'Error during metrics computation: {e}')

    if uploaded:
        st.subheader("Uploaded File Preview")
        df = pd.read_csv(uploaded)
        input_df = prepare_input_df(df)
        st.write(df.head())

        if st.button("Predict on Uploaded Data"):
            try:
                processed = preprocessor.transform(input_df)
                preds = model.predict(processed)
                df['prediction'] = le.inverse_transform(preds)
                st.subheader("Predictions")
                st.write(df)

                try:
                    csv_bytes = df.to_csv(index=False).encode('utf-8')
                    st.download_button('Download predictions CSV', data=csv_bytes, file_name='predictions.csv')
                except Exception:
                    pass

                try:
                    ra, rb, sel = _cached_compute_metrics()
                    st.subheader('MODEL A RESULTS (K-FOLD)')
                    acc_a = _safe_float(ra, 'Accuracy', 'accuracy')
                    ll_a = _safe_float(ra, 'Log Loss', 'LogLoss', 'log_loss', 'loss')
                    roc_a = _safe_float(ra, 'ROC AUC', 'ROC_AUC', 'roc_auc', 'AUC', 'auc')
                    st.write(f"Accuracy: {acc_a:.4f}" if acc_a is not None else "Accuracy: N/A")
                    st.write(f"Log Loss: {ll_a:.4f}" if ll_a is not None else "Log Loss: N/A")
                    st.write(f"ROC AUC: {roc_a:.4f}" if roc_a is not None else "ROC AUC: N/A")
                    cm_a = ra.get('Confusion Matrix') if isinstance(ra, dict) else None
                    if cm_a is None:
                        cm_a = ra.get('confusion_matrix') if isinstance(ra, dict) else None
                    if cm_a is not None:
                        display_confusion_matrix(cm_a, title='K-Fold Confusion Matrix')
                    st.subheader('K-Fold Classification Report')
                    st.text(ra.get('Classification Report') if isinstance(ra, dict) else str(ra))

                    st.subheader('MODEL B RESULTS (LOOCV)')
                    acc_b = _safe_float(rb, 'Accuracy', 'accuracy')
                    ll_b = _safe_float(rb, 'Log Loss', 'LogLoss', 'log_loss', 'loss')
                    roc_b = _safe_float(rb, 'ROC AUC', 'ROC_AUC', 'roc_auc', 'AUC', 'auc')
                    st.write(f"Accuracy: {acc_b:.4f}" if acc_b is not None else "Accuracy: N/A")
                    st.write(f"Log Loss: {ll_b:.4f}" if ll_b is not None else "Log Loss: N/A")
                    st.write(f"ROC AUC: {roc_b:.4f}" if roc_b is not None else "ROC AUC: N/A")
                    cm_b = rb.get('Confusion Matrix') if isinstance(rb, dict) else None
                    if cm_b is None:
                        cm_b = rb.get('confusion_matrix') if isinstance(rb, dict) else None
                    if cm_b is not None:
                        display_confusion_matrix(cm_b, title='LOO Confusion Matrix')
                    st.subheader('LOO Classification Report')
                    st.text(rb.get('Classification Report') if isinstance(rb, dict) else str(rb))

                    st.subheader('SELECTED MODEL')
                    st.write(f"**Selected: Model {sel}**")
                    if sel == 'A':
                        st.write("Model A (K-Fold) selected for its computational efficiency and stable cross-validation performance.")
                    else:
                        st.write("Model B (LOO) selected for superior generalization performance despite higher computational cost.")

                    display_metric_interpretations()
                    display_model_selection_reasoning()

                    try:
                        with open('final_model.pkl', 'rb') as f:
                            model_bytes = f.read()
                        st.download_button(
                            label='Download Trained Model (final_model.pkl)',
                            data=model_bytes,
                            file_name='final_model.pkl',
                            mime='application/octet-stream'
                        )
                        st.info('This is the trained logistic regression model saved after training on all data. Use with the corresponding scaler and label encoder for predictions.')
                    except Exception:
                        st.warning('Model file not available for download.')
                except Exception as e:
                    st.warning(f"Could not compute/display cross-validation metrics: {e}")

            except Exception as e:
                st.error(f"Error processing uploaded file: {e}")
    else:
        st.info("Please upload a CSV file containing the required feature columns. After upload, click 'Predict on Uploaded Data' to run predictions and view model metrics.")
        st.markdown('**Expected feature columns:**')
        st.write(feature_names)
    st.markdown('</div>', unsafe_allow_html=True)

# Part 2 UI
with tab2:
    st.markdown('<div class="forecast-section">', unsafe_allow_html=True)
    st.header('Part 2 — Abalone Regression (Linear Regression)')
    st.write('This section runs two regression experiments on the Abalone dataset:')
    st.write('- Model A: Linear Regression with a single train/test split')
    st.write('- Model B: Linear Regression with repeated random train/test splits (aggregation)')

    # Try to locate a local `abalone.csv` or allow upload
    abalone_path = 'abalone.csv'
    abalone_df = None
    if os.path.exists(abalone_path):
        try:
            abalone_df = pd.read_csv(abalone_path)
            st.success('Found local `abalone.csv`')
        except Exception:
            abalone_df = None

    abalone_upload = st.file_uploader('(Optional) Upload Abalone CSV (overrides local file)', type=['csv'], key='abalone_upload')
    if abalone_upload is not None:
        try:
            abalone_df = pd.read_csv(abalone_upload)
        except Exception as e:
            st.error(f'Could not read uploaded file: {e}')

    if abalone_df is None:
        st.info('No Abalone dataset available. Place `abalone.csv` in the repo or upload one above to run Part 2.')
    else:
        st.subheader('Abalone dataset preview')
        st.write(abalone_df.head())

        # default target choice (Abalone common target is 'Rings')
        cols = list(abalone_df.columns)
        default_target = 'Rings' if 'Rings' in cols else cols[-1]
        target_col = st.selectbox('Select target column for regression', options=cols, index=cols.index(default_target) if default_target in cols else 0)

        test_size = st.slider('Test set fraction (for both models)', min_value=0.05, max_value=0.5, value=0.2, step=0.05)
        n_repeats = st.number_input('Number of repeats for Model B (repeated random splits)', min_value=1, max_value=500, value=30)
        seed = st.number_input('Random seed (integer)', value=42)

        if st.button('Run Part 2 Experiments'):
            with st.spinner('Running Part 2 experiments...'):
                try:
                    from regression_part2 import run_part2
                    results = run_part2(abalone_df, target_col=target_col, test_size=float(test_size), n_repeats=int(n_repeats), random_state=int(seed), save_artifact=True)

                    st.subheader('Model A (Single Train/Test Split)')
                    ma = results.get('model_a', {})
                    st.write(ma)

                    st.subheader('Model B (Repeated Random Splits) — Aggregated Metrics')
                    mb = results.get('model_b', {})
                    # show mean/std where available
                    agg = {
                        'MSE mean': mb.get('MSE_mean'),
                        'MSE std': mb.get('MSE_std'),
                        'MAE mean': mb.get('MAE_mean'),
                        'MAE std': mb.get('MAE_std'),
                        'R2 mean': mb.get('R2_mean'),
                        'R2 std': mb.get('R2_std')
                    }
                    st.write(agg)

                    # Show histogram for per-split MSE if present
                    try:
                        per = mb.get('per_split', {})
                        if per and 'MSE' in per:
                            fig = go.Figure()
                            fig.add_trace(go.Histogram(x=per['MSE'], nbinsx=25, name='MSE'))
                            fig.update_layout(title='Distribution of per-split MSE (Model B)', xaxis_title='MSE')
                            st.plotly_chart(fig, use_container_width=True)
                    except Exception:
                        pass

                    # Scatter plot: true vs predicted for Model A (if possible)
                    try:
                        # try to load saved preprocessor and model for plotting example predictions
                        pre = joblib.load('part2_preprocessor.pkl') if os.path.exists('part2_preprocessor.pkl') else None
                        mod = joblib.load('part2_model.pkl') if os.path.exists('part2_model.pkl') else None
                        if pre is not None and mod is not None:
                            X_df = abalone_df.drop(columns=[target_col]).copy()
                            X_proc = pre.transform(X_df)
                            preds = mod.predict(X_proc)
                            fig2 = go.Figure()
                            fig2.add_trace(go.Scatter(x=abalone_df[target_col], y=preds, mode='markers', name='Predicted'))
                            fig2.add_trace(go.Scatter(x=abalone_df[target_col], y=abalone_df[target_col], mode='lines', name='Ideal', line=dict(color='black')))
                            fig2.update_layout(title='True vs Predicted (Model A on full data using saved Model A)', xaxis_title='True target', yaxis_title='Predicted')
                            st.plotly_chart(fig2, use_container_width=True)
                    except Exception:
                        pass

                    # Interpretations
                    st.subheader('Regression Metric Interpretations')
                    with st.expander('Click to expand metric explanations'):
                        st.write('''
                        **Mean Squared Error (MSE)**: Average squared difference between estimated and actual values. Lower is better.

                        **Mean Absolute Error (MAE)**: Average absolute difference between predictions and actuals. Lower is better.

                        **R-squared (R²)**: Proportion of variance explained by the model. Ranges from -∞ to 1; higher is better.
                        ''')

                    # Selected model and download
                    sel = results.get('selected_model')
                    st.subheader('Selected Model')
                    st.write(f"Selected: Model {sel}")
                    try:
                        if sel == 'A' and os.path.exists('part2_model.pkl'):
                            with open('part2_model.pkl', 'rb') as f:
                                b = f.read()
                            st.download_button('Download selected model (part2_model.pkl)', data=b, file_name='part2_model.pkl')
                        if os.path.exists('part2_preprocessor.pkl'):
                            with open('part2_preprocessor.pkl', 'rb') as f:
                                pbytes = f.read()
                            st.download_button('Download preprocessor (part2_preprocessor.pkl)', data=pbytes, file_name='part2_preprocessor.pkl')
                    except Exception:
                        st.warning('Could not provide download for artifacts.')

                    # Allow downloading results JSON
                    try:
                        json_bytes = json.dumps(results, indent=2).encode('utf-8')
                        st.download_button('Download Part 2 results (JSON)', data=json_bytes, file_name='part2_metrics.json')
                    except Exception:
                        pass

                except Exception as e:
                    st.error(f'Error running Part 2 experiments: {e}')
    st.markdown('</div>', unsafe_allow_html=True)
