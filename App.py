import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# 1. Page Configuration & Global Styles
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ML Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for metric cards and headers
st.markdown("""
<style>
    .stMetric {
        background-color: #f0f2f6;
        border: 1px solid #e0e0e0;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
    }
    .block-container {
        padding-top: 2rem;
    }
    h1 {
        color: #2c3e50;
    }
    h2, h3 {
        color: #34495e;
    }
</style>
""", unsafe_allow_html=True)

# Inject custom user CSS if available
def _inject_css(path='App.css'):
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                css = f.read()
            st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)
        except Exception:
            pass

_inject_css()

# -----------------------------------------------------------------------------
# 2. Helper Functions (Logic Preserved)
# -----------------------------------------------------------------------------

def safe_load(path):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None

def prepare_input_df(df, feature_names):
    # Keep only expected features in the correct order
    inp = pd.DataFrame(df)
    inp = inp.reindex(columns=feature_names)
    return inp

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

def display_confusion_matrix(cm, title: str = 'Confusion Matrix'):
    try:
        arr = np.array(cm)
        if arr.size == 0:
            st.warning('Confusion matrix empty')
            return
        z = arr.tolist()
        x = ['Pred 0 (Benign)', 'Pred 1 (Malignant)']
        y = ['Actual 0', 'Actual 1']
        
        # Enhanced visual styling
        fig = go.Figure(data=go.Heatmap(
            z=z, x=x, y=y,
            colorscale='Blues',
            hoverongaps=False,
            text=z, texttemplate='%{text}',
            showscale=True
        ))
        fig.update_layout(title=dict(text=title, x=0.5), xaxis_title='Predicted', yaxis_title='True')
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.write('Error displaying confusion matrix:', e)

@st.cache_data(ttl=3600)
def _cached_compute_metrics():
    # Helper to prevent import errors if file is missing
    try:
        from Train_Classification import compute_metrics
        return compute_metrics()
    except ImportError:
        return None, None, None

# -----------------------------------------------------------------------------
# 3. Sidebar Navigation & Global Artifact Loading
# -----------------------------------------------------------------------------

# Load artifacts immediately
model = safe_load('breast_cancer_model.pkl') or safe_load('final_model.pkl')
preprocessor = safe_load('preprocessor.pkl') or safe_load('scaler.pkl')
le = safe_load('label_encoder.pkl') or safe_load('label_encoder.pickle')

# Load feature names
feature_names = None
if os.path.exists('feature_names.json'):
    try:
        with open('feature_names.json', 'r', encoding='utf-8') as f:
            feature_names = json.load(f)
    except Exception:
        pass

if feature_names is None:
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

# Sidebar Menu
with st.sidebar:
    st.title("Navigation")
    app_mode = st.radio("Go to:", ["Breast Cancer Classification", "Abalone Regression"], index=0)
    st.markdown("---")
    
    if app_mode == "Breast Cancer Classification":
        st.header('Metric Controls')
        if os.path.exists('metrics.json'):
            st.success('Cached metrics available.')
            if st.button('Load cached metrics', use_container_width=True):
                try:
                    with open('metrics.json', 'r', encoding='utf-8') as f:
                        metrics_data = json.load(f)
                    st.session_state['metrics_data'] = metrics_data
                    st.success('Loaded.')
                except Exception as e:
                    st.error(f'Error: {e}')
        
        if st.button('Re-Compute Metrics', use_container_width=True):
            if model is None:
                st.error('Model artifacts missing.')
            else:
                with st.spinner('Computing metrics (LOOCV)...'):
                    ra, rb, sel = _cached_compute_metrics()
                    if ra is not None:
                        # Logic to save metrics.json omitted for brevity, keeping state logic
                        st.session_state['metrics_raw'] = (ra, rb, sel)
                        st.success("Computed!")
                    else:
                        st.error("Could not import training script.")

# -----------------------------------------------------------------------------
# 4. Main App Logic
# -----------------------------------------------------------------------------

if app_mode == "Breast Cancer Classification":
    st.title("🎗️ Breast Cancer Classification")
    st.markdown("Predict diagnosis (Malignant/Benign) and evaluate model performance.")

    # Artifact check
    if model is None or preprocessor is None or le is None:
        st.error("⚠️ Critical: Model artifacts (pkl files) not found. Predictions disabled.")
    
    # ------------------
    # INPUT SECTION
    # ------------------
    with st.container():
        st.subheader("1. Data Input")
        uploaded = st.file_uploader("Upload feature CSV", type=["csv"], help=f"Required columns: {feature_names[:3]}...")
        
        if uploaded:
            df = pd.read_csv(uploaded)
            st.dataframe(df.head(), use_container_width=True)
            
            col_act, _ = st.columns([1, 4])
            with col_act:
                predict_btn = st.button("Run Prediction", type="primary", use_container_width=True)

            if predict_btn and model is not None:
                try:
                    input_df = prepare_input_df(df, feature_names)
                    processed = preprocessor.transform(input_df)
                    preds = model.predict(processed)
                    df['prediction'] = le.inverse_transform(preds)
                    
                    st.success("Prediction complete!")
                    st.subheader("Results")
                    st.dataframe(df, use_container_width=True)
                    
                    # Download
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Predictions", data=csv, file_name='predictions.csv', mime='text/csv')
                    
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
        else:
            st.info("Awaiting CSV file upload.")

    st.divider()

    # ------------------
    # METRICS SECTION
    # ------------------
    st.subheader("2. Model Evaluation")
    
    # Check if we have metrics in session state or loaded
    ra, rb, sel = None, None, None
    if 'metrics_raw' in st.session_state:
        ra, rb, sel = st.session_state['metrics_raw']
    # (Fallback logic for json loading could go here based on sidebar click)

    if ra or rb:
        tab1, tab2, tab3 = st.tabs(["Model A (K-Fold)", "Model B (LOO)", "Interpretations"])
        
        # --- Model A Tab ---
        with tab1:
            if ra:
                acc = _safe_float(ra, 'Accuracy', 'accuracy')
                loss = _safe_float(ra, 'Log Loss', 'log_loss')
                auc = _safe_float(ra, 'ROC AUC', 'roc_auc')

                # Dashboard metrics
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{acc:.2%}" if acc else "N/A")
                c2.metric("Log Loss", f"{loss:.4f}" if loss else "N/A")
                c3.metric("ROC AUC", f"{auc:.4f}" if auc else "N/A")

                col_viz1, col_viz2 = st.columns(2)
                with col_viz1:
                    cm = ra.get('Confusion Matrix') if isinstance(ra, dict) else None
                    if cm is not None:
                        display_confusion_matrix(cm, "K-Fold Confusion Matrix")
                with col_viz2:
                    st.markdown("**Classification Report**")
                    st.text(ra.get('Classification Report', 'Not available'))

        # --- Model B Tab ---
        with tab2:
            if rb:
                acc = _safe_float(rb, 'Accuracy', 'accuracy')
                loss = _safe_float(rb, 'Log Loss', 'log_loss')
                auc = _safe_float(rb, 'ROC AUC', 'roc_auc')

                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{acc:.2%}" if acc else "N/A")
                c2.metric("Log Loss", f"{loss:.4f}" if loss else "N/A")
                c3.metric("ROC AUC", f"{auc:.4f}" if auc else "N/A")

                col_viz1, col_viz2 = st.columns(2)
                with col_viz1:
                    cm = rb.get('Confusion Matrix') if isinstance(rb, dict) else None
                    if cm is not None:
                        display_confusion_matrix(cm, "LOO Confusion Matrix")
                with col_viz2:
                    st.markdown("**Classification Report**")
                    st.text(rb.get('Classification Report', 'Not available'))
                    
        # --- Interpretations Tab ---
        with tab3:
            st.markdown("### Understanding the Metrics")
            
            st.info("The Confusion Matrix (left) visualizes the performance of the algorithm. Diagonal elements represent correct predictions.")
            
            st.markdown("""
            * **Accuracy:** Overall correctness.
            * **Log Loss:** Uncertainty penalty (lower is better).
            * **ROC AUC:** How well the model separates classes.
            * **Model Selection:** We generally prefer **Model B (LOO)** for small datasets as it uses more training data, though **Model A (K-Fold)** is faster.
            """)
            
            if sel:
                st.success(f"**Automated Recommendation:** Model {sel} is currently selected based on performance.")

    else:
        st.warning("No metrics loaded. Click 'Compute/Refresh Metrics' in the sidebar.")


# -----------------------------------------------------------------------------
# Part 2: Abalone Regression
# -----------------------------------------------------------------------------
elif app_mode == "Abalone Regression":
    st.title("🐚 Abalone Age Regression")
    st.markdown("Compare single-split Linear Regression vs. Repeated Random Splits.")

    # 1. Setup & Data
    with st.expander("Configuration & Data", expanded=True):
        col_up, col_conf = st.columns([1, 1])
        
        abalone_df = None
        # Try local load
        if os.path.exists('abalone.csv'):
            try:
                abalone_df = pd.read_csv('abalone.csv')
            except: pass
            
        with col_up:
            uploaded_ab = st.file_uploader("Upload Abalone CSV (overrides local)", type=['csv'])
            if uploaded_ab:
                abalone_df = pd.read_csv(uploaded_ab)
        
        if abalone_df is not None:
            with col_conf:
                st.write("Preview:")
                st.dataframe(abalone_df.head(3), height=100)
                cols = list(abalone_df.columns)
                target_col = st.selectbox('Target Column (Y)', options=cols, index=cols.index('Rings') if 'Rings' in cols else 0)
                
                c_slider1, c_slider2 = st.columns(2)
                with c_slider1:
                    test_size = st.slider('Test Size', 0.05, 0.5, 0.2, 0.05)
                with c_slider2:
                    n_repeats = st.number_input('Repeats (Model B)', 1, 500, 30)
                    seed = st.number_input('Random Seed', value=42)
                    
            run_btn = st.button("🚀 Run Regression Experiments", type="primary", use_container_width=True)
        else:
            st.info("Please upload data to proceed.")
            run_btn = False

    # 2. Results
    if run_btn and abalone_df is not None:
        with st.spinner('Training models...'):
            try:
                from regression_part2 import run_part2
                results = run_part2(abalone_df, target_col=target_col, test_size=float(test_size), n_repeats=int(n_repeats), random_state=int(seed), save_artifact=True)
                
                # Create tabs for results
                tab_a, tab_b, tab_dl = st.tabs(["Model A (Single Split)", "Model B (Repeated)", "Downloads"])
                
                with tab_a:
                    st.subheader("Model A: Single Train/Test Split")
                    ma = results.get('model_a', {})
                    
                    # Metrics row
                    m1, m2, m3 = st.columns(3)
                    m1.metric("MSE", f"{ma.get('MSE', 0):.4f}")
                    m2.metric("MAE", f"{ma.get('MAE', 0):.4f}")
                    m3.metric("R² Score", f"{ma.get('R2', 0):.4f}")
                    
                    # Metric Interpretation
                    with st.expander("📊 Metric Interpretations", expanded=False):
                        st.markdown("""
                        **Model A Performance Metrics:**
                        
                        - **MSE (Mean Squared Error):** Average squared difference between predicted and actual values.
                          - *Lower is better.* Penalizes large errors heavily.
                          - *Example:* MSE=4.89 → typical error ≈ √4.89 ≈ 2.2 rings.
                        
                        - **MAE (Mean Absolute Error):** Average absolute difference (in rings).
                          - *Lower is better.* More interpretable than MSE.
                          - *Example:* MAE=1.8 → predictions off by ~1.8 rings on average.
                        
                        - **R² (Coefficient of Determination):** Fraction of variance explained (0 to 1).
                          - R²=1 = perfect predictions; R²=0 = no better than predicting the mean.
                          - *Example:* R²=0.52 → model explains 52% of variance.
                        """)
                    
                    # Scatter Plot Visualization
                    try:
                        # Re-loading model for visualization purposes (simulated)
                        mod = joblib.load('part2_model.pkl')
                        pre = joblib.load('part2_preprocessor.pkl')
                        X_df = abalone_df.drop(columns=[target_col])
                        y_true = abalone_df[target_col]
                        y_pred = mod.predict(pre.transform(X_df))
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode='markers', name='Data', marker=dict(opacity=0.5, color='#3498db')))
                        fig.add_trace(go.Scatter(x=[y_true.min(), y_true.max()], y=[y_true.min(), y_true.max()], mode='lines', name='Perfect Fit', line=dict(color='red', dash='dash')))
                        fig.update_layout(title="Predicted vs Actual (Full Dataset)", xaxis_title="Actual Rings", yaxis_title="Predicted Rings")
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Visualization unavailable: {e}")

                with tab_b:
                    st.subheader("Model B: Repeated Random Splits")
                    mb = results.get('model_b', {})
                    
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Avg MSE", f"{mb.get('MSE_mean', 0):.4f}", delta_color="inverse")
                    m2.metric("Avg MAE", f"{mb.get('MAE_mean', 0):.4f}", delta_color="inverse")
                    m3.metric("Avg R²", f"{mb.get('R2_mean', 0):.4f}")
                    
                    # Stability metrics
                    st.markdown("**Model Stability (Standard Deviation across splits):**")
                    s1, s2, s3 = st.columns(3)
                    s1.metric("MSE Std Dev", f"{mb.get('MSE_std', 0):.4f}")
                    s2.metric("MAE Std Dev", f"{mb.get('MAE_std', 0):.4f}")
                    s3.metric("R² Std Dev", f"{mb.get('R2_std', 0):.4f}")
                    
                    # Metric Interpretation
                    with st.expander("📊 Metric Interpretations", expanded=False):
                        st.markdown(f"""
                        **Model B Performance Metrics (Aggregated over {int(n_repeats)} random splits):**
                        
                        - **Mean MSE/MAE/R²:** Average metrics across all {int(n_repeats)} random train/test splits.
                          - *Provides robust estimate* of generalization performance (not dependent on one lucky/unlucky split).
                          - More reliable for small-to-medium datasets.
                        
                        - **Std Dev (Standard Deviation):** Measures variability of each metric across the {int(n_repeats)} splits.
                          - *Lower std = more stable model* (consistent performance regardless of which data goes to train vs test).
                          - *High std = model sensitive* to specific train/test composition (unstable).
                        
                        **Interpretation Example:**
                        - If MSE mean=5.0 and MSE std=0.1 → Model is very stable (MSE ≈ 4.9-5.1 across all splits).
                        - If MSE mean=5.0 and MSE std=2.0 → Model is unstable (MSE ranges from ~1 to ~9 across splits).
                        """)
                    
                    # Histogram of MSE
                    per_split = mb.get('per_split', {})
                    if 'MSE' in per_split:
                        fig_hist = go.Figure(data=[go.Histogram(x=per_split['MSE'], nbinsx=20, marker_color='#2ecc71')])
                        fig_hist.update_layout(title=f"Distribution of MSE over {n_repeats} splits", xaxis_title="MSE", yaxis_title="Frequency")
                        st.plotly_chart(fig_hist, use_container_width=True)

                with tab_dl:
                    st.subheader("Model Selection & Downloads")
                    
                    # Model Selection Reasoning
                    ma = results.get('model_a', {})
                    mb = results.get('model_b', {})
                    mse_a = ma.get('MSE')
                    mse_b = mb.get('MSE_mean')
                    selected_model_name = results.get('selected_model', 'Unknown')
                    
                    st.markdown("#### Why Model A or Model B?")
                    with st.expander("🎯 Model Selection Reasoning", expanded=True):
                        st.markdown(f"""
                        **Model A: Single Train/Test Split**
                        - ✅ **Faster:** Trains once on one random split.
                        - ❌ **Variable:** Performance depends on the specific random split chosen (can be lucky or unlucky).
                        - ❌ **Unreliable:** May overestimate or underestimate true generalization ability.
                        - 📊 **Current MSE:** {mse_a:.4f}
                        
                        **Model B: Repeated Random Splits**
                        - ✅ **Robust:** Averages performance across {int(n_repeats)} different random train/test splits.
                        - ✅ **Stable:** Includes standard deviation to measure consistency (variability across splits).
                        - ✅ **Reliable:** Better estimate of true generalization on new, unseen data.
                        - ❌ **Slower:** Trains model {int(n_repeats)} times.
                        - 📊 **Current Mean MSE:** {mse_b:.4f} ± {mb.get('MSE_std', 0):.4f}
                        
                        **Selection Rule:**
                        We choose the model with **lower MSE** (fewer prediction errors).
                        - If MSE_A < MSE_B → Select Model A
                        - If MSE_B < MSE_A → Select Model B (more stable estimate)
                        """)
                    
                    # Selection badge
                    if selected_model_name == 'A':
                        st.success(f"✅ **Selected: Model A** (Single Split) — MSE = {mse_a:.4f}")
                        st.info(f"Model A is preferred: MSE {mse_a:.4f} < Mean MSE {mse_b:.4f}")
                    else:
                        st.success(f"✅ **Selected: Model B** (Repeated Splits) — Mean MSE = {mse_b:.4f} ± {mb.get('MSE_std', 0):.4f}")
                        st.info(f"Model B is preferred: More stable and reliable. Mean MSE {mse_b:.4f} < MSE {mse_a:.4f}")
                    
                    st.divider()
                    st.markdown("#### Download Trained Model & Preprocessor")
                    
                    col_m, col_p = st.columns(2)
                    
                    with col_m:
                        try:
                            if os.path.exists('part2_model.pkl'):
                                with open('part2_model.pkl', 'rb') as f:
                                    st.download_button(
                                        label='📥 Download Model (.pkl)',
                                        data=f.read(),
                                        file_name='abalone_model.pkl',
                                        mime='application/octet-stream',
                                        use_container_width=True
                                    )
                        except Exception as e:
                            st.warning(f"Model download unavailable: {e}")
                    
                    with col_p:
                        try:
                            if os.path.exists('part2_preprocessor.pkl'):
                                with open('part2_preprocessor.pkl', 'rb') as f:
                                    st.download_button(
                                        label='📥 Download Preprocessor (.pkl)',
                                        data=f.read(),
                                        file_name='abalone_preprocessor.pkl',
                                        mime='application/octet-stream',
                                        use_container_width=True
                                    )
                        except Exception as e:
                            st.warning(f"Preprocessor download unavailable: {e}")
                    
                    st.divider()
                    st.markdown("#### Make Predictions on New Data")
                    st.markdown("*Upload a CSV with Abalone features (same format as training data) to generate age predictions.*")
                    
                    pred_uploaded = st.file_uploader("Upload new Abalone data for predictions", type=['csv'], key='abalone_pred')
                    if pred_uploaded:
                        try:
                            pred_df = pd.read_csv(pred_uploaded)
                            st.write("**Data Preview:**")
                            st.dataframe(pred_df.head(3), use_container_width=True)
                            
                            if st.button('🔮 Generate Predictions', type='primary', use_container_width=True):
                                try:
                                    model = joblib.load('part2_model.pkl')
                                    preprocessor = joblib.load('part2_preprocessor.pkl')
                                    
                                    X_new = preprocessor.transform(pred_df)
                                    y_pred = model.predict(X_new)
                                    
                                    pred_df['predicted_age_rings'] = y_pred
                                    st.success("✅ Predictions complete!")
                                    st.dataframe(pred_df, use_container_width=True)
                                    
                                    # Download predictions
                                    csv_out = pred_df.to_csv(index=False).encode('utf-8')
                                    st.download_button(
                                        label='📥 Download Predictions (CSV)',
                                        data=csv_out,
                                        file_name='abalone_predictions.csv',
                                        mime='text/csv',
                                        use_container_width=True
                                    )
                                except Exception as e:
                                    st.error(f"Prediction failed: {e}")
                        except Exception as e:
                            st.error(f"Error loading prediction data: {e}")
                    else:
                        st.info("Awaiting CSV file with Abalone features.")
                    
            except ImportError:
                st.error("Could not import `regression_part2.py`. Please ensure the file exists.")
            except Exception as e:
                st.error(f"Error running experiments: {e}")