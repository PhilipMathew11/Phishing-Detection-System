"""
Streamlit app for Phishing Website Detection with SHAP explainability

Files this app expects (place in the same folder as this script):
- xgb_model.pkl         (your trained XGBoost model saved via joblib.dump)
- scaler.pkl            (optional - your MinMaxScaler or pipeline; if present it will be used)
- feature_names.pkl     (optional - list of feature names in the exact order used at training)
- background_data.pkl   (optional - small sample DataFrame used as SHAP background)

This updated version includes:
- Robust alignment of incoming feature DataFrame to the model/scaler expected features (fills missing with zeros, drops extras).
- A "Run Test Example" button for one-click testing using a hardcoded sample (edit sample_input to match your feature order if needed).
- Better handling of scaler/pipeline and XGBoost feature name extraction.

NOTE: Replace the basic_url_feature_extractor with your exact notebook extractor for accurate URL -> feature mapping.
"""

import streamlit as st
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
import urllib.parse
import re
import os

st.set_page_config(page_title="Phishing Detection + SHAP", layout="wide")

# ------------------------- Helpers -------------------------

def st_shap(plot, height=None):
    """Render a SHAP plot (HTML/JS) in Streamlit."""
    try:
        shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"
        components.html(shap_html, height=height or 400)
    except Exception as e:
        st.warning("Interactive SHAP plot failed to render. Falling back to static plot.")
        raise


def basic_url_feature_extractor(url):
    parsed = urllib.parse.urlparse(url)
    features = {
        'time_domain_activation': 0,   # placeholder unless you compute real WHOIS data
        'directory_length': len(parsed.path),
        'qty_dot_domain': parsed.netloc.count('.'),
        'ttl_hostname': 0,
        'length_url': len(url),
        'asn_ip': 0,
        'time_domain_expiration': 0,
        'qty_ip_resolved': 0,
        'qty_nameservers': 0,
        'time_response': 0,
        'tls_ssl_certificate': 1 if url.lower().startswith("https") else 0,
        'domain_spf': 0,
        'qty_mx_servers': 0,
        'qty_slash_url': url.count('/'),
        'qty_dot_url': url.count('.'),
        'qty_hyphen_url': url.count('-'),
        'qty_redirects': 0,
        'file_length': len(parsed.path.split('/')[-1]) if parsed.path else 0,
        'qty_vowels_domain': sum(c in "aeiou" for c in parsed.netloc.lower()),
        'domain_length': len(parsed.netloc)
    }
    return features


def align_input_to_expected(input_df, scaler=None, model=None, fill_value=0.0):
    """Align input_df columns to the expected feature names the scaler/model were trained on.
    - Adds missing columns filled with fill_value
    - Drops unexpected columns
    - Reorders columns to match expected order

    The function attempts multiple strategies to discover expected feature names:
    1) scaler.feature_names_in_
    2) model.get_booster().feature_names (XGBoost)
    3) model.feature_names_in_
    4) scaler.n_features_in_ as fallback numeric check
    """
    expected = None
    if scaler is not None and hasattr(scaler, 'feature_names_in_'):
        expected = list(scaler.feature_names_in_)

    if expected is None and model is not None:
        try:
            booster = model.get_booster()
            if hasattr(booster, 'feature_names') and booster.feature_names is not None:
                expected = list(booster.feature_names)
        except Exception:
            pass

    if expected is None and model is not None and hasattr(model, 'feature_names_in_'):
        expected = list(model.feature_names_in_)

    # fallback to scaler.n_features_in_
    if expected is None and scaler is not None and hasattr(scaler, 'n_features_in_'):
        n = scaler.n_features_in_
        if input_df.shape[1] == n:
            return input_df
        else:
            st.warning(f"Cannot determine expected feature names. Scaler expects {n} features; input has {input_df.shape[1]}. Padding/truncating may occur.")
            # pad
            if input_df.shape[1] < n:
                for i in range(n - input_df.shape[1]):
                    input_df[f'pad_{i}'] = fill_value
                return input_df.iloc[:, :n]
            else:
                return input_df.iloc[:, :n]

    if expected is None:
        # last resort, just return input as-is
        st.warning("Could not determine expected feature names from scaler or model. Proceeding with current input columns (this may fail at prediction).")
        return input_df

    # Now we have expected list of names
    # Add missing
    for col in expected:
        if col not in input_df.columns:
            input_df[col] = fill_value
    # Drop extras
    extras = [c for c in input_df.columns if c not in expected]
    if extras:
        input_df = input_df.drop(columns=extras)
    # Reorder
    input_df = input_df[expected]
    return input_df

# ------------------------- Load artifacts -------------------------

@st.cache_resource
def load_model(path='xgb_model.pkl'):
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_resource
def load_scaler(path='scaler.pkl'):
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_resource
def load_feature_names(path='feature_names.pkl'):
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_data
def load_background(path='background_data.pkl'):
    if os.path.exists(path):
        return joblib.load(path)
    return None

model = load_model('xgb_model.pkl')
scaler = load_scaler('scaler.pkl')
feature_names = load_feature_names('feature_names.pkl')
background_df = load_background('background_data.pkl')

best_threshold = 0.5
if os.path.exists("best_threshold.pkl"):
    try:
        best_threshold = joblib.load("best_threshold.pkl")
        st.sidebar.success(f"Loaded optimized threshold: {best_threshold:.3f}")
    except Exception as e:
        st.sidebar.warning(f"Could not load best_threshold.pkl ({e}). Using default 0.5.")


if model is None:
    st.error("Model file 'xgb_model.pkl' not found. Save your trained XGBoost model and put it in the same folder as this app.")
    st.stop()

# ------------------------- UI -------------------------

st.title("🔎 Phishing Website Detection — Demo with SHAP Explainability")
st.markdown("Upload or place the model/scaler/feature files in the same folder as this script.\nIf you trained your model on scaled features, include `scaler.pkl`.")

mode = st.radio("Input mode:", ("Paste URL (use built-in extractor)", "Manual feature inputs (recommended if you have feature_names.pkl)"))

input_df = None

if mode == "Paste URL (use built-in extractor)":
    url_input = st.text_input("Enter the full URL to check:", value="https://example.com")
    if st.button("Extract & Predict"):
        if not url_input:
            st.warning("Please paste a URL.")
        else:
            extracted = basic_url_feature_extractor(url_input)
            if feature_names:
                # Build row following feature_names order; unknown features -> 0
                row = {name: extracted.get(name, 0.0) for name in feature_names}
                input_df = pd.DataFrame([row], columns=feature_names)
                st.info("Extracted features built using available feature_names. If the results look off, replace `basic_url_feature_extractor` with your notebook extractor that matches the trained features.")
            else:
                # Use whatever extractor returned (may not align with training features)
                input_df = pd.DataFrame([extracted])
                st.warning("No feature_names.pkl found. The built-in extractor will produce a small set of basic features — ensure these match the features your model expects or use Manual mode.")

else:  # Manual feature inputs
    if feature_names is None:
        st.warning("No 'feature_names.pkl' found. Please place it in this folder or use Paste URL mode.\nYou can also manually type comma-separated feature names to create inputs.")
        custom = st.text_area("(Optional) Enter comma-separated feature names to create inputs:", value="")
        if custom.strip():
            feature_names = [c.strip() for c in custom.split(',') if c.strip()]
    if feature_names:
        st.subheader("Enter feature values (numeric)")
        inputs = {}
        cols = st.columns(2)
        for i, fname in enumerate(feature_names):
            with cols[i % 2]:
                inputs[fname] = st.number_input(fname, value=0.0, format="%.6f")
        if st.button("Predict"):
            input_df = pd.DataFrame([inputs], columns=feature_names)
    else:
        st.info("No feature names available yet. Place 'feature_names.pkl' (a list of feature column names in training order) in the folder or use the URL extractor mode.")

# ------------------------- Quick test button -------------------------

st.markdown("---")
if st.button("Run Test Example"):
    # EDIT THIS sample_input to match your model's training feature order and count
    # This is a placeholder 20-feature vector example — replace with correct values and length
    sample_input = np.array([[1, 85, 4, 2, 0, 12, 1, 1, 0, 0.25, 0.40, 0.30,
                               1, 0, 0, 0, 0, 0, 2, 3]])
    try:
        if scaler is not None:
            sample_scaled = scaler.transform(sample_input)
        else:
            sample_scaled = sample_input
        sample_pred = model.predict(sample_scaled)[0]
        sample_prob = model.predict_proba(sample_scaled)[0][1]
        st.success(f"Test Example Prediction: {'Phishing' if sample_pred==1 else 'Legitimate'} (prob={sample_prob:.4f})")
    except Exception as e:
        st.error(f"Test example failed: {e}")

# ------------------------- Prediction & SHAP -------------------------

if input_df is not None:
    st.subheader("Input features (preview)")
    st.dataframe(input_df)

    # Align to expected features
    input_df = align_input_to_expected(input_df, scaler=scaler, model=model, fill_value=0.0)

    # Keep a copy of display features (before scaling) for SHAP display
    X_display = input_df.copy()

    # Scaling if scaler available
    try:
        if scaler is not None:
            # If scaler is part of a pipeline, it may expect numpy input with no column names. We already aligned names above.
            X_proc_arr = scaler.transform(input_df)
            X_proc = pd.DataFrame(X_proc_arr, columns=input_df.columns)
        else:
            X_proc = input_df.copy()
    except Exception as e:
        st.error(f"Error applying scaler: {e}")
        st.stop()

    # ------------------------- Prediction + Threshold -------------------------
    try:
        proba = model.predict_proba(X_proc)[:, 1]
    except Exception as e:
        st.error(f"Prediction failed (likely a feature mismatch). Error: {e}")
        st.stop()

    # Decision threshold (default = best_threshold)
    threshold = st.slider(
        "Decision threshold for Phishing classification",
        0.0, 1.0, float(best_threshold), 0.01,
        help="Adjust this to change the cutoff probability for labeling a site as phishing."
    )


    # Apply threshold
    pred_label = "Phishing" if proba[0] > threshold else "Legitimate"

    # Display result
    confidence = abs(proba[0] - threshold)

    if pred_label == "Phishing":
        st.error(
            f"### 🚨 Prediction: **{pred_label}** — Probability = **{proba[0]:.4f}**"
            f"  \n*(Threshold = {threshold:.3f}, Confidence = {confidence:.3f})*"
        )
    else:
        st.success(
            f"### ✅ Prediction: **{pred_label}** — Probability = **{proba[0]:.4f}**"
            f"  \n*(Threshold = {threshold:.3f}, Confidence = {confidence:.3f})*"
        )



    # SHAP explainability
    st.markdown("---")
    st.subheader("🔍 SHAP Explainability")

    # Create explainer (cached)
    @st.cache_resource
    def get_explainer(_model):
        return shap.TreeExplainer(_model)

    explainer = get_explainer(model)

    # Prepare background for global explanations
    if background_df is None:
        background_for_shap = X_proc
    else:
        if scaler is not None:
            try:
                background_for_shap = pd.DataFrame(scaler.transform(background_df), columns=background_df.columns)
            except Exception:
                background_for_shap = background_df.copy()
        else:
            background_for_shap = background_df.copy()

    # ------------------------- Robust SHAP computation & plotting (replace existing block) -------------------------
    import numpy as np
    import matplotlib.pyplot as plt

    # Ensure X_proc is a DataFrame with the correct columns (we set that earlier)
    if isinstance(X_proc, np.ndarray):
        X_proc_df = pd.DataFrame(X_proc, columns=input_df.columns)
    else:
        X_proc_df = X_proc.copy()

    # Compute SHAP values with robust handling for different SHAP versions/APIs
    shap_values = None
    shap_exp = None
    try:
        shap_exp = explainer(X_proc_df)
        shap_values = getattr(shap_exp, "values", shap_exp)
        shap_data = getattr(shap_exp, "data", X_proc_df.values)
    except Exception:
        try:
            shap_values = explainer.shap_values(X_proc_df)
            shap_data = X_proc_df
        except Exception as e:
            st.warning(f"Could not compute SHAP values: {e}")
            shap_values = None
            shap_data = X_proc_df

    if shap_values is None:
        st.info("SHAP values not available for this input.")
    else:
        sv = None
        if isinstance(shap_values, list):
            if len(shap_values) >= 2:
                sv = np.array(shap_values[1])
            else:
                sv = np.array(shap_values[0])
        else:
            arr = np.array(shap_values)
            if arr.ndim == 3:
                try:
                    sv = arr[:, 1, :]
                except Exception:
                    sv = arr[:, 0, :]
            elif arr.ndim == 2:
                sv = arr
            else:
                sv = arr.reshape(arr.shape[0], -1)

        try:
            df_plot = pd.DataFrame(shap_data, columns=X_display.columns)
        except Exception:
            df_plot = X_display.copy()

        # --- Global SHAP summary (beeswarm / violin) ---
        st.markdown("**Global feature importance (summary)**")
        try:
            fig = plt.figure(figsize=(8, 10))
            shap.summary_plot(sv, df_plot, show=False)
            st.pyplot(fig)
            plt.close(fig)
        except Exception as e:
            st.warning(f"Global SHAP plot failed: {e}")
            try:
                expl_for_plot = shap.Explanation(values=sv, data=df_plot)
                fig2 = shap.plots.beeswarm(expl_for_plot, show=False)
                st.pyplot(fig2)
            except Exception as e2:
                st.warning(f"Alternative SHAP plotting failed: {e2}")

        # --- Debug: Top Feature Contributions (table) ---
        try:
            contribs = pd.Series(sv[0], index=df_plot.columns).sort_values(ascending=False)
            st.markdown("#### 🔍 Top 10 Positive Contributions (push toward Phishing):")
            st.dataframe(contribs.head(10))
            st.markdown("#### 🛡️ Top 10 Negative Contributions (push toward Legitimate):")
            st.dataframe(contribs.tail(10))
        except Exception as e:
            st.warning(f"Could not create contribution tables: {e}")

        # --- Local (per-sample) explanation: force plot ---
        st.markdown("**Local explanation (this sample)**")
        try:
            shap.initjs()
            expected_val = getattr(explainer, "expected_value", getattr(shap_exp, "base_values", None))
            if expected_val is None:
                force_plot = shap.force_plot(explainer.expected_value, sv[0], df_plot.iloc[0])
            else:
                force_plot = shap.force_plot(expected_val, sv[0], df_plot.iloc[0])

            try:
                st_shap(force_plot, height=450)
            except Exception:
                fig2 = plt.figure(figsize=(10, 3))
                shap.summary_plot(sv[0], df_plot.iloc[[0]], plot_type="bar", show=False)
                st.pyplot(fig2)
                plt.close(fig2)
        except Exception as e:
            st.warning(f"Local SHAP visualization failed: {e}")
            try:
                contribs_abs = pd.Series(np.abs(sv[0]), index=df_plot.columns).sort_values(ascending=False)
                st.bar_chart(contribs_abs.head(20))
            except Exception:
                st.info("Could not produce a local SHAP plot.")
                
    
