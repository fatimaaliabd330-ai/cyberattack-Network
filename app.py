import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cyberattack Classifier - UNSW-NB15", layout="wide")
st.title("إطار ذكي لتصنيف الهجمات السيبرانية (UNSW-NB15)")
st.caption("نموذج XGBoost لتصنيف حركة الشبكة إلى 10 فئات")

@st.cache_resource
def load_artifact(path="unsw_nb15_xgb_multiclass.joblib"):
    return joblib.load(path)

def preprocess_input(df_raw: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    df = df_raw.copy()
    for col in ["id", "label", "attack_cat"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    cat_cols = [c for c in artifact.get("cat_features", []) if c in df.columns]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=False)
    return df.reindex(columns=artifact["feature_columns"], fill_value=0)

try:
    artifact = load_artifact()
    model = artifact["model"]
    classes = artifact["classes"]

    uploaded_file = st.file_uploader("ارفع ملف CSV لبيانات الشبكة", type=["csv"])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        st.dataframe(raw_df.head(10), use_container_width=True)

        X_ready = preprocess_input(raw_df, artifact)
        preds = model.predict(X_ready)
        probs = model.predict_proba(X_ready)

        pred_labels = [classes[int(i)] for i in preds]
        confidences = [float(np.max(probs[idx])) for idx in range(len(preds))]

        out_df = raw_df.copy()
        out_df["Predicted_Attack_Category"] = pred_labels
        out_df["Confidence"] = np.round(confidences, 4)

        st.dataframe(out_df[["Predicted_Attack_Category", "Confidence"]].head(25), use_container_width=True)
        st.bar_chart(pd.Series(pred_labels).value_counts())
    else:
        st.info("ارفع ملف CSV لتجربة التصنيف.")
except FileNotFoundError:
    st.error("الملف unsw_nb15_xgb_multiclass.joblib غير موجود بجانب app.py.")
    
