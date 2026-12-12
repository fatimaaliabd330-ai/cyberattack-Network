import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="إطار ذكي لتصنيف الهجمات السيبرانية (UNSW-NB15)", layout="wide"
)
st.title("إطار ذكي لتصنيف الهجمات السيبرانية (UNSW-NB15)")
st.caption("تصنيف حركة الشبكة إلى 10 فئات باستخدام نموذج XGBoost")


@st.cache_resource
def load_artifacts():
  return joblib.load("unsw_nb15_xgb_multiclass.joblib")


data = load_artifacts()
model = data["model"]
classes = data["classes"]
feat_cols = data["feature_columns"]

uploaded_file = st.file_uploader("ارفع ملف CSV لبيانات الشبكة", type=["csv"])

if uploaded_file is not None:
  df_input = pd.read_csv(uploaded_file)

  X = df_input.reindex(columns=feat_cols, fill_value=0).copy()
  for col in X.select_dtypes(include=["object", "category"]).columns:
    X[col] = X[col].astype("category").cat.codes

  preds = model.predict(X).ravel()
  labels = [
      classes[int(p)] if int(p) < len(classes) else str(int(p)) for p in preds
  ]

  result_df = pd.DataFrame(
      {"Row": range(1, len(labels) + 1), "Predicted_Class": labels}
  )

  st.subheader("ملخص النتائج")
  st.write(result_df["Predicted_Class"].value_counts())

  st.subheader("تفاصيل التصنيف")
  st.dataframe(result_df, use_container_width=True)
    
