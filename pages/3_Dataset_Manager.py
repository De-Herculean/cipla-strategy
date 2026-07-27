from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.data_loader import (
    dataset_summary, validate_dataset, replace_dataset, merge_dataset,
    append_dataset, save_dataset,
)

st.set_page_config(page_title="Dataset Manager — Cipla Strategy Copilot", page_icon="📁", layout="wide")
init_session_state()
render_sidebar_status()

st.title("📁 Dataset Manager")

df = st.session_state.raw_dataset
if df is None:
    st.warning("No dataset currently loaded.")
else:
    summary = dataset_summary(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{summary['rows']:,}")
    c2.metric("Columns", summary["columns"])
    c3.metric("Missing values", f"{summary['total_missing_values']:,}")
    c4.metric("Unique companies", summary["companies"])

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Column types")
        st.dataframe(pd.DataFrame(list(summary["column_types"].items()), columns=["Column", "Type"]),
                     use_container_width=True, height=300)
    with col_b:
        st.subheader("Missing values by column")
        missing_df = pd.DataFrame(list(summary["missing_pct_by_column"].items()), columns=["Column", "Missing %"])
        missing_df = missing_df[missing_df["Missing %"] > 0].sort_values("Missing %", ascending=False)
        if missing_df.empty:
            st.success("No missing values detected.")
        else:
            st.dataframe(missing_df, use_container_width=True, height=300)

    st.divider()
    st.subheader("Preview Dataset")
    st.dataframe(df.head(50), use_container_width=True, height=350)

st.divider()
st.subheader("Load a new dataset")
st.caption("Upload an Excel/CSV file shaped like the Cardiac dataset (same key columns) to Replace, Merge, or Append.")

uploaded = st.file_uploader("Upload dataset", type=["xlsx", "xls", "csv"])
mode = st.radio("Action", ["Replace Dataset", "Merge Dataset", "Append Dataset"], horizontal=True)

if uploaded is not None and st.button("Apply", type="primary"):
    try:
        if uploaded.name.lower().endswith(".csv"):
            new_df = pd.read_csv(uploaded)
        else:
            new_df = pd.read_excel(uploaded)

        validation = validate_dataset(new_df)
        if not validation["is_valid"]:
            st.warning(f"Uploaded dataset is missing expected columns: {validation['missing_required_columns']}. Proceeding anyway — some agents may be limited.")

        if mode == "Replace Dataset":
            result_df = replace_dataset(new_df)
        elif mode == "Merge Dataset":
            result_df = merge_dataset(df, new_df) if df is not None else new_df
        else:
            result_df = append_dataset(df, new_df) if df is not None else new_df

        st.session_state.raw_dataset = result_df
        st.session_state.dataset_loaded = True
        save_dataset(result_df)

        st.session_state.activity_log.add(
            "system", f"Dataset updated via '{mode}' — new shape {result_df.shape}",
        )
        st.success(f"Dataset updated via {mode}. New shape: {result_df.shape[0]:,} rows × {result_df.shape[1]} columns.")
        st.rerun()
    except Exception as e:
        st.error(f"Failed to process uploaded dataset: {e}")
