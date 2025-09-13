import os
import streamlit as st

UPLOAD_DIR = "uploaded_datasets"


def save_uploaded_file(file, dataset_id, file_type):
    try:
        dataset_dir = os.path.join(UPLOAD_DIR, str(dataset_id))
        os.makedirs(dataset_dir, exist_ok=True)

        file_path = os.path.join(dataset_dir, f"{file_type}_{file.name}")
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())

        return file_path
    except Exception as e:
        st.error(f"File upload error: {e}")
        return None
