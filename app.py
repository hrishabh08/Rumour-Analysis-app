import streamlit as st
from core import db
from modules import auth_ui, dataset_ui, gnn_ui

# ✅ Must be first Streamlit command


try:
    # --- Initialize Database ---
    try:
        db.init_db()
    except Exception as db_err:
        st.error(f"Database initialization failed: {db_err}")
        st.stop()

    # --- Session State Setup ---
    if "auth_status" not in st.session_state:
        st.session_state.auth_status = None

    # --- Main Navigation ---
    if st.session_state.auth_status == "logged_in":
        try:
            page = st.sidebar.radio(
                "Navigation",
                ["Dataset Management", "My Datasets", "Predict Spread", "Logout"],
            )

            if page == "Dataset Management":
                dataset_ui.create_dataset()

            elif page == "My Datasets":
                dataset_ui.list_datasets()

            elif page == "Predict Spread":
                gnn_ui.show_predict_page()

            elif page == "Logout":
                st.session_state.auth_status = None
                st.experimental_rerun()

        except Exception as nav_err:
            st.error(f"Navigation error: {nav_err}")

    else:
        try:
            auth_ui.auth_page()
        except Exception as auth_err:
            st.error(f"Authentication error: {auth_err}")

except Exception as e:
    st.error(f"Unexpected error: {e}")
