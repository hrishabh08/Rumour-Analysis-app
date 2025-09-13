import streamlit as st
from core import auth


def auth_page():
    try:
        tab1, tab2 = st.tabs(["Login", "Register"])

        with tab1:
            st.subheader("Login")
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            if st.button("Login"):
                success, result = auth.authenticate_user(username, password)
                if success:
                    st.session_state.auth_status = "logged_in"
                    st.session_state.user_id = result
                    st.success("Login successful!")
                    st.experimental_rerun()
                else:
                    st.error(result)

        with tab2:
            st.subheader("Register")
            new_user = st.text_input("Username", key="reg_user")
            new_email = st.text_input("Email", key="reg_email")
            new_pass = st.text_input("Password", type="password", key="reg_pass")
            if st.button("Register"):
                success, msg = auth.register_user(new_user, new_email, new_pass)
                if success:
                    st.success(msg)
                else:
                    st.error(msg)
    except Exception as e:
        st.error(f"Auth UI error: {e}")
