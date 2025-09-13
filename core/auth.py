import hashlib, os, hmac
import streamlit as st
from core import db


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    pwd_hash = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100000)
    return salt.hex() + pwd_hash.hex()


def verify_password(stored_password: str, provided_password: str) -> bool:
    try:
        salt = bytes.fromhex(stored_password[:32])
        stored_hash = stored_password[32:]
        pwd_hash = hashlib.pbkdf2_hmac(
            "sha256", provided_password.encode(), salt, 100000
        )
        return hmac.compare_digest(stored_hash, pwd_hash.hex())
    except Exception:
        return False


def register_user(username, email, password):
    try:
        conn = db.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id FROM users WHERE username=? OR email=?", (username, email)
        )
        if cursor.fetchone():
            conn.close()
            return False, "Username or email already exists."

        pwd_hash = hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
            (username, email, pwd_hash),
        )
        conn.commit()
        conn.close()
        return True, "Registration successful."
    except Exception as e:
        return False, f"Registration failed: {e}"


def authenticate_user(username, password):
    try:
        conn = db.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, password_hash FROM users WHERE username=?", (username,)
        )
        row = cursor.fetchone()
        conn.close()

        if row and verify_password(row[1], password):
            return True, row[0]
        return False, "Invalid username or password."
    except Exception as e:
        return False, f"Authentication failed: {e}"
