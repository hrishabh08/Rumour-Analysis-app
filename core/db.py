# core/db.py
import os
import pyodbc
from typing import Dict

# from core.logger import logger

# Try to get Streamlit secrets if available (nice for running from the app).
try:
    import streamlit as st  # type: ignore

    _SECRETS = st.secrets.get("db", {}) if hasattr(st, "secrets") else {}
except Exception:
    st = None  # not running under Streamlit
    _SECRETS = {}


def _get_cfg() -> Dict[str, str]:
    """Return DB config dict (secrets override env)."""
    cfg = {}
    cfg.update(_SECRETS or {})

    cfg["driver"] = cfg.get(
        "driver", os.getenv("DB_DRIVER", "ODBC Driver 18 for SQL Server")
    )
    cfg["server"] = cfg.get("server", os.getenv("DB_SERVER", "(localdb)\\MSSQLLocalDB"))
    cfg["database"] = cfg.get("database", os.getenv("DB_NAME", "master"))
    cfg["trusted_connection"] = cfg.get(
        "trusted_connection", os.getenv("DB_TRUSTED", "yes")
    )
    cfg["username"] = cfg.get("username", os.getenv("DB_USER", ""))
    cfg["password"] = cfg.get("password", os.getenv("DB_PASSWORD", ""))
    cfg["encrypt"] = cfg.get("encrypt", os.getenv("DB_ENCRYPT", "no"))
    cfg["trust_server_certificate"] = cfg.get(
        "trust_server_certificate", os.getenv("DB_TRUST_CERT", "yes")
    )

    return cfg


def get_connection():
    """Create and return a new pyodbc connection using configured driver and server."""
    cfg = _get_cfg()
    driver = cfg["driver"]
    server = cfg["server"]
    database = cfg["database"]

    # interpret trusted flag leniently
    trusted = str(cfg.get("trusted_connection", "no")).lower() in ("yes", "true", "1")

    try:
        if trusted:
            conn_str = (
                f"DRIVER={{{driver}}};"
                f"SERVER={server};"
                f"DATABASE={database};"
                f"Trusted_Connection=yes;"
                f"TrustServerCertificate={cfg.get('trust_server_certificate','yes')};"
            )
        else:
            # SQL auth
            conn_str = (
                f"DRIVER={{{driver}}};"
                f"SERVER={server};"
                f"DATABASE={database};"
                f"UID={cfg['username']};PWD={cfg['password']};"
                f"Encrypt={cfg.get('encrypt','yes')};"
                f"TrustServerCertificate={cfg.get('trust_server_certificate','yes')};"
            )

        # logger.debug("Connecting to DB with connection string: %s", conn_str)
        return pyodbc.connect(conn_str)
    except Exception:
        # logger.exception("Database connection error")
        raise


def init_db():
    """
    Initialize database schema:
    - users (kept for auth)
    - tdatasetmaster
    - tdatasetData
    - trumourpoints
    """
    create_statements = [
        # users (unchanged)
        """
        IF NOT EXISTS (
            SELECT * FROM sys.objects
            WHERE object_id = OBJECT_ID(N'[dbo].[users]') AND type in (N'U')
        )
        BEGIN
            CREATE TABLE [dbo].[users](
                [id] INT IDENTITY(1,1) PRIMARY KEY,
                [username] NVARCHAR(100) NOT NULL UNIQUE,
                [email] NVARCHAR(255) NOT NULL UNIQUE,
                [password_hash] VARBINARY(512) NULL,
                [password_salt] VARBINARY(128) NULL,
                [created_at] DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
            );
        END
        """,
        # tdatasetmaster (master dataset meta)
        """
        IF NOT EXISTS (
            SELECT * FROM sys.objects
            WHERE object_id = OBJECT_ID(N'[dbo].[tdatasetmaster]') AND type in (N'U')
        )
        BEGIN
            CREATE TABLE [dbo].[tdatasetmaster](
                [id] INT IDENTITY(1,1) PRIMARY KEY,
                [name] NVARCHAR(200) NOT NULL,
                [description] NVARCHAR(1000) NULL,
                [dateofcreation] DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
            );
        END
        """,
        # tdatasetData (edges / from -> to)
        """
        IF NOT EXISTS (
            SELECT * FROM sys.objects
            WHERE object_id = OBJECT_ID(N'[dbo].[tdatasetData]') AND type in (N'U')
        )
        BEGIN
            CREATE TABLE [dbo].[tdatasetData](
                [id] INT IDENTITY(1,1) PRIMARY KEY,
                [dataset_id] INT NOT NULL,
                [from_node] NVARCHAR(255) NOT NULL,
                [to_node] NVARCHAR(255) NOT NULL,
                CONSTRAINT FK_tdatasetData_tdatasetmaster
                    FOREIGN KEY (dataset_id) REFERENCES [dbo].[tdatasetmaster](id) ON DELETE CASCADE
            );
        END
        """,
        # trumourpoints (rumour nodes for a dataset)
        """
        IF NOT EXISTS (
            SELECT * FROM sys.objects
            WHERE object_id = OBJECT_ID(N'[dbo].[trumourpoints]') AND type in (N'U')
        )
        BEGIN
            CREATE TABLE [dbo].[trumourpoints](
                [id] INT IDENTITY(1,1) PRIMARY KEY,
                [dataset_id] INT NOT NULL,
                [rumour_node] NVARCHAR(255) NOT NULL,
                CONSTRAINT FK_trumourpoints_tdatasetmaster
                    FOREIGN KEY (dataset_id) REFERENCES [dbo].[tdatasetmaster](id) ON DELETE CASCADE
            );
        END
        """,
    ]

    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        for stmt in create_statements:
            # logger.debug("Executing DDL:\n%s", stmt.strip()[:200])  # log a portion
            cur.execute(stmt)
        conn.commit()
        # logger.info("Database initialization completed (tdatasetmaster, tdatasetData, trumourpoints).")
    except Exception:
        # logger.exception("init_db failed")
        raise
    finally:
        try:
            if conn:
                conn.close()
        except Exception:
            # logger.exception("Failed to close DB connection in init_db")
            print(1)
