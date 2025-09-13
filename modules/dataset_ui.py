import streamlit as st
import pandas as pd
from core.db import get_connection

# from core.logger import logger


def create_dataset():
    st.header("📂 Create New Dataset")

    name = st.text_input("Dataset Name")
    description = st.text_area("Description")

    edges_file = st.file_uploader("Upload Edges File (CSV)", type=["csv"])
    rumour_file = st.file_uploader("Upload Rumour Nodes File (CSV)", type=["csv"])

    if st.button("Save Dataset"):
        if not name:
            st.error("Dataset name is required.")
            return
        if not edges_file or not rumour_file:
            st.error("Please upload both edges and rumour nodes files.")
            return

        try:
            # Load CSVs without relying on column names
            edges_df = pd.read_csv(edges_file)
            rumour_df = pd.read_csv(rumour_file)

            st.success(f"✅ Dataset loaded successfully!")
            if edges_df.shape[1] < 2:
                st.error(
                    "Edges file must have at least 2 columns (from_node, to_node)."
                )
                return
            if rumour_df.shape[1] < 1:
                st.error("Rumour nodes file must have at least 1 column.")
                return

            # Rename columns for internal use
            edges_df = edges_df.rename(
                columns={
                    edges_df.columns[0]: "from_node",
                    edges_df.columns[1]: "to_node",
                }
            )

            rumour_df = rumour_df.rename(columns={rumour_df.columns[0]: "node"})

            st.success(f"✅ Dataframes renamed")
            with get_connection() as conn:
                cursor = conn.cursor()

                # Insert master record
                cursor.execute(
                    """
                    INSERT INTO tdatasetmaster (name, description)
                    OUTPUT INSERTED.id
                    VALUES (?, ?)
                """,
                    (name, description),
                )
                dataset_id = cursor.fetchone()[0]

                # Insert edges
                for _, row in edges_df.iterrows():
                    cursor.execute(
                        """
                        INSERT INTO tdatasetdata (dataset_id, from_node, to_node)
                        VALUES (?, ?, ?)
                    """,
                        (dataset_id, str(row["from_node"]), str(row["to_node"])),
                    )

                # Insert rumour points
                for _, row in rumour_df.iterrows():
                    cursor.execute(
                        """
                        INSERT INTO trumourpoints (dataset_id, rumour_node)
                        VALUES (?, ?)
                    """,
                        (dataset_id, str(row["node"])),
                    )

                conn.commit()

            st.success(f"✅ Dataset '{name}' saved successfully!")

        except Exception as e:
            # logger.error(f"Error saving dataset: {e}")
            st.error(f"Error: {e}")


def list_datasets():
    st.header("📊 My Datasets")

    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, name, description, dateofcreation FROM tdatasetmaster"
            )
            datasets = cursor.fetchall()

        if not datasets:
            st.info("No datasets found.")
            return

        for d in datasets:
            with st.expander(f"📂 {d[1]} (Created: {d[3]})"):
                st.write(f"📝 {d[2]}")

                # Show edges
                with get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT from_node, to_node FROM tdatasetdata WHERE dataset_id=?",
                        (d[0],),
                    )
                    edges = cursor.fetchall()

                    cursor.execute(
                        "SELECT rumour_node FROM trumourpoints WHERE dataset_id=?",
                        (d[0],),
                    )
                    rumours = cursor.fetchall()

                if edges:
                    st.write("### 🔗 Edges")
                    st.dataframe(pd.DataFrame(edges, columns=["From", "To"]))

                if rumours:
                    st.write("### ⚠️ Rumour Nodes")
                    st.dataframe(pd.DataFrame(rumours, columns=["Node"]))

    except Exception as e:
        # logger.error(f"Error fetching datasets: {e}")
        st.error(f"Error: {e}")
