import sqlite3
import json

from pathlib import Path
from datetime import datetime


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

DATABASE_PATH = PROJECT_DIR / "outputs" / "avianvision.db"


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_connection():

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(DATABASE_PATH),
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    return connection


# ==========================================
# CREATE DATABASE TABLE
# ==========================================

def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                date_time TEXT NOT NULL,

                image_name TEXT NOT NULL,

                image_hash TEXT NOT NULL,

                predicted_species TEXT NOT NULL,

                confidence REAL NOT NULL,

                top5_predictions TEXT NOT NULL

            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_predictions_image_hash
            ON predictions(image_hash)
        """)

        connection.commit()


# ==========================================
# SAVE PREDICTION
# ==========================================

def save_prediction(
    image_name,
    image_hash,
    predicted_species,
    confidence,
    top5_predictions
):

    top5_json = json.dumps(
        top5_predictions,
        ensure_ascii=False
    )

    date_time = datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with get_connection() as connection:

        cursor = connection.execute("""

            INSERT INTO predictions (

                date_time,

                image_name,

                image_hash,

                predicted_species,

                confidence,

                top5_predictions

            )

            VALUES (?, ?, ?, ?, ?, ?)

        """, (

            date_time,

            image_name,

            image_hash,

            predicted_species,

            float(confidence),

            top5_json

        ))

        connection.commit()

        return cursor.lastrowid


# ==========================================
# CHECK DUPLICATE IMAGE
# ==========================================

def prediction_exists(image_hash):

    with get_connection() as connection:

        result = connection.execute("""

            SELECT id

            FROM predictions

            WHERE image_hash = ?

            LIMIT 1

        """, (image_hash,)).fetchone()

        return result is not None


# ==========================================
# GET ALL PREDICTIONS
# ==========================================

def get_all_predictions():

    with get_connection() as connection:

        rows = connection.execute("""

            SELECT *

            FROM predictions

            ORDER BY id DESC

        """).fetchall()

        return [dict(row) for row in rows]


# ==========================================
# GET TOTAL PREDICTIONS
# ==========================================

def get_total_predictions():

    with get_connection() as connection:

        result = connection.execute("""

            SELECT COUNT(*) AS total

            FROM predictions

        """).fetchone()

        return result["total"]


# ==========================================
# DELETE ALL PREDICTIONS
# ==========================================

def clear_all_predictions():

    with get_connection() as connection:

        connection.execute("""

            DELETE FROM predictions

        """)

        connection.commit()