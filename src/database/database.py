import sqlite3
import os


DB_PATH = "Database/transactions.db"



def create_database():

    os.makedirs(
        "Database",
        exist_ok=True
    )


    connection = sqlite3.connect(
        DB_PATH
    )

    cursor = connection.cursor()


    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS transactions(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            amount REAL,

            transaction_type TEXT,

            merchant_category TEXT,

            location TEXT,

            device_type TEXT,

            prediction TEXT,

            fraud_probability REAL

        )
        """
    )


    connection.commit()

    connection.close()





def save_transaction(data):

    connection = sqlite3.connect(
        DB_PATH
    )


    cursor = connection.cursor()


    cursor.execute(
        """
        INSERT INTO transactions
        (
        amount,
        transaction_type,
        merchant_category,
        location,
        device_type,
        prediction,
        fraud_probability
        )

        VALUES (?,?,?,?,?,?,?)

        """,

        (

        data["amount"],
        data["transaction_type"],
        data["merchant_category"],
        data["location"],
        data["device_type"],
        data["prediction"],
        data["fraud_probability"]

        )
    )


    connection.commit()

    connection.close()