from pathlib import Path
import os

import pandas as pd
import snowflake.connector
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

SQL = """
select *
from TELECOM_ANALYTICS.ANALYTICS.MART_CHURN_MODEL_INPUT
"""


def get_connection():
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        role=os.environ["SNOWFLAKE_ROLE"],
        warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        database=os.environ["SNOWFLAKE_DATABASE"],
        schema=os.environ["SNOWFLAKE_SCHEMA"],
    )


def main():
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute(SQL)

        columns = [column[0].lower() for column in cursor.description]
        dataframe = pd.DataFrame(cursor.fetchall(), columns=columns)
    finally:
        connection.close()

    output_path = PROJECT_ROOT / "data" / "processed" / "mart_churn_model_input.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)

    print(f"Rows extracted: {len(dataframe):,}")
    print(f"Columns extracted: {len(dataframe.columns)}")
    print(f"Churn rate: {dataframe['is_churned'].mean():.2%}")
    print(f"Saved local training data to: {output_path}")


if __name__ == "__main__":
    main()