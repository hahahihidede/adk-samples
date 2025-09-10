# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""This file contains the tools used by the database agent."""

import datetime
import logging
import os
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pg8000.dbapi
from data_science.utils.utils import get_env_var
from google.adk.tools import ToolContext
from google.genai import Client

# Assume that `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`,
# `POSTGRES_HOST`, and `POSTGRES_PORT` are set in the environment.
# See the `data_agent` README for more details.
db_user = get_env_var("POSTGRES_USER")
db_pass = get_env_var("POSTGRES_PASSWORD")
db_name = get_env_var("POSTGRES_DB")
db_host = get_env_var("POSTGRES_HOST")
db_port = get_env_var("POSTGRES_PORT")
vertex_project = get_env_var("GOOGLE_CLOUD_PROJECT")
location = get_env_var("GOOGLE_CLOUD_LOCATION")
llm_client = Client(vertexai=True, project=vertex_project, location=location)

MAX_NUM_ROWS = 80


def _serialize_value_for_sql(value):
    """Serializes a Python value from a pandas DataFrame into a PostgreSQL SQL literal."""
    if pd.isna(value):
        return "NULL"
    if isinstance(value, str):
        # Escape single quotes and backslashes for SQL strings.
        return f"'{value.replace("'", "''")}'"
    if isinstance(value, bytes):
        return f"b'{value.decode('utf-8', 'replace').replace("'", "''")}'"
    if isinstance(value, (datetime.datetime, datetime.date, pd.Timestamp)):
        # Timestamps and datetimes need to be quoted.
        return f"'{value}'"
    if isinstance(value, (list, np.ndarray)):
        # Format arrays.
        return f"ARRAY[{', '.join(_serialize_value_for_sql(v) for v in value)}]"
    if isinstance(value, dict):
        # This is a simplification and might not work for all STRUCT-like types.
        return f"ROW({', '.join(_serialize_value_for_sql(v) for v in value.values())})"
    return str(value)


database_settings = None


def get_database_settings():
    """Get database settings."""
    global database_settings
    if database_settings is None:
        database_settings = update_database_settings()
    return database_settings


def update_database_settings():
    """Update database settings."""
    global database_settings
    schema_and_samples = get_cloudsql_schema_and_samples()
    database_settings = {
        "cloudsql_schema_and_samples": schema_and_samples,
    }
    return database_settings


def get_cloudsql_connection():
    """Returns a pg8000 database connection."""
    return pg8000.dbapi.connect(
        user=db_user, password=db_pass, host=db_host, port=db_port, database=db_name
    )


def get_cloudsql_schema_and_samples():
    """Retrieves schema and sample values for the Cloud SQL for PostgreSQL dataset tables."""
    conn = get_cloudsql_connection()
    cursor = conn.cursor()

    # Get all tables in the public schema
    cursor.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    )
    tables = [row[0] for row in cursor.fetchall()]

    tables_context = {}
    for table_name in tables:
        # Get schema for the table
        cursor.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = %s",
            (table_name,),
        )
        schema = cursor.fetchall()

        # Get sample rows
        sample_query = f'SELECT * FROM "{table_name}" LIMIT 5'
        cursor.execute(sample_query)
        sample_rows = cursor.fetchall()
        column_names = [desc[0] for desc in cursor.description]
        sample_df = pd.DataFrame(sample_rows, columns=column_names)
        sample_values = sample_df.to_dict(orient="list")

        for key in sample_values:
            sample_values[key] = [
                _serialize_value_for_sql(v) for v in sample_values[key]
            ]
        tables_context[table_name] = {
            "table_schema": schema,
            "example_values": sample_values,
        }

    conn.close()
    return tables_context


def initial_cloudsql_nl2sql(
    question: str,
    tool_context: ToolContext,
) -> str:
    """Generates an initial SQL query from a natural language question.

    Args:
        question (str): Natural language question.
        tool_context (ToolContext): The tool context to use for generating the SQL
          query.

    Returns:
        str: An SQL statement to answer this question.
    """

    prompt_template = """
You are a PostgreSQL SQL expert tasked with answering user's questions about tables by generating SQL queries. Your task is to write a PostgreSQL query that answers the following question while using the provided context.

**Guidelines:**

- **Table Referencing:** Always use the full table name. Tables should be referred to using their name, and if necessary, enclosed in double quotes ("). Table names are case sensitive.
- **Joins:** Join as few tables as possible. When joining tables, ensure all join columns are the same data type. Analyze the database and the table schema provided to understand the relationships between columns and tables.
- **Aggregations:**  Use all non-aggregated columns from the `SELECT` statement in the `GROUP BY` clause.
- **SQL Syntax:** Return syntactically and semantically correct SQL for PostgreSQL. Use SQL `AS` statement to assign a new name temporarily to a table column or even a table wherever needed. Always enclose subqueries and union queries in parentheses.
- **Column Usage:** Use *ONLY* the column names (column_name) mentioned in the Table Schema. Do *NOT* use any other column names. Associate `column_name` mentioned in the Table Schema only to the `table_name` specified under Table Schema.
- **FILTERS:** You should write query effectively to reduce and minimize the total rows to be returned. For example, you can use filters (like `WHERE`, `HAVING`, etc. (like 'COUNT', 'SUM', etc.) in the SQL query.
- **LIMIT ROWS:**  The maximum number of rows returned should be less than {MAX_NUM_ROWS}.

**Schema:**

The database structure is defined by the following table schemas (possibly with sample rows):

```
{SCHEMA}
```

**Natural language question:**

```
{QUESTION}
```

**Think Step-by-Step:** Carefully consider the schema, question, guidelines, and best practices outlined above to generate the correct PostgreSQL SQL.

   """

    cloudsql_schema_and_samples = tool_context.state["database_settings"][
        "cloudsql_schema_and_samples"
    ]

    prompt = prompt_template.format(
        MAX_NUM_ROWS=MAX_NUM_ROWS,
        SCHEMA=cloudsql_schema_and_samples,
        QUESTION=question,
    )

    response = llm_client.models.generate_content(
        model=os.getenv("BASELINE_NL2SQL_MODEL"),
        contents=prompt,
        config={"temperature": 0.1},
    )

    sql = response.text
    if sql:
        sql = sql.replace("```sql", "").replace("```", "").strip()

    print("\n sql:", sql)

    tool_context.state["sql_query"] = sql

    return sql


def execute_sql(sql: str) -> list[dict]:
    """
    Executes a SQL query against the PostgreSQL database and returns the result.

    Args:
        sql: The SQL query to execute.

    Returns:
        A list of dictionaries, where each dictionary represents a row.
    """
    conn = get_cloudsql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        if cursor.description:
            column_names = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            return [dict(zip(column_names, row)) for row in rows]
        else:
            return []  # No results to fetch
    finally:
        conn.close()
