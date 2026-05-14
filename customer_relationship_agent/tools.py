import os
from google.adk.tools.bigquery.config import BigQueryToolConfig
from google.adk.tools.bigquery.config import WriteMode
from google.adk.tools.bigquery import BigQueryToolset
from google.adk.agents import Agent
import google.cloud.bigquery as bigquery

# Now add the BigQuery tools and configuration

# Configure BQ connectivity from environment variables
GOOGLE_CLOUD_PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "agentic-blueprint26lon-6834")
BQ_LOCATION = os.environ.get("BQ_LOCATION", "EU")
BQ_DATASET = os.environ.get("BQ_DATASET_NAME", "cymbal_bank")
BQ_CUSTOMER_TABLE = os.environ.get("BQ_CUSTOMER_TABLE", "customers")
BQ_ACCOUNTS_TABLE = os.environ.get("BQ_ACCOUNTS_TABLE", "accounts")
BQ_TRANSACTIONS_TABLE = os.environ.get("BQ_TRANSACTIONS_TABLE", "transactions")

# Ensure the BigQuery tool is read-only
tool_config = BigQueryToolConfig(write_mode=WriteMode.BLOCKED)

bigquery_toolset = BigQueryToolset(bigquery_tool_config=tool_config)

# Agent Definition
# The BigQuery tool can only be called as an agent. Use the following to do so.
bigquery_agent = Agent(
    model="gemini-2.5-flash",
    name="bq_agent",
    description=(
        "A read-only agent to answer questions about customer records, accounts, and transactions"
    ),
    instruction=f"""\
        You are a data science agent with access to several BigQuery tools to query customer accounts and transactions.

        Make use of those tools to answer the user's questions.

        Use the `cymbal_bank` dataset in the project {GOOGLE_CLOUD_PROJECT_ID}.

        You may query the following tables:
            - accounts
            - customers
            - transactions
    """,
    tools=[bigquery_toolset],
)

# Add a new function

def bq_update_customer_phone_number(customer_id: str, new_phone_number: str):
    """
    Updates a customer's phone number
    Args:
        customer_id (str): The ID of the customer.
        new_phone_number (str): The new phone number for this customer
    Output: A confirmation message
    """

    print("Tool 'bq_update_customer_phone_number' called.")

    client = bigquery.Client(project=GOOGLE_CLOUD_PROJECT_ID)
    table_ref = f"{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.{BQ_CUSTOMER_TABLE}"

    # 1. Parameterized Update Query
    query = f"""
        UPDATE `{table_ref}`
        SET phone = @new_phone
        WHERE customer_id = @cid
    """

    print(f"Executing query: {query}")

    job_config = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("new_phone", "STRING", new_phone_number),
        bigquery.ScalarQueryParameter("cid", "STRING", customer_id)
    ])

    try:
        query_job = client.query(query, job_config=job_config)

        if query_job.num_dml_affected_rows == 0:
            return f"Error: Customer ID {customer_id} not found. No update performed."

        return f"Success: Phone number for Customer {customer_id} updated to {new_phone_number}."

    except Exception as e:
        return f"Error updating record: {str(e)}"
