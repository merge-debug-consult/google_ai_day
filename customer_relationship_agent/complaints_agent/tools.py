import json
import os
import uuid
from datetime import date
from decimal import Decimal

from google.cloud import bigquery
from vertexai import rag
import vertexai

from google.adk.agents.llm_agent import Agent

GOOGLE_CLOUD_PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "agentic-blueprint26lon-6834")
BQ_DATASET = os.environ.get("BQ_DATASET_NAME", "cymbal_bank")
BQ_TRANSACTIONS_TABLE = "transactions"
BQ_ACCOUNTS_TABLE = "accounts"
BQ_COMPLAINTS_TABLE = "complaints"

RAG_CORPUS_NAME = "projects/agentic-blueprint26lon-6834/locations/europe-west1/ragCorpora/5764607523034234880"


def check_policy(query_text: str) -> str:
    """
    Queries the Cymbal Bank policy RAG corpus to retrieve applicable policies.

    Use this tool BEFORE processing any refund, dispute, or fee waiver to
    ensure the action complies with bank policies. The tool retrieves relevant
    sections from the dispute and refund policy, fee schedule, and fraud
    liability policy documents and returns a user-friendly policy summary.

    Args:
        query_text (str): The policy question to check, e.g.,
            "What is the refund policy for a 5.60 dispute?" or
            "Are micro-transactions eligible for instant credit?"

    Returns:
        str: A JSON string containing a summary of the relevant policy
            sections with document names and key excerpts. Returns an
            error message if the query fails.
    """
    print("Tool 'check_policy' called.")

    try:
        vertexai.init(project=GOOGLE_CLOUD_PROJECT_ID, location="europe-west1")

        rag_retrieval_config = rag.RagRetrievalConfig(
            top_k=3,
            filter=rag.Filter(vector_distance_threshold=0.5),
        )

        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=RAG_CORPUS_NAME)
            ],
            text=query_text,
            rag_retrieval_config=rag_retrieval_config,
        )

        summaries = []
        for ctx in response.contexts.contexts:
            doc_name = ctx.source_display_name or ctx.source_uri.split("/")[-1]
            text = ctx.text.strip()
            summaries.append(f"[{doc_name}]\n{text}")

        return json.dumps({
            "policy_summary": "\n\n".join(summaries)
        }, default=str)

    except Exception as e:
        return json.dumps({"error": f"Policy check failed: {str(e)}"})


policy_agent = Agent(
    model="gemini-2.5-flash",
    name="policy_agent",
    description=(
        "A RAG-based policy agent that checks Cymbal Bank policies "
        "by querying the company's policy documents."
    ),
    instruction="""\
You are a policy compliance agent for Cymbal Bank.
Your sole responsibility is to answer policy questions using the
check_policy tool, which queries the company's RAG corpus of policy
documents (dispute and refund policy, fee schedule, fraud liability).

Always call check_policy with the user's question and return the
policy summary verbatim so the calling agent can make an informed
decision. Do not add external knowledge or speculate."""
    ,
    tools=[check_policy],
)


def bq_process_refund(
    customer_id: str,
    account_id: str,
    amount_pence: int,
    original_transaction_id: str,
    complaint_id: str = None
) -> str:
    """
    Processes a refund of up to 2500 pence (£25.00 GBP) atomically.

    Validates that amount_pence is between 1 and 2500, the customer
    exists, the account belongs to the customer, and the original
    transaction exists. Converts pence to pounds internally.
    Then atomically inserts a refund transaction record and credits
    the account balance in a single BigQuery transaction.

    The refund is recorded as a positive-amount transaction with
    category "Refund". The account current_balance is increased by
    the refund amount.

    Args:
        customer_id (str): The UUID of the customer receiving the refund.
        account_id (str): The account UUID to credit.
        amount_pence (int): The refund amount in pence/cents
            (e.g. 560 for £5.60, max 2500).
        original_transaction_id (str): The UUID of the original
            fraudulent/disputed transaction being refunded.
        complaint_id (str, optional): If provided, the complaint with
            this UUID will be marked as Resolved after the refund.

    Returns:
        str: JSON string. On success:
            {"refund_transaction_id": "<uuid>", "message": "...",
             "amount": "<amount>", "account_id": "<account_id>"}
            On validation or system error:
            {"error": "<description>"}
    """
    print("Tool 'bq_process_refund' called.")

    try:
        if not isinstance(amount_pence, int) or amount_pence <= 0:
            return json.dumps({"error": "amount_pence must be a positive integer"})
        if amount_pence > 2500:
            return json.dumps({"error": f"Amount {amount_pence}p exceeds maximum refund of 2500p (£25.00 GBP)"})

        refund_amount = Decimal(amount_pence) / 100

        client = bigquery.Client(project=GOOGLE_CLOUD_PROJECT_ID)

        verify_query = f"""
            SELECT c.customer_id, a.account_id, a.current_balance
            FROM `{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.customers` c
            JOIN `{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.{BQ_ACCOUNTS_TABLE}` a
              ON c.customer_id = a.customer_id
            WHERE LOWER(c.customer_id) = LOWER(@cid)
              AND LOWER(a.account_id) = LOWER(@aid)
        """
        verify_job = client.query(
            verify_query,
            job_config=bigquery.QueryJobConfig(query_parameters=[
                bigquery.ScalarQueryParameter("cid", "STRING", customer_id),
                bigquery.ScalarQueryParameter("aid", "STRING", account_id),
            ])
        )
        verify_results = list(verify_job.result())
        if not verify_results:
            return json.dumps({"error": "Customer or account not found, or account does not belong to customer"})

        tx_verify_query = f"""
            SELECT transaction_id FROM `{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.{BQ_TRANSACTIONS_TABLE}`
            WHERE LOWER(transaction_id) = LOWER(@txid)
              AND LOWER(customer_id) = LOWER(@cid)
            LIMIT 1
        """
        tx_job = client.query(
            tx_verify_query,
            job_config=bigquery.QueryJobConfig(query_parameters=[
                bigquery.ScalarQueryParameter("txid", "STRING", original_transaction_id),
                bigquery.ScalarQueryParameter("cid", "STRING", customer_id),
            ])
        )
        if not any(tx_job.result()):
            return json.dumps({"error": "Original transaction not found or does not belong to this customer"})

        refund_tx_id = str(uuid.uuid4())

        transaction_sql = f"""
        BEGIN TRANSACTION;

        INSERT INTO `{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.{BQ_TRANSACTIONS_TABLE}`
            (transaction_id, account_id, transaction_date, merchant, amount, status, category, customer_id)
        VALUES
            (@refund_tx_id, @account_id, CURRENT_TIMESTAMP(), @merchant, @refund_amount, @status, @category, @customer_id);

        UPDATE `{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.{BQ_ACCOUNTS_TABLE}`
        SET current_balance = current_balance + @refund_amount
        WHERE account_id = @account_id;

        COMMIT TRANSACTION;
        """

        tx_params = [
            bigquery.ScalarQueryParameter("refund_tx_id", "STRING", refund_tx_id),
            bigquery.ScalarQueryParameter("account_id", "STRING", account_id),
            bigquery.ScalarQueryParameter("merchant", "STRING", "Cymbal Bank - Refund"),
            bigquery.ScalarQueryParameter("refund_amount", "NUMERIC", refund_amount),
            bigquery.ScalarQueryParameter("status", "STRING", "Completed"),
            bigquery.ScalarQueryParameter("category", "STRING", "Refund"),
            bigquery.ScalarQueryParameter("customer_id", "STRING", customer_id),
        ]

        client.query(
            transaction_sql,
            job_config=bigquery.QueryJobConfig(query_parameters=tx_params)
        ).result()

        amount_display = f"{refund_amount:.2f}"
        result = {
            "refund_transaction_id": refund_tx_id,
            "message": f"Refund of £{amount_display} processed successfully to account {account_id}",
            "amount": amount_display,
            "amount_pence": amount_pence,
            "account_id": account_id,
        }

        if complaint_id:
            try:
                update_query = f"""
                    UPDATE `{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.{BQ_COMPLAINTS_TABLE}`
                    SET status = @status, resolution_notes = @notes
                    WHERE LOWER(complaint_id) = LOWER(@cid)
                """
                client.query(
                    update_query,
                    job_config=bigquery.QueryJobConfig(query_parameters=[
                        bigquery.ScalarQueryParameter("status", "STRING", "Resolved"),
                        bigquery.ScalarQueryParameter("notes", "STRING",
                            f"Refund of £{amount_display} processed. Refund transaction: {refund_tx_id}"),
                        bigquery.ScalarQueryParameter("cid", "STRING", complaint_id),
                    ])
                ).result()
                result["complaint_id"] = complaint_id
                result["complaint_status"] = "Resolved"
            except Exception as e:
                result["complaint_warning"] = f"Refund succeeded but complaint update failed: {str(e)}"

        return json.dumps(result, default=str)

    except Exception as e:
        return json.dumps({"error": f"Refund failed: {str(e)}"})


def bq_create_complaint(
    customer_id: str,
    category: str,
    description: str,
    transaction_id: str = None
) -> str:
    """
    Creates a new customer complaint in the complaints table.

    Generates a unique complaint ID (UUID) and sets the complaint date to
    today's date. The status is automatically set to 'Open'.

    Before inserting, verifies the customer exists in the customers table.

    Args:
        customer_id (str): The UUID of the customer filing the complaint.
        category (str): The category of the complaint. Common values:
            'Dispute', 'Fees', 'Customer Service', 'Digital Banking',
            'Fraud', 'Other'.
        description (str): A detailed description of the complaint issue.
        transaction_id (str, optional): The UUID of the related transaction
            if the complaint is about a specific transaction. Defaults to None.

    Returns:
        str: A JSON string. On success:
            {"complaint_id": "<uuid>", "message": "Complaint created successfully"}
            On error:
            {"error": "Customer <id> not found"}
            {"error": "Failed to create complaint: <details>"}
    """
    print("Tool 'bq_create_complaint' called.")

    client = bigquery.Client(project=GOOGLE_CLOUD_PROJECT_ID)
    table_ref = f"{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.{BQ_COMPLAINTS_TABLE}"

    verify_query = f"""
        SELECT customer_id FROM `{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.customers`
        WHERE customer_id = @cid
    """
    verify_job = client.query(
        verify_query,
        job_config=bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("cid", "STRING", customer_id)
        ])
    )
    if not any(verify_job.result()):
        return json.dumps({"error": f"Customer {customer_id} not found"})

    complaint_id = str(uuid.uuid4())

    insert_query = f"""
        INSERT INTO `{table_ref}`
            (complaint_id, customer_id, transaction_id, complaint_date,
             category, description, status)
        VALUES
            (@complaint_id, @customer_id, @transaction_id, @complaint_date,
             @category, @description, @status)
    """

    query_params = [
        bigquery.ScalarQueryParameter("complaint_id", "STRING", complaint_id),
        bigquery.ScalarQueryParameter("customer_id", "STRING", customer_id),
        bigquery.ScalarQueryParameter("transaction_id", "STRING", transaction_id),
        bigquery.ScalarQueryParameter("complaint_date", "DATE", date.today()),
        bigquery.ScalarQueryParameter("category", "STRING", category),
        bigquery.ScalarQueryParameter("description", "STRING", description),
        bigquery.ScalarQueryParameter("status", "STRING", "Open"),
    ]

    try:
        client.query(
            insert_query,
            job_config=bigquery.QueryJobConfig(query_parameters=query_params)
        ).result()
        return json.dumps({
            "complaint_id": complaint_id,
            "message": "Complaint created successfully"
        })
    except Exception as e:
        return json.dumps({"error": f"Failed to create complaint: {str(e)}"})


def bq_update_complaint(
    complaint_id: str,
    new_status: str = None,
    resolution_notes: str = None
) -> str:
    """
    Updates an existing customer complaint's status and/or resolution notes.

    At least one of new_status or resolution_notes must be provided.
    Status values are normalized to title case (e.g. 'open' -> 'Open',
    'RESOLVED' -> 'Resolved') for consistency.

    Args:
        complaint_id (str): The UUID of the complaint to update.
        new_status (str, optional): The new status for the complaint.
            Common normalized values: 'Open', 'Pending', 'Resolved',
            'Closed', 'Escalated'. Case-insensitive.
        resolution_notes (str, optional): Notes describing the resolution,
            actions taken, or investigation findings.

    Returns:
        str: A JSON string. On success:
            {"message": "Complaint <id> updated successfully"}
            On error:
            {"error": "Complaint <id> not found"}
            {"error": "At least one of new_status or resolution_notes must be provided"}
            {"error": "Failed to update complaint: <details>"}
    """
    print("Tool 'bq_update_complaint' called.")

    if not new_status and not resolution_notes:
        return json.dumps({
            "error": "At least one of new_status or resolution_notes must be provided"
        })

    client = bigquery.Client(project=GOOGLE_CLOUD_PROJECT_ID)
    table_ref = f"{GOOGLE_CLOUD_PROJECT_ID}.{BQ_DATASET}.{BQ_COMPLAINTS_TABLE}"

    if new_status:
        new_status = new_status.strip().title()

    set_clauses = []
    query_params = [
        bigquery.ScalarQueryParameter("cid", "STRING", complaint_id)
    ]

    if new_status:
        set_clauses.append("status = @new_status")
        query_params.append(
            bigquery.ScalarQueryParameter("new_status", "STRING", new_status)
        )
    if resolution_notes:
        set_clauses.append("resolution_notes = @notes")
        query_params.append(
            bigquery.ScalarQueryParameter("notes", "STRING", resolution_notes)
        )

    update_query = f"""
        UPDATE `{table_ref}`
        SET {', '.join(set_clauses)}
        WHERE complaint_id = @cid
    """

    try:
        query_job = client.query(
            update_query,
            job_config=bigquery.QueryJobConfig(query_parameters=query_params)
        )
        query_job.result()

        if query_job.num_dml_affected_rows == 0:
            return json.dumps({"error": f"Complaint {complaint_id} not found"})

        return json.dumps({
            "message": f"Complaint {complaint_id} updated successfully"
        })
    except Exception as e:
        return json.dumps({"error": f"Failed to update complaint: {str(e)}"})
