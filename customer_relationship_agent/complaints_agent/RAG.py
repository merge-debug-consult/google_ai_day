from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
import vertexai

PROJECT_ID = "agentic-blueprint26lon-6834"
display_name = "policies"
paths = [
    "gs://agentic-blueprint26lon-6834-assets/cymbal-bank/policies/dispute-and-refund-policy-2026.pdf",
    "gs://agentic-blueprint26lon-6834-assets/cymbal-bank/policies/fee-schedule-2026.pdf",
    "gs://agentic-blueprint26lon-6834-assets/cymbal-bank/policies/fraud-liability-2026.pdf",
]

print(f"Initializing Vertex AI with project={PROJECT_ID}, location=europe-west1")
vertexai.init(project=PROJECT_ID, location="europe-west1")

print("Configuring embedding model: text-embedding-005")
embedding_model_config = rag.RagEmbeddingModelConfig(
    vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
        publisher_model="publishers/google/models/text-embedding-005"
    )
)

print(f"Creating RAG corpus: {display_name}")
rag_corpus = rag.create_corpus(
    display_name=display_name,
    backend_config=rag.RagVectorDbConfig(
        rag_embedding_model_config=embedding_model_config
    ),
)
print(f"RAG corpus created: {rag_corpus.name}")

print(f"Importing files into corpus...")
rag.import_files(
    rag_corpus.name,
    paths,
    transformation_config=rag.TransformationConfig(
        chunking_config=rag.ChunkingConfig(
            chunk_size=512,
            chunk_overlap=100,
        ),
    ),
    max_embedding_requests_per_min=1000,
)
print("Files imported successfully")

print("Querying RAG corpus...")
rag_retrieval_config = rag.RagRetrievalConfig(
    top_k=3,
    filter=rag.Filter(vector_distance_threshold=0.5),
)
response = rag.retrieval_query(
    rag_resources=[
        rag.RagResource(
            rag_corpus=rag_corpus.name,
        )
    ],
    text="What is the refund policy for a £5.60 GBP dispute?",
    rag_retrieval_config=rag_retrieval_config,
)
print(f"Retrieval response:\n{response}")

print("\n--- Enhanced generation with Gemini ---")
rag_retrieval_tool = Tool.from_retrieval(
    retrieval=rag.Retrieval(
        source=rag.VertexRagStore(
            rag_resources=[
                rag.RagResource(
                    rag_corpus=rag_corpus.name,
                )
            ],
            rag_retrieval_config=rag_retrieval_config,
        ),
    )
)

rag_model = GenerativeModel(
    model_name="gemini-2.5-flash", tools=[rag_retrieval_tool]
)

response = rag_model.generate_content("What is the refund policy for a £5.60 GBP dispute?")
print(f"Generation response:\n{response.text}")
print("\nDone!")
