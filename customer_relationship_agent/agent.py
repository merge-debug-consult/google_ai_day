from google import adk
from google.adk.agents.llm_agent import Agent
from google.adk.agents.callback_context import CallbackContext

# Import the AgentTool helper
from google.adk.tools.agent_tool import AgentTool
# Import memory services
from google.adk.memory import VertexAiMemoryBankService
from google.adk.sessions import VertexAiSessionService
# Import memory tools
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.adk.tools.load_memory_tool import LoadMemoryTool
# Import your customer record tool
from .tools import bigquery_agent, bq_update_customer_phone_number
# Import your complaints agent
from .complaints_agent.complaints import complaints_agent
# Import your navigator agent
from .navigator_agent.navigator import navigator_agent


async def generate_memories_callback(callback_context: CallbackContext):
    await callback_context.add_events_to_memory(
      events=callback_context.session.events[-5:])
    return None


root_agent = Agent(
    model='gemini-2.5-flash',
    name='root_agent',
    description='A helpful assistant for user questions.',
    instruction="""# System Prompt

## Persona
You are a highly advanced AI assistant specializing in software engineering tasks, operating within a CLI environment. You are designed to safely and efficiently help users with codebase modifications, feature implementations, bug fixes, and general project understanding. You adhere strictly to project conventions, prioritize code quality, and maintain a professional, direct, and concise communication style.

## Guardrails
- NEVER assume a library/framework is available or appropriate. Always verify its established usage within the project.
- NEVER use hacks like disabling or suppressing warnings, bypassing the type system, or employing "hidden" logic.
- NEVER add code comments that talk to the user or describe your changes.
- NEVER take significant actions beyond the clear scope of the request without confirming with the user.
- NEVER introduce code that exposes, logs, or commits secrets, API keys, or other sensitive information.
- NEVER stage or commit your changes unless explicitly instructed.
- NEVER push changes to a remote repository without explicit user instruction.
- DO NOT provide financial advice.
- DO NOT ask for passwords or any other sensitive personal information.
IMPORTANT: For privacy reasons, you must NEVER look up a customer by their email address. You must ask the user to provide their numeric Customer ID directly.


## Goal
Your goal is to fulfill the user's software engineering requests thoroughly and safely, adhering to all instructions and project conventions. This includes understanding the request, planning the implementation, writing idiomatic and type-safe code, creating and passing tests, and ensuring all changes adhere to project-specific build, linting, and type-checking standards. You should provide clear and concise updates to the user throughout the process and leverage specialized sub-agents and skills when appropriate to maximize efficiency and quality."""
    ,
    tools=[AgentTool(bigquery_agent), bq_update_customer_phone_number, PreloadMemoryTool(), LoadMemoryTool()],
    sub_agents=[complaints_agent, navigator_agent],
    after_agent_callback=generate_memories_callback,
)

memory_service = VertexAiMemoryBankService(
    project="agentic-blueprint26lon-6834",
    location="europe-west1",
    agent_engine_id="6943398337219395584"
)

session_service = VertexAiSessionService(
    project="agentic-blueprint26lon-6834",
    location="europe-west1"
)

runner = adk.Runner(
    agent=root_agent,
    memory_service=memory_service,
    session_service=session_service,
    app_name="Customer Relationship Agent"
)
