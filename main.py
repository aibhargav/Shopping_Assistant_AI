
"""FastAPI entry point for ShopMate AI."""

from __future__ import annotations

import logging
import os
import json
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from uuid import uuid4
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.encoders import jsonable_encoder
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from graph.workflow import ShopMateWorkflow

from dotenv import load_dotenv
load_dotenv()


# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("shopmate.api")


# ---------------------------------------------------------
# API SCHEMAS
# ---------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = None
    user_expertise: str | None = "beginner"


class ChatResponse(BaseModel):
    conversation_id: str
    response: dict[str, Any]
    workflow_status: str
    history: list[dict[str, str]]


class ConversationHistoryResponse(BaseModel):
    conversation_id: str
    history: list[dict[str, str]]


class HealthResponse(BaseModel):
    status: str
    application: str


# ---------------------------------------------------------
# LLM FACTORY
# ---------------------------------------------------------

def build_supervisor_llm():
    """
    Create the chat model used by SupervisorAgent.

    Configure using environment variables:
        LLM_PROVIDER=openai or groq
        LLM_MODEL=<provider-supported-model>
    """

    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            temperature=0.1,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            temperature=0.1,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {provider}. Use 'openai' or 'groq'."
    )


# ---------------------------------------------------------
# FASTAPI LIFESPAN
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize the workflow once when the API starts.

    The same workflow instance is reused across requests so
    MemorySaver can retain conversation state by thread_id.
    """

    logger.info("Starting ShopMate AI backend...")

    supervisor_llm = build_supervisor_llm()
    database_url = os.getenv("DATABASE_URL")

    async with AsyncExitStack() as stack:
        checkpointer = None
        if database_url:
            try:
                from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
            except ImportError as exc:
                raise RuntimeError(
                    "DATABASE_URL is set, but PostgreSQL checkpoint dependencies "
                    "are missing. Install requirements.txt."
                ) from exc

            checkpointer = await stack.enter_async_context(
                AsyncPostgresSaver.from_conn_string(
                    database_url,
                    serde=JsonPlusSerializer(pickle_fallback=True),
                )
            )
            await checkpointer.setup()
            logger.info("PostgreSQL LangGraph checkpointer initialized.")
        else:
            logger.warning(
                "DATABASE_URL is not set. Using in-memory conversation storage; "
                "history will not survive backend restarts."
            )

        app.state.shopmate_workflow = ShopMateWorkflow(
            supervisor_llm=supervisor_llm,
            checkpointer=checkpointer,
        )

        logger.info("ShopMate AI workflow initialized.")
        yield

        logger.info("Shutting down ShopMate AI backend.")
        app.state.shopmate_workflow = None


# ---------------------------------------------------------
# FASTAPI APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="ShopMate AI",
    description="Multi-agent AI shopping assistant API",
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------
# FRONTEND
# ---------------------------------------------------------

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static",
)


@app.get("/", include_in_schema=False)
async def frontend():
    """Serve the lightweight same-origin web interface."""
    return FileResponse(FRONTEND_DIR / "index.html")



# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_check():
    workflow = getattr(app.state, "shopmate_workflow", None)

    if workflow is None:
        raise HTTPException(
            status_code=503,
            detail="ShopMate AI workflow is not initialized.",
        )

    return HealthResponse(
        status="healthy",
        application="ShopMate AI",
    )


# ---------------------------------------------------------
# CHAT ENDPOINT
# ---------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process one user message.

    If conversation_id is supplied, LangGraph restores that
    conversation's checkpointed state.

    If it is not supplied, a new conversation is created.
    """

    workflow: ShopMateWorkflow | None = getattr(
        app.state, "shopmate_workflow", None
    )

    if workflow is None:
        raise HTTPException(
            status_code=503,
            detail="ShopMate AI workflow is unavailable.",
        )

    conversation_id = (
        request.conversation_id or str(uuid4())
    ).strip()

    if not conversation_id:
        raise HTTPException(
            status_code=400,
            detail="conversation_id cannot be empty.",
        )

    try:
        logger.info(
            "Processing chat message | conversation_id=%s",
            conversation_id,
        )

        result = await workflow.ainvoke(
            user_message=request.message,
            conversation_id=conversation_id,
            user_expertise=request.user_expertise,
        )

        final_response = result.get("final_response")

        if final_response is None:
            raise RuntimeError(
                "Workflow completed without producing a final response."
            )

        response_data = (
            final_response.model_dump(mode="json")
            if hasattr(final_response, "model_dump")
            else final_response
        )

        history = result.get("conversation_history", [])

        return ChatResponse(
            conversation_id=conversation_id,
            response=response_data,
            workflow_status=result.get(
                "workflow_status", "unknown"
            ),
            history=history,
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Chat processing failed | conversation_id=%s",
            conversation_id,
        )

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your message.",
        )


# ---------------------------------------------------------
# STREAMING CHAT ENDPOINT
# ---------------------------------------------------------

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream real LangGraph node progress as Server-Sent Events."""
    workflow: ShopMateWorkflow | None = getattr(
        app.state, "shopmate_workflow", None
    )
    if workflow is None:
        raise HTTPException(status_code=503, detail="ShopMate AI workflow is unavailable.")

    conversation_id = (request.conversation_id or str(uuid4())).strip()
    if not conversation_id:
        raise HTTPException(status_code=400, detail="conversation_id cannot be empty.")

    async def events():
        try:
            async for event in workflow.astream(
                user_message=request.message,
                conversation_id=conversation_id,
                user_expertise=request.user_expertise,
            ):
                if event.get("type") == "progress":
                    payload = {
                        "type": "progress",
                        "conversation_id": conversation_id,
                        "stage": event.get("stage"),
                        "message": event.get("message"),
                    }
                elif event.get("type") == "token":
                    payload = {
                        "type": "token",
                        "conversation_id": conversation_id,
                        "stage": event.get("stage"),
                        "text": event.get("text", ""),
                    }
                else:
                    result = event.get("result", {})
                    final_response = result.get("final_response")
                    if final_response is None:
                        raise RuntimeError("Workflow completed without a final response.")
                    response_data = (
                        final_response.model_dump(mode="json")
                        if hasattr(final_response, "model_dump")
                        else final_response
                    )
                    payload = {
                        "type": "complete",
                        "conversation_id": conversation_id,
                        "workflow_status": result.get("workflow_status", "unknown"),
                        "response": response_data,
                        "history": result.get("conversation_history", []),
                    }
                yield "data: " + json.dumps(jsonable_encoder(payload)) + "\n\n"
        except Exception:
            logger.exception("Streaming chat failed | conversation_id=%s", conversation_id)
            payload = {
                "type": "error",
                "message": "An internal error occurred while processing your message.",
            }
            yield "data: " + json.dumps(payload) + "\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------
# CONVERSATION HISTORY
# ---------------------------------------------------------

@app.get(
    "/conversations/{conversation_id}/history",
    response_model=ConversationHistoryResponse,
)
async def get_conversation_history(conversation_id: str):
    """
    Retrieve conversation history from LangGraph's checkpointer.
    """

    workflow: ShopMateWorkflow | None = getattr(
        app.state, "shopmate_workflow", None
    )

    if workflow is None:
        raise HTTPException(
            status_code=503,
            detail="ShopMate AI workflow is unavailable.",
        )

    conversation_id = conversation_id.strip()

    if not conversation_id:
        raise HTTPException(
            status_code=400,
            detail="conversation_id cannot be empty.",
        )

    try:
        config = {
            "configurable": {
                "thread_id": conversation_id
            }
        }

        snapshot = await workflow.graph.aget_state(config)

        if not snapshot or not snapshot.values:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        history = snapshot.values.get(
            "conversation_history", []
        )

        if not history:
            raise HTTPException(
                status_code=404,
                detail="No messages found for this conversation.",
            )

        return ConversationHistoryResponse(
            conversation_id=conversation_id,
            history=history,
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "History retrieval failed | conversation_id=%s",
            conversation_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversation history.",
        )
