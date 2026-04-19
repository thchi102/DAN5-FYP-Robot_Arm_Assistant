import datetime
import time
import httpx
from typing import Dict, Any
from fastapi import APIRouter
from fastapi.responses import FileResponse
from llm_config import VLLM_STATUS_URL

from state import conversation_memory, llm_client

router = APIRouter()

async def check_llm_health() -> Dict[str, Any]:
    """Check vLLM server connectivity and latency."""
    started = time.perf_counter()
    headers = {}
    # DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    # if DEEPSEEK_API_KEY:
    #     headers["Authorization"] = f"Bearer {DEEPSEEK_API_KEY}"

    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(VLLM_STATUS_URL, headers=headers, timeout=2.0)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if response.status_code < 400:
            return {"online": True, "latency_ms": latency_ms, "detail": "vLLM reachable"}
        return {
            "online": False,
            "latency_ms": latency_ms,
            "detail": f"Status {response.status_code}: {response.text[:120]}"
        }
    except Exception as exc:
        return {"online": False, "latency_ms": None, "detail": f"{type(exc).__name__}: {exc}"}

@router.get("/")
async def get_app():
    """Serve the HTML frontend."""
    return FileResponse("templates/index.html")

@router.get("/favicon.ico")
async def favicon():
    """Handle favicon requests."""
    return {"status": "no favicon"}

@router.get("/status")
async def status_endpoint():
    """Get server status and LLM connectivity information."""
    memory_summary = conversation_memory.get_summary()
    
    return {
        "server_time": datetime.datetime.utcnow().isoformat() + "Z",
        "llm_connection": await check_llm_health(),
        "conversation": memory_summary,
        "tools_available": len(llm_client.tools)
    }
