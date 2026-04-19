from fastapi import APIRouter
from state import conversation_memory

router = APIRouter()

@router.post("/clear-memory")
async def clear_memory_endpoint():
    """Clear conversation memory."""
    conversation_memory.clear()
    print(f"🧹 Memory cleared. New summary: {conversation_memory.get_summary()}")
    return {"status": "success", "message": "Conversation memory cleared"}


@router.get("/memory")
async def get_memory_endpoint():
    """Get conversation memory summary."""
    return conversation_memory.get_summary()
