import asyncio
import json
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from llm_config import ChatPayload
from state import (
    llm_client, 
    prompt_classifier, 
    conversation_memory, 
    parse_llm_response, 
    execute_robot_movement
)

router = APIRouter()

# @router.post("/chat")
# async def chat_endpoint(payload: ChatPayload):
#     """
#     Process text chat messages with optional tool calling.
#     Robot movement and LLM response happen in parallel for better responsiveness.
    
#     Args:
#         payload: ChatPayload with message and optional settings
        
#     Returns:
#         Response with AI message and metadata
#     """
#     try:
#         # Update LLM settings if provided
#         if payload.settings:
#             if payload.settings.temperature is not None:
#                 llm_client.update_settings(temperature=payload.settings.temperature)
#             if payload.settings.output_tokens is not None:
#                 llm_client.update_settings(max_tokens=payload.settings.output_tokens)
#             if payload.settings.context_window is not None:
#                 conversation_memory.update_window_size(payload.settings.context_window)
    
#         # Step 1: Classify the prompt
#         classification = prompt_classifier.classify(payload.message)
#         print(f"Intent classification: {classification}")

#         original_message = payload.message
#         payload.message = f"Intent classification: {classification['category']} \n\n" + payload.message
#         print(f'payload message: {payload.message}')
#         # Get conversation history
#         history = conversation_memory.get_messages()
        
#         # Step 2: Get LLM response (runs in thread to not block)
#         if classification["requires_robot_action"]:
#             print(">>> ROBOT ACTION DETECTED - routing to robot handler")
#         else:
#             print(f">>> {classification['category'].upper()} - standard processing")
        
#         result = await asyncio.to_thread(
#             llm_client.invoke_with_tools,
#             message=payload.message,
#             conversation_history=history,
#             username=payload.username
#         )
        
#         # Step 3: Parse response to extract text and movement
#         raw_response = result["response"]
#         clean_response, movement = parse_llm_response(raw_response)
#         print(f"Parsed response: {clean_response[:100]}...")
#         print(f"Movement to execute: {movement}")
        
#         # Step 4: Execute robot movement in parallel (fire and forget)
#         robot_task = asyncio.create_task(execute_robot_movement(movement))
        
#         # Save to memory using the original message (without classification prefix)
#         # so future turns can properly reference prior context
#         conversation_memory.add_exchange(original_message, clean_response)
#         print(f"Conversation memory: {conversation_memory.get_messages()}") #DEBUG

#         # Return response immediately - robot moves in background
#         return {
#             "response": clean_response,
#             "movement": movement,
#             "tool_calls": result.get("tool_calls", []),
#             "iterations": result.get("iterations", 0),
#             "classification": {
#                 "category": classification["category"],
#                 "confidence": classification["confidence"],
#                 "requires_robot_action": classification["requires_robot_action"],
#                 "reason": classification["reason"]
#             }
#         }
        
#     except Exception as e:
#         print(f"Chat endpoint error: {e}")
#         return {
#             "response": f"Error processing request: {str(e)}",
#             "movement": "none",
#             "tool_calls": [],
#             "iterations": 0,
#             "classification": None
#         }


@router.post("/chat/stream")
async def chat_stream_endpoint(payload: ChatPayload):
    """
    Streaming version of /chat using Server-Sent Events (SSE).

    Each SSE event is a JSON object:
      {"type": "text",  "content": "<token>"}         — streamed token
      {"type": "meta",  "movement": "...",
       "clean_response": "...", "tool_calls": [...],
       "classification": {...}}                        — sent once at the end
      {"type": "done"}                                 — stream finished

    The client should display "text" chunks in real time, then on "meta" replace
    the buffer with clean_response and trigger the movement.
    """
    async def generate():
        try:
            if payload.settings:
                if payload.settings.temperature is not None:
                    llm_client.update_settings(temperature=payload.settings.temperature)
                if payload.settings.output_tokens is not None:
                    llm_client.update_settings(max_tokens=payload.settings.output_tokens)
                if payload.settings.context_window is not None:
                    conversation_memory.update_window_size(payload.settings.context_window)

            history = conversation_memory.get_messages()
            classification = prompt_classifier.classify(payload.message, history=history)
            print(f"[stream] Intent classification: {classification}")

            original_message = payload.message
            message_with_class = f"Intent classification: {classification['category']}\n\n{payload.message}"

            full_content = ""
            tool_calls_made = []

            async for chunk in llm_client.async_stream_with_tools(
                message=message_with_class,
                conversation_history=history,
                username=payload.username,
            ):
                if isinstance(chunk, dict) and chunk.get("__meta__"):
                    raw_response = chunk["full_content"]
                    clean_response, movement = parse_llm_response(raw_response)
                    tool_calls_made = chunk["tool_calls"]

                    conversation_memory.add_exchange(original_message, clean_response)
                    print(f"Conversation memory: {conversation_memory.get_messages()}") #DEBUG
                    asyncio.create_task(execute_robot_movement(movement))

                    meta_event = {
                        "type": "meta",
                        "movement": movement,
                        "clean_response": clean_response,
                        "tool_calls": tool_calls_made,
                        "images": chunk.get("images", []),
                        "classification": {
                            "category": classification["category"],
                            "confidence": classification["confidence"],
                            "requires_robot_action": classification["requires_robot_action"],
                            "reason": classification["reason"],
                        },
                    }
                    yield f"data: {json.dumps(meta_event)}\n\n"
                else:
                    full_content += chunk
                    yield f"data: {json.dumps({'type': 'text', 'content': chunk})}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            print(f"[stream] Error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
