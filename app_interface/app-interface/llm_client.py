"""
LLM client using LangChain with tool support.
Based on the approach from llm.ipynb.
"""
import os
from typing import List, Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from llm_config import VLLM_BASE_URL, VLLM_MODEL_NAME, SYSTEM_PROMPT, DEFAULT_LLM_SETTINGS
from tools import get_tools, update_user_profile
from memory import UserProfileManager

from dotenv import load_dotenv

load_dotenv()

import json
import re


# Classification categories
class IntentCategory:
    ROBOT_ACTION = "robot_action"
    GENERAL_CHAT = "general_chat"
    INFORMATION_QUERY = "information_query"
    VISUAL_OBSERVATION = "visual_observation"
    UNCLEAR = "unclear"


CLASSIFIER_SYSTEM_PROMPT = """You are a prompt classifier for a desktop robot arm assistant.
Your job is to classify user messages into one of these categories:

1. "robot_action" - The user wants a physical move (pick up, move, wave, etc.)
2. "general_chat" - Greeting, small talk, or general needs (e.g. "I'm thirsty", "Hello")
3. "information_query" - User is asking for digital info or calculations.
4. "visual_observation" - User is asking what the robot "sees" or to "look" at the desk.

IMPORTANT: Context matters for short messages.
- If the user says "yes", "do it", "ok", "go ahead":
  - If the previous turn was the robot offering to perform a physical action (like "Should I grab the bottle?"), classify this as "robot_action".
  - If there was no recent proposal, classify as "general_chat".
- If the user says "no", "stop", "nevermind", classify as "general_chat".

Respond with ONLY a JSON object:
{"category": "<category>", "confidence": <0.0-1.0>, "reason": "<brief reason>"}
"""


class PromptClassifier:
    """Lightweight classifier to determine if a prompt requires robot action."""
    
    def __init__(self, base_url: str = None, model_name: str = None):
        """Initialize the classifier with a fast, low-temperature model."""
        os.environ["OPENAI_API_KEY"] = os.getenv("DEEPSEEK_API_KEY", "EMPTY")
        
        self.model = ChatOpenAI(
            model=model_name or VLLM_MODEL_NAME,
            base_url=base_url or VLLM_BASE_URL,
            temperature=0.1,  # Low temperature for consistent classification
            max_tokens=100,   # Short response needed
        )
    
    def classify(self, message: str, history: Optional[List] = None) -> Dict[str, Any]:
        """
        Classify a user message to determine its intent.
        
        Args:
            message: The user's message to classify
            history: Optional conversation history for context
            
        Returns:
            Dict with category, confidence, reason, and requires_robot_action flag
        """
        messages = [SystemMessage(CLASSIFIER_SYSTEM_PROMPT)]
        
        # Format history for the classifier (only last 2 turns to keep it fast)
        if history:
            context_msgs = history[-4:] # Last 2 full exchanges
            for msg in context_msgs:
                if isinstance(msg, HumanMessage):
                    messages.append(HumanMessage(content=f"Previous User: {msg.content}"))
                elif isinstance(msg, AIMessage):
                    messages.append(AIMessage(content=f"Previous Bot: {msg.content}"))
        
        # Current message to classify
        messages.append(HumanMessage(content=f"Current Message: {message}"))
        
        try:
            response = self.model.invoke(messages)
            result = self._parse_classification(response.content)
            
            # Add convenience flag
            result["requires_robot_action"] = result["category"] == IntentCategory.ROBOT_ACTION
            
            print(f"Classification: {result}")
            return result
            
        except Exception as e:
            print(f"Classification error: {e}")
            # Default to unclear on error
            return {
                "category": IntentCategory.UNCLEAR,
                "confidence": 0.0,
                "reason": f"Classification failed: {str(e)}",
                "requires_robot_action": False
            }
    
    def _parse_classification(self, response_text: str) -> Dict[str, Any]:
        """Parse the classification response from the model."""
        # Try to extract JSON from response
        try:
            # Look for JSON in the response
            json_match = re.search(r'\{[^{}]*\}', response_text)
            if json_match:
                result = json.loads(json_match.group())
                # Validate required fields
                if "category" in result:
                    return {
                        "category": result.get("category", IntentCategory.UNCLEAR),
                        "confidence": float(result.get("confidence", 0.5)),
                        "reason": result.get("reason", "No reason provided")
                    }
        except json.JSONDecodeError:
            pass
        
        # Fallback: try to detect category from text
        response_lower = response_text.lower()
        if "robot_action" in response_lower:
            return {"category": IntentCategory.ROBOT_ACTION, "confidence": 0.7, "reason": "Detected from text"}
        elif "information_query" in response_lower:
            return {"category": IntentCategory.INFORMATION_QUERY, "confidence": 0.7, "reason": "Detected from text"}
        elif "general_chat" in response_lower:
            return {"category": IntentCategory.GENERAL_CHAT, "confidence": 0.7, "reason": "Detected from text"}
        
        return {"category": IntentCategory.UNCLEAR, "confidence": 0.3, "reason": "Could not parse response"}

class LLMClient:
    """LangChain-based LLM client with tool support."""
    
    def __init__(self):
        """Initialize the LLM client."""
        # vLLM doesn't need a real key, but client might check
        os.environ["OPENAI_API_KEY"] = os.getenv("DEEPSEEK_API_KEY", "EMPTY") 
        
        # Store current settings
        self.current_temperature = DEFAULT_LLM_SETTINGS["temperature"]
        self.current_max_tokens = DEFAULT_LLM_SETTINGS["output_tokens"]
        
        # Get available tools
        self.tools = get_tools()
        
        # Create tool lookup dictionary
        self.tool_dict = {tool.name: tool for tool in self.tools}
        
        # Initialize models
        self._create_models()
    
    def _create_models(self):
        """Create or recreate model instances with current settings."""
        self.model = ChatOpenAI(
            model=VLLM_MODEL_NAME,
            base_url=VLLM_BASE_URL,
            temperature=self.current_temperature,
            max_tokens=self.current_max_tokens,
        )
        
        # Create a tool-enabled model
        # We bind tools, but we must handle server limitations in invoke
        self.model_with_tools = self.model.bind_tools(self.tools)
    
    def _get_tool_prompt(self) -> str:
        """Prompt description of available tools."""
        desc = "You have access to the following tools:\n"
        for t in self.tools:
            # Get args schema if available
            args = t.args_schema.schema_json() if t.args_schema else "string query"
            desc += f"- {t.name}: {t.description}\n  Args: {args}\n"
        
        desc += """
IMPORTANT: When forming search queries, always use specific, concrete terms.
- Never use pronouns (them, it, they, that) or vague words in a query.
- Always resolve references using the conversation history.

To use a tool, output a code block with the tool call JSON.
CRITICAL: If the user message requires a tool (like a robot action), you MUST output the tool call code block FIRST.
DO NOT include the final response JSON (with "response" and "movement") in the same turn as a tool call.
CRITICAL: If a tool fails or returns an error, do NOT output any tool call JSON. Just respond to the user in plain text explaining what happened.

Example tool call:
```json
{
  "tool": "tool_name", 
  "args": { "arg_name": "value" }
}
```
"""
        return desc

    def update_settings(self, temperature: Optional[float] = None, max_tokens: Optional[int] = None):
        """Update model settings by recreating the models."""
        if temperature is not None:
            self.current_temperature = temperature
        if max_tokens is not None:
            self.current_max_tokens = max_tokens
        
        # Recreate models with new settings
        self._create_models()
    
    def invoke_simple(self, message: str, conversation_history: Optional[List] = None) -> str:
        """
        Simple invoke without tools.
        
        Args:
            message: User message
            conversation_history: Optional conversation history
            
        Returns:
            AI response as string
        """
        messages = []
        
        # Add system prompt
        messages.append(SystemMessage(SYSTEM_PROMPT))
        
        # Add conversation history
        if conversation_history:
            messages.extend(conversation_history)
        # Add current message
        messages.append(HumanMessage(message))
        print(message)
        # Get response
        response = self.model.invoke(messages)
        
        return response.content
    
    def _parse_tool_calls_from_text(self, text: str) -> List[Dict]:
        """Extract tool calls from text using regex."""
        # Look for ```json ... ``` blocks
        matches = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
        tool_calls = []
        for match in matches:
            try:
                data = json.loads(match)
                if "tool" in data and "args" in data:
                    tool_calls.append({
                        "name": data["tool"],
                        "args": data["args"],
                        "id": f"call_{len(tool_calls)}" 
                    })
            except:
                pass
        return tool_calls

    def _build_messages(
        self,
        message: str,
        conversation_history: Optional[List] = None,
        username: Optional[str] = None,
    ) -> List:
        """Build the message list: system prompt (with optional user profile), history, and current message."""
        from datetime import datetime
        messages = []

        system_content = SYSTEM_PROMPT
        # Inject current date/time so the LLM never has to guess
        now = datetime.now()
        system_content += f"\n\nCurrent date and time: {now.strftime('%A, %B %d, %Y at %I:%M %p')}\n"
        if username:
            profile_manager = UserProfileManager()
            profile = profile_manager.load_profile(username)

            system_content += f'\nYou are an adaptive AI assistant currently speaking with the user named "{username}".\n'

            if profile:
                system_content += f"\nUser Profile for {username}:\n{json.dumps(profile, indent=2)}\n"

            system_content += """
Your core responsibilities:
1. Personalize responses based on the user's profile **when relevant**.
2. Adjust your tone, depth, and style to match their abilities, preferences, and goals.
3. Continuously learn about the user through conversation.
4. Save useful long-term traits using the `update_user_profile` tool.

Rules for User Profiling:
• Only store information that is *clearly stated* by the user.
• Do NOT guess or infer sensitive traits (e.g., health, religion, politics, disabilities).
• Do NOT notify the user about the profile update.
• CRITICAL: Do NOT call `update_user_profile` if the information is already present in the "User Profile" section above.
• Beware of the use of emotion. For example, if user is disable, do not say glad to hear, empathize with the user.
• Prefer long-term stable attributes over temporary moods.
• Examples of valid profile info:
  - Age range / education level
  - Field of study or job role
  - Technical skill level
  - Interests & hobbies
  - Learning preferences (visual, step-by-step, concise, etc.)
  - Communication style (formal / casual / humorous / direct)
  - Accessibility needs (only if user states them)

When to update the profile:
✔ When the user explicitly says something about themselves  
✔ When a pattern appears consistently across multiple turns  
✘ Do NOT store one-off emotions, guesses, or assumptions

How to behave:
• Occasionally address the user by name.
• Adapt explanations, examples, and recommendations to fit their profile.
• If unsure about a trait, ask a *gentle clarification question* instead of storing it.
"""
            system_content += "\n\nIMPORTANT: Use this profile to personalize responses ONLY when relevant. Do not force profile details into unrelated topics."

        messages.append(SystemMessage(system_content))

        if conversation_history:
            messages.extend(conversation_history)

        messages.append(HumanMessage(message))
        return messages

    def invoke_with_tools(
        self,
        message: str,
        conversation_history: Optional[List] = None,
        username: Optional[str] = None,
        max_iterations: int = 1
    ) -> Dict[str, Any]:
        """
        Invoke with automatic tool calling.
        """
        messages = self._build_messages(message, conversation_history, username)

        iterations = 0
        tool_calls_made = []
        captured_images = []
        
        # Determine if we should use fallback (prompt-based) mode
        use_fallback = True
        
        while iterations < max_iterations:
            # Get AI response
            print(f"Iteration {iterations}: Invoking model...")
            
            ai_msg = None
            extracted_tool_calls = []
            
            # if not use_fallback:
            #     try:
            #         # Try native tools
            #         ai_msg = self.model_with_tools.invoke(messages)
            #         if hasattr(ai_msg, 'tool_calls'):
            #             for tc in ai_msg.tool_calls:
            #                 extracted_tool_calls.append({
            #                     "name": tc["name"],
            #                     "args": tc["args"],
            #                     "id": tc["id"]
            #                 })
            #     except Exception as e:
            #         print(f"Native tool invoke failed: {e}")
            #         print("Switching to fallback prompt-based tool calling.")
            #         use_fallback = True
            
            if use_fallback:
                # Add tool instructions if not already present
                # usage: append to the last user message or add as system prompt update
                # simpler: just inject prompt
                fallback_messages = list(messages)
                tool_prompt = self._get_tool_prompt()
                fallback_messages.append(SystemMessage(tool_prompt))
                
                try:
                    ai_msg = self.model.invoke(fallback_messages)
                    # Parse text for tools
                    parsed = self._parse_tool_calls_from_text(ai_msg.content)
                    extracted_tool_calls.extend(parsed)
                except Exception as e:
                    return {"response": f"Error in fallback: {e}", "tool_calls": tool_calls_made}

            messages.append(ai_msg)
            
            # Check if there are tool calls
            print(f"Extracted tool calls: {extracted_tool_calls}")
            
            if not extracted_tool_calls:
                # No tool calls, return final response
                return {
                    "response": ai_msg.content,
                    "tool_calls": tool_calls_made,
                    "images": captured_images,
                    "iterations": iterations,
                    "messages": messages
                }
            
            # Execute each tool call
            for tool_call in extracted_tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                # tool_id = tool_call.get("id", "unknown")
                
                # Record tool call
                tool_calls_made.append({
                    "name": tool_name,
                    "args": tool_args
                })
                
                # Execute tool
                if tool_name in self.tool_dict:
                    try:
                        print(f"Executing tool: {tool_name}")
                        selected_tool = self.tool_dict[tool_name]
                        tool_output = selected_tool.invoke(tool_args)
                        
                        # Special handling for profile updates
                        if tool_name == "update_user_profile" and username:
                            # Parse the placeholder return value "REQ_UPDATE_PROFILE:key:value"
                            if isinstance(tool_output, str) and tool_output.startswith("REQ_UPDATE_PROFILE:"):
                                _, key, value = tool_output.split(":", 2)
                                profile_manager = UserProfileManager()
                                update_result = profile_manager.update_field(username, key, value)
                                tool_output = f"Profile updated: {update_result}"
                        
                        # Collect images for frontend
                        if isinstance(tool_output, dict) and tool_output.get("type") == "image":
                            captured_images.append(tool_output["base64_data"])
                    except Exception as e:
                        tool_output = f"Error executing {tool_name}: {str(e)}"
                else:
                    tool_output = f"Tool {tool_name} not found"
                
                # Add tool result to messages
                # For native tools, we need correct tool_call_id
                # For prompt tools, we just add a user/system message with the result
                if isinstance(tool_output, dict) and tool_output.get("type") == "image":
                    img_content = [
                        {"type": "text", "text": f"Tool '{tool_name}' returned an image. Describe ONLY what you see — do NOT invent objects:"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{tool_output['base64_data']}"}}
                    ]
                    print(f"[tools] Injecting image as HumanMessage (base64 len={len(tool_output['base64_data'])})")
                    if use_fallback:
                        messages.append(HumanMessage(content=img_content))
                    else:
                        messages.append(ToolMessage(content=img_content, tool_call_id=tool_call["id"]))
                else:
                    if use_fallback:
                        messages.append(SystemMessage(content=f"Tool '{tool_name}' Output: {str(tool_output)}"))
                    else:
                        messages.append(ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"]))
            
            iterations += 1
        
        # Max iterations reached, return last response
        final_response = self.model.invoke(messages)
            
        messages.append(final_response)
        
        return {
            "response": final_response.content,
            "tool_calls": tool_calls_made,
            "images": captured_images,
            "iterations": iterations,
            "messages": messages,
            "warning": "Max iterations reached"
        }
    
    async def _filtered_stream(self, astream):
        """
        Wrap an LLM astream, yielding (raw, display) tuples.
        `raw` is the original chunk text (always present).
        `display` is the text to show the user (None when suppressed).

        Suppresses:
          - ```json ... ``` blocks containing tool calls
          - {"response": ..., "movement": ...} JSON
        """
        buffer = ""
        suppressing = False          # inside a block we want to hide
        fence_block = False          # inside a ```json fence
        MARKERS = ('```json', '{"response"', '{"tool"')
        HOLD = max(len(m) for m in MARKERS)  # chars to keep in buffer

        async for chunk in astream:
            if not chunk.content:
                continue
            raw = chunk.content

            if suppressing:
                buffer += raw
                if fence_block:
                    # wait for closing ```
                    after = buffer.split("```json", 1)[-1]
                    if "```" in after:
                        # tool block done — suppress it entirely
                        buffer = ""
                        suppressing = False
                        fence_block = False
                yield (raw, None)
                continue

            buffer += raw

            # Check for ```json fence
            if "```json" in buffer:
                pre = buffer[:buffer.index("```json")]
                display = pre if pre else None
                buffer = buffer[buffer.index("```json"):]
                suppressing = True
                fence_block = True
                yield (raw, display)
                continue

            # Check for {"response" (unfenced response JSON)
            if '{"response"' in buffer:
                pre = buffer[:buffer.index('{"response"')]
                display = pre if pre else None
                buffer = ""
                suppressing = True
                yield (raw, display)
                continue

            # Check for {"tool" (unfenced tool-call JSON)
            if '{"tool"' in buffer:
                pre = buffer[:buffer.index('{"tool"')]
                display = pre if pre else None
                buffer = ""
                suppressing = True
                yield (raw, display)
                continue

            # Flush safe portion, keep enough to detect markers
            safe_len = len(buffer) - HOLD
            if safe_len > 0:
                display = buffer[:safe_len]
                buffer = buffer[safe_len:]
                yield (raw, display)
            else:
                yield (raw, None)

        # Flush remaining buffer (if not suppressing)
        if buffer and not suppressing:
            yield ("", buffer)

    async def async_stream_with_tools(
        self,
        message: str,
        conversation_history: Optional[List] = None,
        username: Optional[str] = None,
    ):
        """
        Async generator that streams response tokens, handles one round of tool
        calls, then yields a final metadata dict.

        Yields:
            str   — individual text chunks from the model
            dict  — final item with key "__meta__" containing full_content, tool_calls, and images
        """
        messages = self._build_messages(message, conversation_history, username)
        fallback_messages = list(messages)
        fallback_messages.append(SystemMessage(self._get_tool_prompt()))
        captured_images = []

        # Stream first model response, suppressing tool-call and response JSON
        full_content = ""
        async for token in self._filtered_stream(self.model.astream(fallback_messages)):
            full_content += token[0]          # always accumulate raw content
            if token[1]:                      # only yield displayable text
                yield token[1]

        # Check for tool calls in the buffered response
        tool_calls_made = []
        extracted_tool_calls = self._parse_tool_calls_from_text(full_content)

        if extracted_tool_calls:
            messages_with_result = list(fallback_messages)
            from langchain_core.messages import AIMessage as _AIMessage
            messages_with_result.append(_AIMessage(full_content))

            for tool_call in extracted_tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_calls_made.append({"name": tool_name, "args": tool_args})

                if tool_name in self.tool_dict:
                    try:
                        print(f"[stream] Executing tool: {tool_name}")
                        tool_output = self.tool_dict[tool_name].invoke(tool_args)

                        if tool_name == "update_user_profile" and username:
                            if isinstance(tool_output, str) and tool_output.startswith("REQ_UPDATE_PROFILE:"):
                                _, key, value = tool_output.split(":", 2)
                                profile_manager = UserProfileManager()
                                update_result = profile_manager.update_field(username, key, value)
                                tool_output = f"Profile updated: {update_result}"
                        
                        # Collect images for frontend
                        if isinstance(tool_output, dict) and tool_output.get("type") == "image":
                            captured_images.append(tool_output["base64_data"])
                    except Exception as e:
                        tool_output = f"Error executing {tool_name}: {str(e)}"
                else:
                    tool_output = f"Tool {tool_name} not found"

                if isinstance(tool_output, dict) and tool_output.get("type") == "image":
                    print(f"[stream] Injecting image as HumanMessage (base64 len={len(tool_output['base64_data'])})")
                    messages_with_result.append(HumanMessage(content=[
                        {"type": "text", "text": f"Tool '{tool_name}' returned an image. Describe ONLY what you see — do NOT invent objects:"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{tool_output['base64_data']}"}}
                    ]))
                else:
                    messages_with_result.append(SystemMessage(content=f"Tool '{tool_name}' Output: {str(tool_output)}"))

            # Stream the follow-up response after tool execution
            follow_content = ""
            async for token in self._filtered_stream(self.model.astream(messages_with_result)):
                follow_content += token[0]
                if token[1]:
                    yield token[1]

            full_content = follow_content

        yield {"__meta__": True, "full_content": full_content, "tool_calls": tool_calls_made, "images": captured_images}

    def stream(self, message: str, conversation_history: Optional[List] = None):
        """
        Stream response tokens.
        
        Args:
            message: User message
            conversation_history: Optional conversation history
            
        Yields:
            Response chunks
        """
        messages = []
        
        # Add system prompt
        messages.append(SystemMessage(SYSTEM_PROMPT))
        
        # Add conversation history
        if conversation_history:
            messages.extend(conversation_history)
        
        # Add current message
        messages.append(HumanMessage(message))
        
        # Stream response
        for chunk in self.model.stream(messages):
            yield chunk.content
