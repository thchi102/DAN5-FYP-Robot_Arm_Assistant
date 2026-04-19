"""
Agent tools for the LLM to use.
Add custom tools here to extend agent capabilities.
"""
from http import client
from urllib import response

from langchain.tools import tool
# from duckduckgo_images_api import search as duckduckgo_image_search
import os
import requests
from datetime import datetime
import socket
import cv2
import base64

@tool
def get_current_date():
    """Returns today's date."""
    return datetime.now().strftime("%A, %B %d, %Y")

@tool
def get_current_time():
    """Returns the current time."""
    return datetime.now().strftime("%H:%M:%S")

@tool
def search_web(query: str) -> str:
    """Search the web using Serper for real-time information."""
    
    print('use search web')
    try:
        print("============================")
        print(query)
        print("============================")

        api_key = os.environ.get("SERPER_API_KEY")
        if not api_key:
            return "Search failed: SERPER_API_KEY environment variable is not set"
            
        url = "https://google.serper.dev/search"
        payload = {"q": query, "num": 5}
        headers = {
            'X-API-KEY': api_key,
            'Content-Type': 'application/json'
        }
        
        response = requests.post(url, headers=headers, json=payload, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = data.get("organic", [])
        if results:
            result = "\n".join(
                f"{r.get('title', '')}: {r.get('snippet', '')}" for r in results
            )
        else:
            result = "No results found."

        print("============================")
        print(result)
        print("============================")
        return result
    except Exception as e:
        return f"Search failed: {str(e)}"

# @tool
# def search_image(query: str, max_images=10) -> str:
#     """
#     Search for images on DuckDuckGo and return a list of image URLs.
#     Args:
#         query: The search term for images.
#         max_results: Number of images to return (default 5).
#     """
#     results = []
#     with DDGS() as ddgs:
#         # The images method returns a generator
#         ddgs_gen = ddgs.images(
#             keywords=query,
#             region="wt-wt",
#             safesearch="moderate",
#             max_results=max_images
#         )
#         for r in ddgs_gen:
#             results.append(r.get("image"))
#             if len(results) >= max_images:
#                 break
#     return results


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Example: '2 + 2' or '10 * 5'."""
    try:
        # Safe evaluation using ast
        import ast
        import operator
        
        # Allowed operators
        operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,
        }
        
        def eval_expr(node):
            if isinstance(node, ast.Num):
                return node.n
            elif isinstance(node, ast.BinOp):
                return operators[type(node.op)](eval_expr(node.left), eval_expr(node.right))
            elif isinstance(node, ast.UnaryOp):
                return operators[type(node.op)](eval_expr(node.operand))
            else:
                raise ValueError(f"Unsupported operation: {type(node)}")
        
        result = eval_expr(ast.parse(expression, mode='eval').body)
        return str(result)
    except Exception as e:
        return f"Calculation error: {str(e)}"


@tool
def update_user_profile(key: str, value: str) -> str:
    """
    Update the user's persistent profile with a new fact or preference.
    Use this to remember important details like favorite color, hobbies, or how they like to be addressed.
    
    IMPORTANT: Do NOT call this tool if the information is already present in the User Profile shown in the system prompt.
    Only call this for NEW or CHANGED information.
    Do NOT store transient events such as tool failures, technical errors, connectivity issues, or temporary problems.
    Only store stable, long-term user traits and preferences.
    
    Args:
        key: The category of the information (e.g., 'favorite_color', 'hobby', 'communication_style', 'location', 'physical_ability')
        value: The detail to remember (e.g., 'blue', 'playing chess', 'concise and formal')
    """
    return f"REQ_UPDATE_PROFILE:{key}:{value}"


# ─── Shared helper ────────────────────────────────────────────────────────────
ROBOT_SERVER_HOST = "0.0.0.0"
ROBOT_SERVER_PORT = 8082
ROBOT_SERVER_TIMEOUT = 300.0   # VLA inference can take a while; set a generous timeout


def _send_to_robot_server(message: str) -> str:
    """Low-level helper: send a message to combined_server.py and return its reply."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(ROBOT_SERVER_TIMEOUT)
        s.connect((ROBOT_SERVER_HOST, ROBOT_SERVER_PORT))
        s.sendall(message.encode("utf-8"))
        response = s.recv(1024).decode("utf-8")
        s.close()
        return "success"
    except Exception as e:
        return f"error: {e}"


@tool
def execute_movement(movement_name: str) -> str:
    """
    Execute a predefined robot movement by name.
    The movement must have a corresponding JSON file on the server
    (e.g. 'wave_hello', 'happy_dance', 'sad_droop', 'none').

    Args:
        movement_name: The name of the movement to execute (without '.json').
    """
    response = _send_to_robot_server(movement_name)
    if response.startswith("success"):
        return f"Movement '{movement_name}' executed successfully."
    return f"Failed to execute movement '{movement_name}'. Server response: {response}"


@tool
def invoke_vla_model(instruction: str) -> str:
    """
    Invoke the VLA (Vision-Language-Action) model with a specific natural-language instruction. 
    The robot will use its physical arm to autonomously execute a task.

    CRITICAL: ONLY use this for execution of a specific physical task (e.g. 'pick up the blue block').
    Do NOT use this for "looking" or "seeing" what is around; use 'take_photo' for that.
    you are provided with 4 VLA instructions you can use for common robot movements:
        - "Bring me the brown coffee bottle."
        - "Pick up the blue Oreo and put it in the hand."
        - "Put the red screwdriver into my hand."
        - "Put the paper balls into the box to clean the table."
    based on the user request, you can choose one of the above instructions to invoke the VLA model. ONLY USE THE EXACT INSTRUCTION IF IT MATCHES THE USER REQUEST. For example, if the user says "I want the Oreo", you can use "Pick up the blue Oreo and put it in the hand." If the user says "I want the coffee", you can use "Bring me the brown coffee bottle."

    Args:
        instruction: Natural-language task description for the robot to EXECUTE.
    """
    # Prefix with 'vla:' so combined_server.py routes to VLA inference
    response = _send_to_robot_server(f"vla:{instruction}")
    if response.startswith("success"):
        return f"VLA task completed: '{instruction}'."
    return f"VLA task failed for '{instruction}'. Server response: {response}"


CAMERA_SOURCE = "laptop"  # Options: "laptop", "cam"

@tool
def take_photo() -> dict:
    """
    Snaps a photo from the system camera for you (Gemma) to see and reason about.
    Returns visual information that you can use to answer questions, clarify needs,
    or identify which objects are on the desk before you decide to act.
    
    ALWAYS use this first if the user's request is vague (e.g. "I'm thirsty")
    or if you need to know what is in front of the robot.
    """
    if CAMERA_SOURCE == "laptop":
        try:
            import time
            cap = cv2.VideoCapture(12)
            if not cap.isOpened():
                return {"error": "Could not open camera."}
            
            # Allow camera to warm up / adjust auto-exposure
            # Capture several frames and discard them
            for _ in range(5):
                cap.read()
                time.sleep(0.1)
                
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                print("Error: OpenCV ret is False after warm-up")
                # Return a tiny red pixel as a debug placeholder
                red_dot = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
                return {"type": "image", "base64_data": red_dot, "error": "Capture failed"}
            
            # Encode with slightly higher quality
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            _, buffer = cv2.imencode('.jpg', frame, encode_param)
            base64_image = base64.b64encode(buffer).decode('utf-8')
            print(f"Captured image successfully, base64 length: {len(base64_image)}")
            return {"type": "image", "base64_data": base64_image}
        except Exception as e:
            print(f"Camera Exception: {e}")
            return {"error": f"Camera error: {str(e)}"}
    else:
        # Lab Cam...

        return {"error": "camera branch not implemented yet."}


# List of all available tools
AVAILABLE_TOOLS = [
    get_current_date,
    get_current_time,
    search_web,
    calculate,
    update_user_profile,
    execute_movement,
    invoke_vla_model,
    take_photo,
]


def get_tools():
    """Return all available tools for the agent."""
    return AVAILABLE_TOOLS
