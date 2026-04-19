"""
Conversation memory management using LangChain.
"""
from typing import List, Dict, Any
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage


class ConversationMemory:
    """Manages conversation history with a sliding window."""

    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self._messages: List[BaseMessage] = []

    def update_window_size(self, size: int):
        """Update the conversation window size."""
        self.window_size = max(1, size)

    def add_exchange(self, user_message: str, ai_response: str):
        """Add a complete conversation exchange."""
        self._messages.append(HumanMessage(content=user_message))
        self._messages.append(AIMessage(content=ai_response))

    def get_messages(self) -> List[BaseMessage]:
        """Return the most recent messages within the window."""
        max_messages = self.window_size * 2  # 2 messages per turn
        return self._messages[-max_messages:] if self._messages else []

    def get_messages_for_context(self, context_window: int = None) -> List[BaseMessage]:
        if context_window is not None:
            self.update_window_size(context_window)
        return self.get_messages()

    def clear(self):
        """Clear all conversation history."""
        self._messages = []

    def get_summary(self) -> Dict[str, Any]:
        messages = self.get_messages()
        return {
            "total_messages": len(messages),
            "user_messages": sum(1 for m in messages if isinstance(m, HumanMessage)),
            "ai_messages": sum(1 for m in messages if isinstance(m, AIMessage)),
            "window_size": self.window_size
        }

import json
import os

PROFILES_FILE = "user_profiles.json"

class UserProfileManager:
    """Manages persistent user profiles."""
    
    def __init__(self, filepath: str = PROFILES_FILE):
        self.filepath = filepath
        self._ensure_file()
    
    def _ensure_file(self):
        """Ensure the JSON file exists."""
        if not os.path.exists(self.filepath):
            with open(self.filepath, 'w') as f:
                json.dump({}, f)
    
    def load_profile(self, username: str) -> Dict[str, Any]:
        """Load a user's profile."""
        try:
            with open(self.filepath, 'r') as f:
                data = json.load(f)
            return data.get(username, {})
        except Exception as e:
            print(f"Error loading profile: {e}")
            return {}
            
    def save_profile(self, username: str, profile_data: Dict[str, Any]):
        """Save/Overwrite a user's profile."""
        try:
            with open(self.filepath, 'r') as f:
                data = json.load(f)
            
            data[username] = profile_data
            
            with open(self.filepath, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving profile: {e}")

    def update_field(self, username: str, key: str, value: Any) -> str:
        """Update a specific field in the user's profile."""
        try:
            with open(self.filepath, 'r') as f:
                data = json.load(f)
            
            user_data = data.get(username, {})
            
            # Check if value is identical
            if key in user_data and user_data[key] == value:
                return f"Value unchanged. {key} is already set to '{value}'."
            
            user_data[key] = value
            data[username] = user_data
            
            with open(self.filepath, 'w') as f:
                json.dump(data, f, indent=2)
            return f"Updated {key} to {value} for {username}."
        except Exception as e:
            return f"Error updating profile: {str(e)}"
