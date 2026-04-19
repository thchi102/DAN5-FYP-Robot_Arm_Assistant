import asyncio
import os
import sys

# Add app-interface to path
sys.path.append(os.path.join(os.path.dirname(__file__), "app-interface"))

from llm_client import LLMClient
from memory import ConversationMemory

async def main():
    llm = LLMClient()
    from llm_client import PromptClassifier
    classifier = PromptClassifier()
    memory = ConversationMemory(window_size=10)
    
    # Practical and realistic task as requested
    msg1 = "put the bottle in the box"
    
    print(f"\n--- First Request: '{msg1}' ---")
    classification1 = classifier.classify(msg1)
    print(f"Classification 1: {classification1['category']}")
    
    msg_with_class1 = f"Intent classification: {classification1['category']} \n\n" + msg1
    history = memory.get_messages()
    
    result1 = llm.invoke_with_tools(message=msg_with_class1, conversation_history=history)
    print("Response 1:", result1.get('response', 'No response'))
    print("Tool calls 1:", result1.get('tool_calls', []))
    
    # Update memory using original message (not prefixed one)
    memory.add_exchange(msg1, result1.get('response', ''))
    
    print(f"\n--- Second Request (Same as First): '{msg1}' ---")
    classification2 = classifier.classify(msg1)
    print(f"Classification 2: {classification2['category']}")
    
    msg_with_class2 = f"Intent classification: {classification2['category']} \n\n" + msg1
    history = memory.get_messages()
    result2 = llm.invoke_with_tools(message=msg_with_class2, conversation_history=history)
    print("Response 2:", result2.get('response', 'No response'))
    print("Tool calls 2:", result2.get('tool_calls', []))

    memory.add_exchange(msg1, result2.get('response', ''))

    # --- Third Request (Same as First) ---
    print(f"\n--- Third Request (Same as First): '{msg1}' ---")
    classification3 = classifier.classify(msg1)
    print(f"Classification 3: {classification3['category']}")
    
    msg_with_class3 = f"Intent classification: {classification3['category']} \n\n" + msg1
    history = memory.get_messages()
    result3 = llm.invoke_with_tools(message=msg_with_class3, conversation_history=history)
    print("Response 3:", result3.get('response', 'No response'))
    print("Tool calls 3:", result3.get('tool_calls', []))

    memory.add_exchange(msg1, result3.get('response', ''))
    
    print("\n--- Memory ---")
    print(memory.get_messages())

if __name__ == "__main__":
    asyncio.run(main())
