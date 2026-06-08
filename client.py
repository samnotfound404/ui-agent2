#!/usr/bin/env python3
"""
Gemini Flash + MCP Client
Stateless API communication using Model Context Protocol
"""

import os
import json
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

class MCPClient:
    """Simple MCP client for Gemini Flash API"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.conversation_history = []
        
        # Import Google Generative AI SDK
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            from google.generativeai import GenerativeModel
            self.model = GenerativeModel("gemini-2.0-flash")
        except ImportError:
            print("[ERROR] google-generativeai not installed")
            print("Install with: pip install google-generativeai python-dotenv")
            raise
    
    def chat(self, user_message: str) -> str:
        """
        Send a message and get response.
        All context is passed in request (MCP principle: stateless).
        """
        # Add user message to local history
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        try:
            # Format messages for Gemini API
            messages = []
            for msg in self.conversation_history:
                messages.append(msg["content"])
            
            # Send full conversation context (all at once)
            full_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in self.conversation_history])
            
            from google.generativeai import GenerativeModel
            response = GenerativeModel("gemini-2.0-flash").generate_content(full_text)
            
            assistant_message = response.text
            
            # Store response in local history only
            self.conversation_history.append({
                "role": "assistant", 
                "content": assistant_message
            })
            
            return assistant_message
            
        except Exception as e:
            return f"Error: {str(e)}"
    
    def clear_history(self):
        """Reset conversation history"""
        self.conversation_history = []
    
    def get_history_length(self) -> int:
        """Get number of messages in history"""
        return len(self.conversation_history)


def main():
    """Interactive CLI for Gemini Flash MCP Client"""
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found in .env file")
        print("Please add your Gemini API key to .env")
        return
    
    print("[OK] Gemini Flash MCP Client")
    print("[MCP] Stateless API Communication (no server-side context storage)")
    print('Type "clear" to reset history, "exit" to quit\n')
    
    try:
        client = MCPClient(api_key)
    except ImportError:
        return
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == "exit":
                print("Goodbye!")
                break
            
            if user_input.lower() == "clear":
                client.clear_history()
                print("[OK] Conversation history cleared\n")
                continue
            
            print("\n[...] Processing...")
            response = client.chat(user_input)
            print(f"\nAssistant: {response}\n")
            print(f"\n[MCP] Messages in history: {client.get_history_length()}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"[ERROR] {e}\n")


if __name__ == "__main__":
    main()
