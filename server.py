#!/usr/bin/env python3
"""
Simple MCP Server implementation with Gemini Flash API
Demonstrates stateless API communication patterns
"""

import json
import os
from dotenv import load_dotenv
from typing import Optional, Dict, List, Any

load_dotenv()


class MCPRequest:
    """Represents an MCP request"""
    def __init__(self, role: str, content: str):
        self.role = role  # "user" or "assistant"
        self.content = content
    
    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


class MCPResponse:
    """Represents an MCP response"""
    def __init__(self, status: str, data: Optional[str] = None, error: Optional[str] = None):
        self.status = status  # "success" or "error"
        self.data = data
        self.error = error
    
    def to_dict(self) -> dict:
        result = {"status": self.status}
        if self.data:
            result["data"] = self.data
        if self.error:
            result["error"] = self.error
        return result
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class GeminiMCPServer:
    """MCP Server for Gemini Flash API"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            from google.generativeai import GenerativeModel
            self.model = GenerativeModel("gemini-2.0-flash")
        except ImportError:
            print("[ERROR] google-generativeai not installed")
            print("Install with: pip install google-generativeai python-dotenv")
            raise
    
    def process_message(self, request: MCPRequest) -> MCPResponse:
        """Process a single message (stateless)"""
        try:
            response = self.model.generate_content(request.content)
            text = response.text
            return MCPResponse(status="success", data=text)
        except Exception as e:
            return MCPResponse(status="error", error=str(e))
    
    def process_conversation(self, messages: List[MCPRequest]) -> MCPResponse:
        """Process multi-turn conversation with explicit context"""
        try:
            # Build conversation text with context
            conversation_text = "\n".join([
                f"{msg.role}: {msg.content}"
                for msg in messages
            ])
            
            response = self.model.generate_content(conversation_text)
            text = response.text
            return MCPResponse(status="success", data=text)
        except Exception as e:
            return MCPResponse(status="error", error=str(e))


def demo():
    """Demonstration of MCP Server usage"""
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found in .env")
        return
    
    print("[OK] Gemini Flash MCP Server Demo\n")
    print("=" * 60)
    
    try:
        server = GeminiMCPServer(api_key)
    except ImportError:
        return
    
    # Demo 1: Single message (stateless)
    print("\n--- Demo 1: Single Message (Stateless) ---")
    request1 = MCPRequest("user", "What is MCP? Keep it brief.")
    response1 = server.process_message(request1)
    print(f"Request: {request1.to_dict()}")
    print(f"Response: {response1.to_json()}")
    
    # Demo 2: Multi-turn conversation
    print("\n--- Demo 2: Multi-turn Conversation ---")
    messages = [
        MCPRequest("user", "Tell me a fun fact about Python."),
        MCPRequest("assistant", "Python was named after the comedy group 'Monty Python', not the snake!"),
        MCPRequest("user", "That's cool! What else is interesting?")
    ]
    
    response2 = server.process_conversation(messages)
    print(f"Conversation ({len(messages)} messages):")
    for msg in messages:
        print(f"  {msg.role}: {msg.content[:50]}...")
    print(f"\nResponse: {response2.to_json()}")
    
    print("\n" + "=" * 60)
    print("[OK] Demo complete!")


if __name__ == "__main__":
    demo()
