#!/usr/bin/env python3
"""
Agentic Camera Testing Framework
Uses Gemini Vision-Language Model for automated Samsung camera testing
with uiautomator2 and MCP stateless communication
"""

import json
import time
import base64
import xml.etree.ElementTree as ET
from typing import Optional, Dict, List, Any
from dataclasses import dataclass
from enum import Enum
import os
from dotenv import load_dotenv

load_dotenv()


class ActionType(Enum):
    CLICK = "CLICK"
    SWIPE = "SWIPE"
    DONE = "DONE"
    WAIT = "WAIT"
    PRESS = "PRESS"


@dataclass
class UIElement:
    """Represents a UI element for interaction"""
    index: int
    type: str
    id: str
    description: str
    text: str
    clickable: bool = True
    bounds: str = ""           # raw bounds string e.g. "[0,0][1080,200]"
    center: tuple = (0, 0)     # computed (cx, cy)
    has_bounds: bool = False
    selected: bool = False
    enabled: bool = True
    checked: bool = False
    long_clickable: bool = False

    @staticmethod
    def parse_bounds(bounds_str: str):
        """Parse '[left,top][right,bottom]' into (left, top, right, bottom) and center."""
        import re
        match = re.findall(r'\[(\d+),(\d+)\]', bounds_str)
        if len(match) == 2:
            left, top = int(match[0][0]), int(match[0][1])
            right, bottom = int(match[1][0]), int(match[1][1])
            cx = (left + right) // 2
            cy = (top + bottom) // 2
            return (left, top, right, bottom), (cx, cy)
        return None, (0, 0)

    def fingerprint(self) -> str:
        """Unique identity for this element across captures."""
        return f"{self.id}|{self.text}|{self.description}|{self.bounds}"


class ViewfinderMask:
    """Filters viewfinder (live camera feed) from UI hierarchy"""

    PREVIEW_KEYWORDS = [
        "preview", "viewfinder", "texturetarget", "surfaceview",
        "camera_view", "preview_container", "video_preview"
    ]

    @staticmethod
    def is_filtered(resource_id: str) -> bool:
        """Check if element should be filtered (viewfinder area)"""
        resource_id_lower = resource_id.lower()
        return any(keyword in resource_id_lower for keyword in ViewfinderMask.PREVIEW_KEYWORDS)

    @staticmethod
    def filter_xml(raw_xml: str) -> str:
        """Remove viewfinder elements from UI hierarchy"""
        try:
            root = ET.fromstring(raw_xml)
            # Find and remove viewfinder elements
            for element in root.findall(".//*/"):
                resource_id = element.attrib.get("resource-id", "")
                if ViewfinderMask.is_filtered(resource_id):
                    parent = root.find(".//*[.//{}]".format(element.tag))
                    if parent is not None:
                        parent.remove(element)
            return ET.tostring(root, encoding='unicode')
        except Exception as e:
            print(f"Warning: Failed to filter XML: {e}")
            return raw_xml


class UIHierarchyParser:
    """Parses Android UI hierarchy XML into clean elements"""

    @staticmethod
    def parse(raw_xml: str) -> List[UIElement]:
        """Extract actionable elements from UI hierarchy"""
        try:
            # Filter out viewfinder
            filtered_xml = ViewfinderMask.filter_xml(raw_xml)
            root = ET.fromstring(filtered_xml)

            elements = []
            counter = 1

            for node in root.iter():
                resource_id = node.attrib.get("resource-id", "")

                # Skip certain elements
                if ViewfinderMask.is_filtered(resource_id):
                    continue

                clickable = node.attrib.get("clickable") == "true"
                description = node.attrib.get("content-desc", "").strip()
                text = node.attrib.get("text", "").strip()

                # Only include actionable elements
                if clickable or description or text:
                    class_name = node.attrib.get("class", "").split(".")[-1]
                    short_id = resource_id.split("/")[-1] if resource_id else ""

                    # Parse bounds
                    bounds_str = node.attrib.get("bounds", "")
                    has_bounds = False
                    center = (0, 0)
                    if bounds_str:
                        parsed, center = UIElement.parse_bounds(bounds_str)
                        has_bounds = parsed is not None

                    element = UIElement(
                        index=counter,
                        type=class_name,
                        id=short_id,
                        description=description,
                        text=text,
                        clickable=clickable,
                        bounds=bounds_str,
                        center=center,
                        has_bounds=has_bounds,
                        selected=node.attrib.get("selected") == "true",
                        enabled=node.attrib.get("enabled", "true") == "true",
                        checked=node.attrib.get("checked") == "true",
                        long_clickable=node.attrib.get("long-clickable") == "true",
                    )
                    elements.append(element)
                    counter += 1

            return elements
        except Exception as e:
            print(f"Error parsing UI hierarchy: {e}")
            return []


class CameraTestingAgent:
    """MCP-based agentic camera testing framework using Gemini Vision"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.model_name = "gemini-2.5-flash-image"  # Best for vision
        self.conversation_history = []
        self.action_history = []

        self.ollama_model = os.getenv("OLLAMA_MODEL")
        self.ollama_url = os.getenv("OLLAMA_URL")
        
        if self.ollama_url and self.ollama_model:
            self.model_name = self.ollama_model
            self.use_ollama = True
            print(f"[OK] Using Ollama model: {self.model_name} at {self.ollama_url}")
        else:
            self.use_ollama = False
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                from google.generativeai import GenerativeModel
    
                self.genai = genai
                self.model = GenerativeModel(self.model_name)
                print(f"[OK] Using Gemini model: {self.model_name}")
    
            except Exception as e:
                print(f"[ERROR] Failed to initialize Gemini: {e}")
                raise

    def encode_image(self, image_path: str) -> str:
        """Encode image to base64 for API transmission"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.standard_b64encode(image_file.read()).decode("utf-8")
        except Exception as e:
            print(f"Error encoding image: {e}")
            return ""

    def build_visions_prompt(
        self,
        ui_elements: List[UIElement],
        mode: str,
        objective: str,
        action_history: List[str]
    ) -> str:
        """Build vision-language prompt for Gemini"""

        elements_text = "\n".join([
            f"  [{elem.index}] {elem.type}: {elem.text or elem.description} (id: {elem.id})"
            for elem in ui_elements
        ])

        # Build explicit list of valid IDs the LLM can target
        valid_ids = [elem.id for elem in ui_elements if elem.id and elem.clickable]
        valid_ids_text = ", ".join(valid_ids) if valid_ids else "NONE"

        history_text = " -> ".join(action_history) if action_history else "None"

        prompt = f"""You are an automated camera app testing agent for Samsung Camera.

[CRITICAL CONSTRAINTS]
- You are operating in {mode.upper()} MODE ONLY
- DO NOT SWIPE LEFT or RIGHT during testing (this leaves {mode} mode)
- DO NOT PRESS BACK KEY (this exits the camera app)
- DO NOT NAVIGATE AWAY from {mode}
- DO NOT click the main Camera Settings gear icon that opens the full-screen deep settings menu.
- You SHOULD interact with on-screen quick toggles (Flash, Timer, Aspect Ratio, Resolution like 50MP/200MP, Zoom, etc.) as long as they keep you in the viewfinder.
- If you detect you are no longer in {mode} mode or are trapped inside a full-screen settings menu, respond with "action_type": "DONE"

CURRENT STATE:
- Mode: {mode}
- Objective: {objective}
- Previous actions: {history_text}

VISIBLE UI ELEMENTS (filtered viewfinder):
{elements_text}

VALID CLICKABLE IDs (you MUST only use one of these for target_element):
{valid_ids_text}

TASK: Analyze the screenshot and UI hierarchy. Recommend the next action.

RESPOND WITH JSON:
{{
    "detected_mode": "The camera mode you visually detect in the screenshot (e.g. PHOTO, VIDEO, PORTRAIT, or UNKNOWN)",
    "reasoning": "Brief explanation of what you see and why you chose this action",
    "action_type": "CLICK|SWIPE|WAIT|DONE|PRESS",
    "target_element": "element_id from the VALID CLICKABLE IDs list above, or NONE",
    "parameters": {{"direction": "left/right/up/down", "distance": 200}},
    "confidence": 0.0-1.0
}}

Only respond with valid JSON."""

        return prompt

    def analyze_screenshot(
        self,
        screenshot_path: str,
        ui_xml: str,
        mode: str,
        objective: str,
        action_history: List[str]
    ) -> tuple:
        """Send screenshot + UI to Gemini for analysis.
        Returns: (action_data_dict, prompt_text_str)"""

        prompt = ""
        try:
            # Parse UI hierarchy
            ui_elements = UIHierarchyParser.parse(ui_xml)

            if not ui_elements:
                print("[WARN] No UI elements detected")
                ui_elements = []

            # Build prompt
            prompt = self.build_visions_prompt(
                ui_elements, mode, objective, action_history
            )

            # Send to model
            if getattr(self, 'use_ollama', False):
                import requests
                
                payload = {
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json"
                }
                
                # Try to attach image
                try:
                    with open(screenshot_path, "rb") as image_file:
                        import base64
                        image_base64 = base64.b64encode(image_file.read()).decode('utf-8')
                        payload["images"] = [image_base64]
                except Exception as e:
                    print(f"[WARN] Could not load image for Ollama: {e}")
                    
                try:
                    resp = requests.post(f"{self.ollama_url}/api/generate", json=payload)
                    resp.raise_for_status()
                    text = resp.json().get("response", "")
                except Exception as e:
                    print(f"[ERROR] Ollama request failed: {e}")
                    text = ""
            else:
                # Send to Gemini with image
                try:
                    # Try with image first
                    import PIL.Image
                    image = PIL.Image.open(screenshot_path)
    
                    response = self.model.generate_content([prompt, image])
                    text = response.text
    
                except Exception as e:
                    print(f"[INFO] Vision analysis unavailable ({e}), using text-only")
                    # Fallback to text-only analysis
                    response = self.model.generate_content(prompt)
                    text = response.text

            # Parse response
            try:
                # Extract JSON from response
                json_start = text.find("{")
                json_end = text.rfind("}") + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = text[json_start:json_end]
                    action_data = json.loads(json_str)
                    return action_data, prompt
                else:
                    return {
                        "reasoning": "Failed to parse response",
                        "action_type": "WAIT",
                        "confidence": 0.0
                    }, prompt
            except json.JSONDecodeError as e:
                print(f"[WARN] Failed to parse model response: {e}")
                print(f"Response: {text[:200]}")
                return {
                    "reasoning": "JSON parsing error",
                    "action_type": "WAIT",
                    "confidence": 0.0
                }, prompt

        except Exception as e:
            print(f"[ERROR] Failed to analyze screenshot: {e}")
            return {"action_type": "WAIT", "confidence": 0.0}, prompt

    def log_action(self, action_type: str, target: Optional[str] = None):
        """Log action for MCP context"""
        action = f"{action_type}"
        if target:
            action += f"({target})"
        self.action_history.append(action)

    def get_session_context(self) -> Dict[str, Any]:
        """Get current session context for MCP (stateless)"""
        return {
            "total_actions": len(self.action_history),
            "action_history": self.action_history,  # Full history
            "model": self.model_name,
            "timestamp": time.time()
        }

    def analyze_for_exploration(
        self,
        screenshot_path: str,
        ui_xml: str,
        exploration_journal: str,
        nav_path: List[str],
        depth: int
    ) -> tuple:
        """Specialized analysis for UI exploration.
        Returns (action_data_dict, prompt_text_str).
        
        The LLM is asked to pick the next unexplored button or say DONE_EXPLORING.
        """
        prompt = ""
        try:
            ui_elements = UIHierarchyParser.parse(ui_xml)
            if not ui_elements:
                ui_elements = []

            element_lines = []
            for elem in ui_elements:
                if hasattr(elem, 'center'):
                    cx, cy = elem.center
                    bounds_info = f" center=({cx},{cy})"
                elif hasattr(elem, 'bounds'):
                    bounds_info = f" bounds={elem.bounds}"
                else:
                    bounds_info = ""
                label = elem.text or elem.description or elem.id
                click_marker = " (clickable)" if elem.clickable else ""
                element_lines.append(
                    f"  [{elem.index}] {elem.type}: {label}{click_marker}{bounds_info}"
                )
            elements_text = "\n".join(element_lines)

            valid_indices = [str(elem.index) for elem in ui_elements if elem.clickable]
            valid_indices_text = ", ".join(valid_indices) if valid_indices else "NONE"

            path_text = " -> ".join(nav_path) if nav_path else "PHOTO mode base screen"

            prompt = f"""You are an automated UI exploration agent for Samsung Camera app.
Your goal is to systematically explore every interactive element on this screen and its sub-menus.

[CURRENT LOCATION]
Navigation path: {path_text}
Exploration depth: {depth}

[EXPLORATION JOURNAL - what we have already tested]
{exploration_journal if exploration_journal else "(Nothing explored yet)"}

[RULES]
- Pick ONE unexplored clickable element to test next
- NEVER click mode-switching buttons (PORTRAIT, VIDEO, MORE, FUN, NIGHT, PRO, etc.) as they leave PHOTO mode
- NEVER click 'Take picture' or shutter buttons during exploration
- NEVER press the BACK key or swipe to navigate away
- Prefer buttons that look like they open menus/dialogs/dropdowns (Flash, Timer, Filters, Settings, Aspect Ratio, Resolution)
- If ALL interesting buttons on this screen have already been explored, respond with action_type: "DONE_EXPLORING"
- If you see a dialog/dropdown/menu on screen, explore its items before saying DONE_EXPLORING

[VISIBLE UI ELEMENTS]
{elements_text}

[VALID CLICKABLE INDICES]
{valid_indices_text}

RESPOND WITH JSON:
{{
    "reasoning": "What you see on screen and why you chose this element (or why you are done)",
    "action_type": "CLICK" or "DONE_EXPLORING",
    "target_index": <element index number from the list, or null if DONE_EXPLORING>,
    "target_label": "human-readable name of the element you are clicking",
    "ui_classification": "viewfinder" or "dropdown" or "dialog" or "settings_page" or "other",
    "confidence": 0.0-1.0
}}

Only respond with valid JSON."""

            # Send to model
            if getattr(self, 'use_ollama', False):
                import requests

                payload = {
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json"
                }

                try:
                    with open(screenshot_path, "rb") as image_file:
                        image_base64 = base64.b64encode(image_file.read()).decode('utf-8')
                        payload["images"] = [image_base64]
                except Exception as e:
                    print(f"[WARN] Could not load image for Ollama: {e}")

                try:
                    resp = requests.post(f"{self.ollama_url}/api/generate", json=payload)
                    resp.raise_for_status()
                    text = resp.json().get("response", "")
                except Exception as e:
                    print(f"[ERROR] Ollama request failed: {e}")
                    text = ""
            else:
                try:
                    import PIL.Image
                    image = PIL.Image.open(screenshot_path)
                    response = self.model.generate_content([prompt, image])
                    text = response.text
                except Exception as e:
                    print(f"[INFO] Vision analysis unavailable ({e}), using text-only")
                    response = self.model.generate_content(prompt)
                    text = response.text

            # Parse response
            try:
                clean_text = text.strip()
                if clean_text.startswith("```json"):
                    clean_text = clean_text[7:]
                elif clean_text.startswith("```"):
                    clean_text = clean_text[3:]
                if clean_text.endswith("```"):
                    clean_text = clean_text[:-3]

                json_start = clean_text.find("{")
                json_end = clean_text.rfind("}") + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = clean_text[json_start:json_end]
                    import re
                    json_str = re.sub(r',\s*}', '}', json_str)
                    json_str = re.sub(r',\s*\]', ']', json_str)
                    action_data = json.loads(json_str)
                    return action_data, prompt
                else:
                    return {
                        "reasoning": "Failed to parse response",
                        "action_type": "DONE_EXPLORING",
                        "confidence": 0.0
                    }, prompt
            except json.JSONDecodeError as e:
                print(f"[WARN] Failed to parse exploration response: {e}")
                return {
                    "reasoning": "JSON parsing error",
                    "action_type": "DONE_EXPLORING",
                    "confidence": 0.0
                }, prompt

        except Exception as e:
            print(f"[ERROR] Failed in exploration analysis: {e}")
            return {"action_type": "DONE_EXPLORING", "confidence": 0.0}, prompt

    def observe_click_result(
        self,
        element_label: str,
        pre_elements_summary: str,
        post_elements_summary: str,
        new_elements_summary: str,
        disappeared_summary: str,
    ) -> dict:
        """Smart LLM Observer to mitigate Samsung edge cases.
        Uses text-only XML summaries to deduce if we left the app, opened a popup, etc.
        """
        prompt = f"""You are an intelligent UI observer for the Samsung Camera app.
I just clicked the element '{element_label}'. Your job is to analyze the XML differences and classify what happened.

ELEMENTS BEFORE CLICK:
{pre_elements_summary}

ELEMENTS AFTER CLICK:
{post_elements_summary}

NEW ELEMENTS THAT APPEARED:
{new_elements_summary}

ELEMENTS THAT DISAPPEARED:
{disappeared_summary}

CRITICAL RULES:
1. "Gallery/Settings" Trap: If dozens of elements disappeared and completely new elements appeared (especially with labels like 'Albums', 'Pictures', 'Settings', 'Wi-Fi'), we left the camera app. Set "context_changed_or_left_app" to true.
2. Sub-Dialog / Permission Prompt: If a prompt appeared with buttons like 'Allow', 'Deny', 'Cancel', 'Reset', set "is_popup_or_permission_prompt" to true.
3. Scrollable List: If you see elements indicating a scrollable list (e.g. resolutions, filters, "ScrollView", "RecyclerView"), set "is_scrollable_list" to true.
4. Toggle: If an element's text or description just changed from 'On' to 'Off' or gained a 'selected'/'checked' state, classification is "toggle".
5. Dialog: If a dropdown menu or bottom sheet with new camera options opened, classification is "dialog".
6. Mode Change: Look at the active/selected mode in the AFTER CLICK summary (e.g., 'PHOTO', 'VIDEO').

RESPOND STRICTLY WITH JSON:
{{
    "context_changed_or_left_app": true or false,
    "is_popup_or_permission_prompt": true or false,
    "is_scrollable_list": true or false,
    "result_classification": "toggle" or "dialog" or "visual_change" or "no_change" or "error",
    "active_camera_mode": "PHOTO" or "VIDEO" or "PORTRAIT" or "UNKNOWN"
}}

Only respond with valid JSON."""

        try:
            if getattr(self, 'use_ollama', False):
                import requests
                payload = {
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json"
                }
                resp = requests.post(f"{self.ollama_url}/api/generate", json=payload)
                resp.raise_for_status()
                text = resp.json().get("response", "")
            else:
                response = self.model.generate_content(prompt)
                text = response.text

            # Parse JSON
            clean = text.strip()
            if clean.startswith("```json"): clean = clean[7:]
            elif clean.startswith("```"): clean = clean[3:]
            if clean.endswith("```"): clean = clean[:-3]

            json_start = clean.find("{")
            json_end = clean.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                import re
                json_str = clean[json_start:json_end]
                json_str = re.sub(r',\s*}', '}', json_str)
                json_str = re.sub(r',\s*\]', ']', json_str)
                return json.loads(json_str)

        except Exception as e:
            print(f"[WARN] Observation LLM call failed: {e}")

        return {
            "context_changed_or_left_app": False,
            "is_popup_or_permission_prompt": False,
            "is_scrollable_list": False,
            "result_classification": "unknown",
            "active_camera_mode": "UNKNOWN"
        }


def demo_simulation():
    """Simulate camera testing workflow"""

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found in .env")
        return

    print("[CAMERA] Agentic Camera Testing Framework")
    print("=" * 60)

    try:
        agent = CameraTestingAgent(api_key)
    except Exception as e:
        print(f"[ERROR] Failed to initialize agent: {e}")
        return

    # Simulate test parameters
    test_params = {
        "mode": "PHOTO",
        "objective": "Test photo capture in portrait mode",
    }

    print(f"\n[CONFIG] Test Config:")
    print(f"   Mode: {test_params['mode']}")
    print(f"   Objective: {test_params['objective']}")

    # Simulate UI hierarchy
    sample_ui = """
    <hierarchy rotation="0">
        <node index="0" text="Samsung Camera" resource-id="com.sec.android.camera/top_bar" />
        <node index="1" text="Photo" resource-id="com.sec.android.camera/mode_photo" clickable="true" />
        <node index="2" text="Video" resource-id="com.sec.android.camera/mode_video" clickable="true" />
        <node index="3" text="Portrait" resource-id="com.sec.android.camera/mode_portrait" clickable="true" />
        <node index="4" text="camera_preview" resource-id="com.sec.android.camera/preview_surface" />
        <node index="5" text="Capture" resource-id="com.sec.android.camera/shutter_button" clickable="true" />
        <node index="6" text="Gallery" resource-id="com.sec.android.camera/gallery_thumb" clickable="true" />
    </hierarchy>
    """

    # Parse UI
    ui_elements = UIHierarchyParser.parse(sample_ui)
    print(f"\n[UI] Detected UI Elements: {len(ui_elements)}")
    for elem in ui_elements[:5]:
        print(f"   [{elem.index}] {elem.type}: {elem.text or elem.description}")

    # Show context
    context = agent.get_session_context()
    print(f"\n[MCP] Context (Stateless):")
    print(f"   Model: {context['model']}")
    print(f"   Actions tracked: {context['total_actions']}")

    print("\n" + "=" * 60)
    print("[OK] Framework initialized and ready for testing")
    print("\nTo use with real device:")
    print("  1. Connect Android device via USB")
    print("  2. Install uiautomator2: pip install uiautomator2")
    print("  3. Call agent.analyze_screenshot() with real screenshots")


if __name__ == "__main__":
    demo_simulation()
