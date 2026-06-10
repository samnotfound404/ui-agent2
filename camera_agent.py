#!/usr/bin/env python3
"""
Agentic Camera Testing Framework
Uses Gemini Vision-Language Model for automated Samsung camera testing
with uiautomator2 and MCP stateless communication
"""

import json
import time
import re
import base64
import xml.etree.ElementTree as ET
from typing import Optional, Dict, List, Any, Tuple
from dataclasses import dataclass, field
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
    bounds: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x1, y1, x2, y2)
    selected: bool = False

    @property
    def center(self) -> Tuple[int, int]:
        """Return the center point of this element's bounds"""
        x1, y1, x2, y2 = self.bounds
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def has_bounds(self) -> bool:
        """Check if this element has valid bounds"""
        return self.bounds != (0, 0, 0, 0)


def parse_bounds(bounds_str: str) -> Tuple[int, int, int, int]:
    """Parse Android bounds string like '[0,0][1080,2340]' into (x1, y1, x2, y2)"""
    try:
        matches = re.findall(r'\[(\d+),(\d+)\]', bounds_str)
        if len(matches) == 2:
            x1, y1 = int(matches[0][0]), int(matches[0][1])
            x2, y2 = int(matches[1][0]), int(matches[1][1])
            return (x1, y1, x2, y2)
    except (ValueError, IndexError):
        pass
    return (0, 0, 0, 0)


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
            # Map child to parent for robust removal without XPath predicates
            parent_map = {c: p for p in root.iter() for c in p}
            for element in list(parent_map.keys()):
                resource_id = element.attrib.get("resource-id", "")
                if ViewfinderMask.is_filtered(resource_id):
                    parent = parent_map.get(element)
                    if parent is not None:
                        try:
                            parent.remove(element)
                        except ValueError:
                            # Already removed (e.g. parent was removed)
                            pass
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
                bounds_str = node.attrib.get("bounds", "")
                selected = node.attrib.get("selected") == "true"

                # Only include actionable elements
                if clickable or description or text:
                    class_name = node.attrib.get("class", "").split(".")[-1]
                    short_id = resource_id.split("/")[-1] if resource_id else ""
                    bounds = parse_bounds(bounds_str) if bounds_str else (0, 0, 0, 0)

                    element = UIElement(
                        index=counter,
                        type=class_name,
                        id=short_id,
                        description=description,
                        text=text,
                        clickable=clickable,
                        bounds=bounds,
                        selected=selected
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
        # Check env for model name, default to gemini-1.5-flash which has higher free-tier limits
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        self.conversation_history = []
        self.action_history = []

        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            from google.generativeai import GenerativeModel

            self.genai = genai
            self.model = GenerativeModel(self.model_name)
            print(f"[OK] Using model: {self.model_name}")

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

        # Build element listing with bounds and center coordinates
        element_lines = []
        for elem in ui_elements:
            cx, cy = elem.center
            label = elem.text or elem.description or elem.id
            sel_marker = " [SELECTED]" if elem.selected else ""
            click_marker = " (clickable)" if elem.clickable else ""
            bounds_info = f" bounds={elem.bounds} center=({cx},{cy})" if elem.has_bounds else ""
            element_lines.append(
                f"  [{elem.index}] {elem.type}: {label}{click_marker}{sel_marker}{bounds_info}"
            )
        elements_text = "\n".join(element_lines)

        # Build list of valid clickable indices
        valid_indices = [str(elem.index) for elem in ui_elements if elem.clickable]
        valid_indices_text = ", ".join(valid_indices) if valid_indices else "NONE"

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

VALID CLICKABLE INDICES (you MUST use one of these numbers for target_index):
{valid_indices_text}

TASK: Analyze the screenshot and UI hierarchy. Recommend the next action.
For CLICK actions, specify the element's index number (the number in square brackets) as target_index.
The system will automatically tap the center of that element's bounds.

RESPOND WITH JSON:
{{
    "detected_mode": "The camera mode you visually detect in the screenshot (e.g. PHOTO, VIDEO, PORTRAIT, or UNKNOWN)",
    "reasoning": "Brief explanation of what you see and why you chose this action",
    "action_type": "CLICK|SWIPE|WAIT|DONE|PRESS",
    "target_index": <element index number from the list above, or null>,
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
                # Clean up markdown formatting if present
                clean_text = text.strip()
                if clean_text.startswith("```json"):
                    clean_text = clean_text[7:]
                elif clean_text.startswith("```"):
                    clean_text = clean_text[3:]
                if clean_text.endswith("```"):
                    clean_text = clean_text[:-3]

                # Extract JSON from response
                json_start = clean_text.find("{")
                json_end = clean_text.rfind("}") + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = clean_text[json_start:json_end]
                    # Fix potential trailing commas
                    import re
                    json_str = re.sub(r',\s*}', '}', json_str)
                    json_str = re.sub(r',\s*\]', ']', json_str)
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

    # Simulate UI hierarchy (with bounds attributes)
    sample_ui = """
    <hierarchy rotation="0">
        <node index="0" text="Samsung Camera" resource-id="com.sec.android.camera/top_bar" bounds="[0,0][1080,100]" />
        <node index="1" text="Photo" resource-id="com.sec.android.camera/mode_photo" clickable="true" selected="true" bounds="[200,2100][400,2200]" />
        <node index="2" text="Video" resource-id="com.sec.android.camera/mode_video" clickable="true" bounds="[400,2100][600,2200]" />
        <node index="3" text="Portrait" resource-id="com.sec.android.camera/mode_portrait" clickable="true" bounds="[600,2100][800,2200]" />
        <node index="4" text="camera_preview" resource-id="com.sec.android.camera/preview_surface" bounds="[0,100][1080,1900]" />
        <node index="5" text="Capture" resource-id="com.sec.android.camera/shutter_button" clickable="true" bounds="[440,2250][640,2450]" />
        <node index="6" text="Gallery" resource-id="com.sec.android.camera/gallery_thumb" clickable="true" bounds="[900,2250][1050,2450]" />
    </hierarchy>
    """

    # Parse UI
    ui_elements = UIHierarchyParser.parse(sample_ui)
    print(f"\n[UI] Detected UI Elements: {len(ui_elements)}")
    for elem in ui_elements[:5]:
        cx, cy = elem.center
        print(f"   [{elem.index}] {elem.type}: {elem.text or elem.description} center=({cx},{cy}) sel={elem.selected}")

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
