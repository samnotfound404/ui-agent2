#!/usr/bin/env python3
"""
Camera Testing Orchestrator
Coordinates device automation, VLM agent, and MCP communication
Windows compatible version (no emoji)
"""

import os
import json
import time
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv

# Import our modules
from camera_agent import CameraTestingAgent, ActionType
from device_manager import DeviceManager, TestSession


class TestLogger:
    """Detailed structured logger for test runs.
    Writes a JSONL file capturing every request/response cycle."""

    def __init__(self, mode: str, objective: str):
        os.makedirs("logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join("logs", f"test_{mode}_{timestamp}.jsonl")
        self.entries = []
        self._write_entry({
            "event": "TEST_START",
            "mode": mode,
            "objective": objective,
            "timestamp": datetime.now().isoformat()
        })
        print(f"  [LOG] Logging to {self.log_path}")

    def _write_entry(self, entry: dict):
        """Append a single JSON line to the log file"""
        self.entries.append(entry)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def log_cycle(self, cycle: int, prompt_sent: str, screenshot_path: str,
                  llm_response: dict, action_executed: str, status: str,
                  valid_ids: list, detected_mode: str):
        """Log one full request-response-action cycle"""
        self._write_entry({
            "event": "CYCLE",
            "cycle": cycle,
            "timestamp": datetime.now().isoformat(),
            "request": {
                "prompt_length_chars": len(prompt_sent),
                "prompt_preview": prompt_sent[:300] + "...",
                "screenshot": screenshot_path,
            },
            "response": llm_response,
            "validation": {
                "valid_ids_on_screen": valid_ids,
                "target_element": llm_response.get("target_element"),
                "was_valid": str(llm_response.get("target_element")) in valid_ids
                             if llm_response.get("target_element") else True,
                "detected_mode": detected_mode,
            },
            "execution": {
                "action": action_executed,
                "status": status,
            }
        })

    def log_event(self, event_type: str, details: dict):
        """Log a special event (stall, mode drift, thermal, etc.)"""
        self._write_entry({
            "event": event_type,
            "timestamp": datetime.now().isoformat(),
            **details
        })

    def log_result(self, final_status: str, cycles: int, actions: int):
        """Log the final test outcome"""
        self._write_entry({
            "event": "TEST_END",
            "timestamp": datetime.now().isoformat(),
            "final_status": final_status,
            "total_cycles": cycles,
            "total_actions": actions,
        })
        print(f"  [LOG] Test log saved: {self.log_path}")


class CameraTestingOrchestrator:
    """Main orchestrator for camera testing workflow"""

    def __init__(self, device_serial: Optional[str] = None):
        """Initialize orchestrator"""
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not set in .env")

        self.agent = CameraTestingAgent(self.api_key)
        self.device = DeviceManager(device_serial)
        self.session = TestSession(self.device) if self.device.is_connected else None

        print("[INIT] Camera Testing Orchestrator Initialized")
        print(f"   Device connected: {self.device.is_connected}")
        print(f"   VLM model: {self.agent.model_name}")

    def navigate_to_mode(self, target_mode: str, max_attempts: int = 10) -> bool:
        """Navigate to target camera mode via carousel"""
        print(f"\n[NAV] Navigating to {target_mode} mode...")

        for attempt in range(max_attempts):
            hierarchy = self.device.get_ui_hierarchy()
            if not hierarchy:
                return False

            if target_mode.lower() in hierarchy.lower():
                print(f"[OK] Reached {target_mode} mode")
                return True

            print(f"  Swiping... (attempt {attempt + 1}/{max_attempts})")
            self.device.swipe("left", 200)
            time.sleep(1.0)

        print(f"[FAIL] Failed to reach {target_mode} mode")
        return False

    def execute_test_cycle(
        self,
        mode: str,
        objective: str,
        max_cycles: int = 20
    ) -> dict:
        """Execute one complete test cycle"""

        if not self.device.is_connected:
            print("[ERROR] Device not connected")
            return {"status": "failed", "reason": "device_disconnected"}

        print(f"\n[TEST] Starting test cycle: {objective}")
        print("=" * 60)

        # Navigate to mode
        if not self.navigate_to_mode(mode):
            return {"status": "failed", "reason": "navigation_failed"}

        cycle_count = 0
        test_complete = False
        consecutive_waits = 0

        # Initialize structured logger
        test_logger = TestLogger(mode, objective)

        while cycle_count < max_cycles and not test_complete:
            print(f"\n> Cycle {cycle_count + 1}/{max_cycles}")

            # Check thermal state
            if hasattr(self.device, 'check_thermal_state') and self.device.check_thermal_state():
                print("[WARN] Device is overheating. Pausing for 30 seconds to cool down...")
                time.sleep(30.0)

            # Check for overlays
            self.device.check_system_overlays()
            time.sleep(0.5)

            # D1 FIX: Capture hierarchy FIRST, then screenshot immediately after
            # to minimize the time gap between the two captures
            hierarchy = self.device.get_ui_hierarchy()
            screenshot_path = self.device.get_screenshot()

            if not screenshot_path or not hierarchy:
                print("[ERROR] Failed to capture state")
                break
                
            # Empty XML recovery
            if len(hierarchy) < 50 or "node" not in hierarchy.lower():
                print("[WARN] Empty or truncated UI hierarchy detected. Skipping Gemini call and waiting.")
                try:
                    os.remove(screenshot_path)
                except:
                    pass
                cycle_count += 1
                time.sleep(2.0)
                continue

            # Send to Gemini VLM for analysis
            print("  [VLM] Analyzing with Gemini...")
            action_data, prompt_sent = self.agent.analyze_screenshot(
                screenshot_path,
                hierarchy,
                mode,
                objective,
                self.agent.action_history
            )

            reasoning = action_data.get("reasoning", "")
            action_type = action_data.get("action_type", "WAIT")
            target_element = action_data.get("target_element", None)
            confidence = action_data.get("confidence", 0.0)
            detected_mode = action_data.get("detected_mode", "UNKNOWN")

            print(f"  [INFO] {reasoning[:80]}")
            print(f"  [ACTION] {action_type} (confidence: {confidence:.0%})")
            print(f"  [MODE] LLM detected: {detected_mode}")

            # E1 FIX: LLM-driven mode verification
            # Instead of brittle string matching on the XML hierarchy,
            # trust the LLM's visual judgment of the current mode
            if detected_mode.upper() not in ("UNKNOWN", mode.upper()):
                print(f"[ERROR] LLM detects mode '{detected_mode}' but expected '{mode}'")
                print("[WARN] Mode drift detected via VLM, ending test to preserve validity")
                test_logger.log_event("MODE_DRIFT", {
                    "expected_mode": mode, "detected_mode": detected_mode,
                    "cycle": cycle_count + 1
                })
                if self.session:
                    self.session.record_result("MODE_DRIFT", "failed", f"Expected {mode}, LLM saw {detected_mode}")
                test_complete = True
                try:
                    os.remove(screenshot_path)
                except:
                    pass
                cycle_count += 1
                continue

            # A3 FIX: Consecutive WAIT stall detection
            if action_type == "WAIT":
                consecutive_waits += 1
                if consecutive_waits >= 3:
                    print("[WARN] Agent stalled: 3 consecutive WAITs. Forcing test completion.")
                    if self.session:
                        self.session.record_result("STALL", "failed", "3 consecutive WAITs")
                    test_complete = True
                    try:
                        os.remove(screenshot_path)
                    except:
                        pass
                    cycle_count += 1
                    continue
            else:
                consecutive_waits = 0

            # Execute action
            status = "unknown"

            if action_type == "CLICK" and target_element:
                # A2 FIX: Validate target_element against parsed UI elements
                from camera_agent import UIHierarchyParser
                parsed_elements = UIHierarchyParser.parse(hierarchy)
                valid_ids = [elem.id for elem in parsed_elements if elem.id]

                target_str = str(target_element)
                if target_str in valid_ids or target_str == "NONE":
                    print(f"  -> Clicking element {target_str}")
                    status = "success" if self.device.click_element(target_str) else "failed"
                else:
                    print(f"  [WARN] LLM returned unknown element_id '{target_str}'. Valid IDs: {valid_ids[:5]}...")
                    print(f"  [WARN] Skipping click to prevent misclick. Logging as hallucination.")
                    status = "hallucination"

                self.agent.log_action("CLICK", target_str)

            elif action_type == "SWIPE":
                params = action_data.get("parameters", {})
                direction = params.get("direction", "left")
                print(f"  -> Swiping {direction}")
                status = "success" if self.device.swipe(direction) else "failed"
                self.agent.log_action("SWIPE", direction)

            elif action_type == "WAIT":
                print(f"  -> Waiting for stabilization")
                status = "success" if self.device.wait_for_stable_state() else "timeout"
                self.agent.log_action("WAIT", None)

            elif action_type == "PRESS":
                params = action_data.get("parameters", {})
                key = params.get("key", "back")
                print(f"  -> Pressing {key}")
                status = "success" if self.device.press_key(key) else "failed"
                self.agent.log_action("PRESS", key)

            elif action_type == "DONE":
                print(f"  [DONE] Test objective complete")
                status = "success"
                test_complete = True

            # Record result
            if self.session:
                self.session.record_result(action_type, status, reasoning)

            # Log the complete cycle
            try:
                # We need valid_ids for the log. If it wasn't a CLICK, we might not have computed it.
                from camera_agent import UIHierarchyParser
                parsed_elements = UIHierarchyParser.parse(hierarchy)
                valid_ids = [elem.id for elem in parsed_elements if elem.id]
                
                test_logger.log_cycle(
                    cycle=cycle_count + 1,
                    prompt_sent=prompt_sent,
                    screenshot_path=screenshot_path,
                    llm_response=action_data,
                    action_executed=action_type,
                    status=status,
                    valid_ids=valid_ids,
                    detected_mode=detected_mode
                )
            except Exception as e:
                print(f"[WARN] Failed to log cycle: {e}")

            # Clean up screenshot
            try:
                os.remove(screenshot_path)
            except:
                pass

            cycle_count += 1

        final_status = "success" if test_complete else "max_cycles_reached"
        print("\n" + "=" * 60)
        print(f"[{final_status.upper()}] Test cycle complete: {cycle_count} cycles executed")

        test_logger.log_result(final_status, cycle_count, len(self.agent.action_history))

        return {
            "status": final_status,
            "cycles": cycle_count,
            "actions_logged": len(self.agent.action_history),
            "log_file": test_logger.log_path
        }

    def generate_report(self, results: list, timestamp: str):
        """Generate a markdown report of the button tests"""
        os.makedirs("logs", exist_ok=True)
        report_path = os.path.join("logs", f"report_PHOTO_NESTED_{timestamp}.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# PHOTO Mode Nested Systematic Test Report\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("| Element Path | Bounds | Click Status | VLM Observation |\n")
            f.write("|---|---|---|---|\n")
            for r in results:
                f.write(f"| {r['label']} | {r['bounds']} | {r['status']} | {r['observation']} |\n")
        print(f"\n[REPORT] Saved to {report_path}")

    def run_nested_photo_test(self, max_base_buttons: int = 50):
        """Systematically test base buttons and explore their nested sub-menus (Depth 1)"""
        print("\n[SUITE] Running Systematic PHOTO Mode Nested Test")
        print("=" * 60)
        if not self.device.is_connected:
            print("[ERROR] Device not connected")
            return

        if not self.navigate_to_mode("PHOTO"):
            return

        self.device.wait_for_stable_state()
        base_hierarchy = self.device.get_ui_hierarchy()
        if not base_hierarchy:
            return

        from camera_agent import UIHierarchyParser
        base_elements = UIHierarchyParser.parse(base_hierarchy)
        base_clickable = [e for e in base_elements if e.clickable and e.has_bounds]
        base_ids = set((e.text or "") + (e.description or "") + str(e.bounds) for e in base_clickable)
        print(f"[INFO] Found {len(base_clickable)} base clickable elements.")

        results = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for idx, base_elem in enumerate(base_clickable[:max_base_buttons]):
            base_label = base_elem.text or base_elem.description or base_elem.id or f"Base_{base_elem.index}"
            print(f"\n> Testing Base Button {idx+1}/{len(base_clickable)}: '{base_label}'")
            
            # Ensure camera app is running
            try:
                if self.device.device:
                    self.device.device.app_start("com.sec.android.camera")
                    time.sleep(0.5)
            except Exception:
                pass
            
            # 1. Click Base Button
            cx, cy = base_elem.center
            click_status = "success" if self.device.click_at_coordinates(cx, cy) else "failed"
            
            # FAST CAPTURE for transient dialogs
            time.sleep(0.5) 
            nested_hierarchy = self.device.get_ui_hierarchy()
            nested_screenshot = self.device.get_screenshot()
            
            nested_elements = []
            if nested_hierarchy:
                all_nested = UIHierarchyParser.parse(nested_hierarchy)
                nested_clickable = [e for e in all_nested if e.clickable and e.has_bounds]
                
                # Diffing: Find elements that were NOT in base_hierarchy
                for ne in nested_clickable:
                    ne_id = (ne.text or "") + (ne.description or "") + str(ne.bounds)
                    if ne_id not in base_ids:
                        nested_elements.append(ne)

            if not nested_elements:
                # No nested elements, standard observation
                print(f"  -> No nested UI detected. Recording base action.")
                observation = "Failed to capture state"
                if nested_screenshot and nested_hierarchy:
                    action_data, _ = self.agent.analyze_screenshot(
                        nested_screenshot, nested_hierarchy, "PHOTO", 
                        f"I just clicked '{base_label}'. What changed?", []
                    )
                    observation = action_data.get("reasoning", "").replace("\n", " ")
                    try: os.remove(nested_screenshot)
                    except Exception: pass
                
                results.append({
                    "label": base_label,
                    "bounds": base_elem.bounds,
                    "status": click_status,
                    "observation": observation
                })
            else:
                # Nested elements found! Explore them.
                print(f"  -> Nested UI Detected! Found {len(nested_elements)} new items.")
                for n_idx, nested_elem in enumerate(nested_elements):
                    nested_label = nested_elem.text or nested_elem.description or nested_elem.id or f"Nested_{nested_elem.index}"
                    print(f"    > Testing Nested Button {n_idx+1}/{len(nested_elements)}: '{nested_label}'")
                    
                    # Ensure the nested dialog is still open. If not, re-open it.
                    current_h = self.device.get_ui_hierarchy()
                    dialog_open = False
                    if current_h:
                        curr_parsed = UIHierarchyParser.parse(current_h)
                        n_id = (nested_elem.text or "") + (nested_elem.description or "") + str(nested_elem.bounds)
                        dialog_open = any(((e.text or "") + (e.description or "") + str(e.bounds)) == n_id for e in curr_parsed)
                    
                    if not dialog_open:
                        print("      -> Dialog disappeared. Re-opening base button.")
                        self.device.click_at_coordinates(cx, cy)
                        time.sleep(0.5)
                        
                    # Click nested button
                    nx, ny = nested_elem.center
                    nested_click_status = "success" if self.device.click_at_coordinates(nx, ny) else "failed"
                    time.sleep(1.0)
                    
                    # Observe nested result
                    res_screenshot = self.device.get_screenshot()
                    res_hierarchy = self.device.get_ui_hierarchy()
                    nested_observation = "Failed to capture state"
                    
                    if res_screenshot and res_hierarchy:
                        action_data, _ = self.agent.analyze_screenshot(
                            res_screenshot, res_hierarchy, "PHOTO", 
                            f"I clicked '{base_label}' which opened a menu, and then I clicked '{nested_label}'. What changed?", []
                        )
                        nested_observation = action_data.get("reasoning", "").replace("\n", " ")
                        try: os.remove(res_screenshot)
                        except Exception: pass
                    
                    results.append({
                        "label": f"{base_label} -> {nested_label}",
                        "bounds": nested_elem.bounds,
                        "status": nested_click_status,
                        "observation": nested_observation
                    })
                    
                    # Safely recover to base viewfinder if we got dragged into a full-screen menu
                    curr_h2 = self.device.get_ui_hierarchy()
                    if curr_h2:
                        parsed2 = UIHierarchyParser.parse(curr_h2)
                        in_base2 = any((e.text or e.description or "").strip().upper() == "PHOTO" for e in parsed2)
                        if not in_base2:
                            print("      -> State drifted from viewfinder. Pressing back to recover.")
                            self.device.press_key("back")
                            time.sleep(0.5)
            
            # Return to base state before testing next base button
            curr_hierarchy = self.device.get_ui_hierarchy()
            in_base_state = False
            if curr_hierarchy:
                parsed_after = UIHierarchyParser.parse(curr_hierarchy)
                in_base_state = any((e.text or e.description or "").strip().upper() == "PHOTO" for e in parsed_after)
                
            if not in_base_state:
                print("  -> Sub-menu detected or state drifted. Pressing back to recover.")
                self.device.press_key("back")
                time.sleep(0.5)
                
            self.navigate_to_mode("PHOTO", max_attempts=2)
            time.sleep(0.5)
            
        self.generate_report(results, timestamp)
        return results

    def cleanup(self):
        """Clean up resources"""
        self.device.disconnect()


def demo_mode():
    """Run in demo mode (no real device)"""
    print("\n[DEMO] DEMO MODE (No Real Device)")
    print("=" * 60)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found")
        return

    try:
        agent = CameraTestingAgent(api_key)
        print("[OK] Camera Testing Agent ready")
        print(f"   Model: {agent.model_name}")
        print(f"   MCP enabled: Yes (stateless communication)")

        print("\n[ACTIONS] Available Actions:")
        for action in ActionType:
            print(f"   * {action.value}")

        print("\nTo use with real device:")
        print("   1. Connect Android device via USB")
        print("   2. Enable USB debugging")
        print("   3. Install: pip install uiautomator2")
        print("   4. Run: python orchestrator.py")

    except Exception as e:
        print(f"[ERROR] {e}")


def device_mode(device_serial: Optional[str] = None):
    """Run with real device"""
    load_dotenv()

    try:
        orchestrator = CameraTestingOrchestrator(device_serial)

        if not orchestrator.device.is_connected:
            print("\n[ERROR] Unable to connect to device")
            print("Switching to DEMO MODE\n")
            demo_mode()
            return

        orchestrator.run_nested_photo_test()
        orchestrator.cleanup()

    except Exception as e:
        print(f"[ERROR] {e}")


def main():
    """Main entry point"""
    load_dotenv()

    print("\n[CAMERA] Agentic Camera Testing Framework")
    print("=" * 60)

    device_mode()


if __name__ == "__main__":
    main()
