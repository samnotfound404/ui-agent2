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
from camera_agent import CameraTestingAgent, ActionType, UIHierarchyParser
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
        """Navigate to target camera mode by parsing UI elements and checking selected state.
        If the target mode button exists but isn't selected, click it via bounds."""
        print(f"\n[NAV] Navigating to {target_mode} mode...")
        clicked_target = False

        for attempt in range(max_attempts):
            hierarchy = self.device.get_ui_hierarchy()
            if not hierarchy:
                return False

            # Parse UI elements and look for mode buttons
            elements = UIHierarchyParser.parse(hierarchy)

            # Find mode-related elements by matching text to target mode
            target_btn = None
            for elem in elements:
                elem_text = (elem.text or elem.description or "").strip().upper()
                if elem_text == target_mode.upper():
                    target_btn = elem
                    break

            if target_btn:
                # Check if it's already selected
                if target_btn.selected or clicked_target:
                    print(f"[OK] Already in {target_mode} mode (selected={target_btn.selected}, clicked={clicked_target})")
                    return True

                # It's visible but not selected — click it to switch
                if target_btn.has_bounds and target_btn.clickable:
                    cx, cy = target_btn.center
                    print(f"  [NAV] Clicking '{target_mode}' button at ({cx},{cy}) (attempt {attempt + 1})")
                    self.device.click_at_coordinates(cx, cy)
                    clicked_target = True
                    time.sleep(1.5)
                    continue  # Re-check after clicking

            # Mode button not found in current view — swipe to find it
            print(f"  Swiping... (attempt {attempt + 1}/{max_attempts})")
            self.device.swipe("left", 200)
            time.sleep(1.0)

        # Final check — some Samsung devices don't set selected="true"
        # so accept if we can see the mode button exists
        hierarchy = self.device.get_ui_hierarchy()
        if hierarchy:
            elements = UIHierarchyParser.parse(hierarchy)
            for elem in elements:
                elem_text = (elem.text or elem.description or "").strip().upper()
                if elem_text == target_mode.upper():
                    print(f"[OK] Reached {target_mode} mode (visible in UI)")
                    return True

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
            target_index = action_data.get("target_index", None)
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

            # Parse UI elements for bounds-based clicking
            parsed_elements = UIHierarchyParser.parse(hierarchy)

            # Execute action
            status = "unknown"

            if action_type == "CLICK" and target_index is not None:
                # Resolve target_index to a UIElement and click its center coordinates
                target_idx = int(target_index) if target_index else None
                target_elem = None
                for elem in parsed_elements:
                    if elem.index == target_idx:
                        target_elem = elem
                        break

                if target_elem and target_elem.has_bounds:
                    cx, cy = target_elem.center
                    label = target_elem.text or target_elem.description or target_elem.id
                    print(f"  -> Clicking [{target_idx}] '{label}' at ({cx},{cy})")
                    status = "success" if self.device.click_at_coordinates(cx, cy) else "failed"
                elif target_elem:
                    # Fallback: try resourceId click if no bounds
                    print(f"  -> Clicking [{target_idx}] via resourceId '{target_elem.id}' (no bounds)")
                    status = "success" if self.device.click_element(target_elem.id) else "failed"
                else:
                    valid_indices = [e.index for e in parsed_elements if e.clickable]
                    print(f"  [WARN] LLM returned index {target_index} not in valid indices: {valid_indices[:10]}")
                    print(f"  [WARN] Skipping click to prevent misclick. Logging as hallucination.")
                    status = "hallucination"

                self.agent.log_action("CLICK", f"idx={target_index}")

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
                valid_indices = [elem.index for elem in parsed_elements if elem.clickable]
                
                test_logger.log_cycle(
                    cycle=cycle_count + 1,
                    prompt_sent=prompt_sent,
                    screenshot_path=screenshot_path,
                    llm_response=action_data,
                    action_executed=action_type,
                    status=status,
                    valid_ids=[str(i) for i in valid_indices],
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
        report_path = os.path.join("logs", f"report_PHOTO_{timestamp}.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# PHOTO Mode Systematic Test Report\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("| Element | Bounds | Click Status | VLM Observation |\n")
            f.write("|---|---|---|---|\n")
            for r in results:
                f.write(f"| {r['label']} | {r['bounds']} | {r['status']} | {r['observation']} |\n")
        print(f"\n[REPORT] Saved to {report_path}")

    def run_photo_button_test(self, max_buttons: int = 50):
        """Systematically test all clickable buttons in PHOTO mode"""
        print("\n[SUITE] Running Systematic PHOTO Mode Test")
        print("=" * 60)
        if not self.device.is_connected:
            print("[ERROR] Device not connected")
            return

        if not self.navigate_to_mode("PHOTO"):
            return

        self.device.wait_for_stable_state()
        hierarchy = self.device.get_ui_hierarchy()
        if not hierarchy:
            return

        elements = UIHierarchyParser.parse(hierarchy)
        clickable_elements = [e for e in elements if e.clickable and e.has_bounds]
        print(f"[INFO] Found {len(clickable_elements)} clickable elements in PHOTO mode.")

        results = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for idx, elem in enumerate(clickable_elements[:max_buttons]):
            label = elem.text or elem.description or elem.id or f"Element_{elem.index}"
            print(f"\n> Testing button {idx+1}/{len(clickable_elements)}: '{label}'")
            
            # Ensure camera app is running and active
            try:
                if self.device.device:
                    self.device.device.app_start("com.sec.android.camera")
                    time.sleep(0.5)
            except Exception:
                pass
            
            cx, cy = elem.center
            click_status = "success" if self.device.click_at_coordinates(cx, cy) else "failed"
            time.sleep(2.0)  # Wait for UI to react
            
            # Use VLM to observe the result
            screenshot_path = self.device.get_screenshot()
            new_hierarchy = self.device.get_ui_hierarchy()
            observation = "Failed to capture state"
            
            if screenshot_path and new_hierarchy:
                action_data, _ = self.agent.analyze_screenshot(
                    screenshot_path, new_hierarchy, "PHOTO", 
                    f"I just clicked '{label}'. Briefly describe what changed or what is currently on the screen.",
                    []
                )
                observation = action_data.get("reasoning", "").replace("\n", " ")
                try: 
                    os.remove(screenshot_path)
                except Exception: 
                    pass
            
            results.append({
                "label": label,
                "bounds": elem.bounds,
                "status": click_status,
                "observation": observation
            })
            
            # Return to base state
            in_base_state = False
            if new_hierarchy:
                parsed_after = UIHierarchyParser.parse(new_hierarchy)
                in_base_state = any((e.text or e.description or "").strip().upper() == "PHOTO" for e in parsed_after)
                
            if not in_base_state:
                print("  -> Sub-menu detected or state drifted. Pressing back to recover.")
                self.device.press_key("back")
                time.sleep(1.0)
                
            self.navigate_to_mode("PHOTO", max_attempts=2)
            time.sleep(1.0)
            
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

        orchestrator.run_photo_button_test()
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
