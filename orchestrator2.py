#!/usr/bin/env python3
"""
Camera Testing Orchestrator v2 — LLM-Guided Recursive UI Explorer
Explores nested dialog boxes and sub-menus using an Exploration Journal
that gives the LLM full context of what has already been tested.
"""

import os
import json
import time
from datetime import datetime
from typing import Optional, List, Dict
from dotenv import load_dotenv

from camera_agent import CameraTestingAgent, UIHierarchyParser, ActionType
from device_manager import DeviceManager, TestSession


# ---------------------------------------------------------------------------
# Exploration Journal — persistent memory across all LLM calls
# ---------------------------------------------------------------------------

class ExplorationJournal:
    """Tracks every element explored as a tree structure.
    Injected into every LLM prompt so the model knows what was already tested."""

    def __init__(self):
        self.entries: List[Dict] = []
        self._counter = 0

    def add_entry(self, path: List[str], observation: str, ui_classification: str = ""):
        """Record one exploration result.
        path: e.g. ['Flash', 'Flash Auto']
        observation: what happened after clicking
        """
        self._counter += 1
        self.entries.append({
            "id": self._counter,
            "path": list(path),
            "observation": observation,
            "ui_classification": ui_classification,
            "timestamp": datetime.now().isoformat()
        })

    def to_prompt_text(self) -> str:
        """Render the journal as compact text for the LLM prompt."""
        if not self.entries:
            return "(Nothing explored yet)"

        lines = []
        for entry in self.entries:
            depth = len(entry["path"]) - 1
            indent = "  " * depth
            label = entry["path"][-1] if entry["path"] else "?"
            path_str = " -> ".join(entry["path"])
            obs = entry["observation"][:120]
            lines.append(f"{indent}[{entry['id']}] {path_str}: {obs}")

        return "\n".join(lines)

    def is_explored(self, path: List[str]) -> bool:
        """Check if a specific path has already been explored."""
        for entry in self.entries:
            if entry["path"] == path:
                return True
        return False

    def get_explored_labels_at_depth(self, parent_path: List[str]) -> set:
        """Get all labels already explored under a given parent path."""
        labels = set()
        for entry in self.entries:
            if len(entry["path"]) == len(parent_path) + 1:
                if entry["path"][:len(parent_path)] == parent_path:
                    labels.add(entry["path"][-1])
        return labels


# ---------------------------------------------------------------------------
# Test Logger (unchanged from v1)
# ---------------------------------------------------------------------------

class TestLogger:
    """Detailed structured logger for test runs."""

    def __init__(self, mode: str, objective: str):
        os.makedirs("logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join("logs", f"explore_{mode}_{timestamp}.jsonl")
        self._write_entry({
            "event": "EXPLORE_START",
            "mode": mode,
            "objective": objective,
            "timestamp": datetime.now().isoformat()
        })
        print(f"  [LOG] Logging to {self.log_path}")

    def _write_entry(self, entry: dict):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def log_exploration(self, path: List[str], action_data: dict, status: str):
        self._write_entry({
            "event": "EXPLORE_STEP",
            "timestamp": datetime.now().isoformat(),
            "path": path,
            "llm_response": action_data,
            "status": status
        })

    def log_result(self, total_explored: int):
        self._write_entry({
            "event": "EXPLORE_END",
            "timestamp": datetime.now().isoformat(),
            "total_explored": total_explored
        })
        print(f"  [LOG] Exploration log saved: {self.log_path}")


# ---------------------------------------------------------------------------
# Orchestrator v2
# ---------------------------------------------------------------------------

class CameraTestingOrchestrator:
    """LLM-Guided Recursive UI Explorer for Samsung Camera PHOTO mode."""

    # Buttons that must NEVER be clicked (they navigate away from PHOTO)
    FORBIDDEN_LABELS = {
        "PORTRAIT", "VIDEO", "MORE", "FUN", "NIGHT", "PRO", "PANORAMA",
        "FOOD", "SLOW MOTION", "HYPERLAPSE", "SINGLE TAKE",
        "Take picture", "Switch to rear camera", "Switch to front camera",
        "View pictures and videos", "Edge panels"
    }

    def __init__(self, device_serial: Optional[str] = None):
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.agent = CameraTestingAgent(self.api_key)
        self.device = DeviceManager(device_serial)
        self.session = TestSession(self.device) if self.device.is_connected else None
        self.journal = ExplorationJournal()

        print("[INIT] Camera Testing Orchestrator v2 (Deep Explorer)")
        print(f"   Device connected: {self.device.is_connected}")
        print(f"   VLM model: {self.agent.model_name}")

    # ------------------------------------------------------------------
    # Navigation helpers
    # ------------------------------------------------------------------

    def navigate_to_mode(self, target_mode: str, max_attempts: int = 10) -> bool:
        """Navigate to target camera mode via carousel."""
        print(f"\n[NAV] Navigating to {target_mode} mode...")
        clicked_target = False

        for attempt in range(max_attempts):
            hierarchy = self.device.get_ui_hierarchy()
            if not hierarchy:
                return False

            elements = UIHierarchyParser.parse(hierarchy)
            target_btn = None
            for elem in elements:
                elem_text = (elem.text or elem.description or "").strip().upper()
                if elem_text == target_mode.upper():
                    target_btn = elem
                    break

            if target_btn:
                if target_btn.selected or clicked_target:
                    print(f"[OK] In {target_mode} mode")
                    return True
                if target_btn.has_bounds and target_btn.clickable:
                    cx, cy = target_btn.center
                    print(f"  [NAV] Clicking '{target_mode}' at ({cx},{cy})")
                    self.device.click_at_coordinates(cx, cy)
                    clicked_target = True
                    time.sleep(1.5)
                    continue

            print(f"  Swiping... (attempt {attempt + 1}/{max_attempts})")
            self.device.swipe("left", 200)
            time.sleep(1.0)

        # Final fallback
        hierarchy = self.device.get_ui_hierarchy()
        if hierarchy:
            elements = UIHierarchyParser.parse(hierarchy)
            for elem in elements:
                if (elem.text or elem.description or "").strip().upper() == target_mode.upper():
                    print(f"[OK] Reached {target_mode} mode (visible)")
                    return True

        print(f"[FAIL] Failed to reach {target_mode} mode")
        return False

    def recover_to_photo_base(self, max_retries: int = 3) -> bool:
        """Robustly recover to the PHOTO mode viewfinder."""
        for retry in range(max_retries):
            # Ensure camera app is running
            try:
                if self.device.device:
                    self.device.device.app_start("com.sec.android.camera")
                    time.sleep(0.5)
            except Exception:
                pass

            hierarchy = self.device.get_ui_hierarchy()
            if hierarchy:
                elements = UIHierarchyParser.parse(hierarchy)
                in_photo = any(
                    (e.text or e.description or "").strip().upper() == "PHOTO"
                    for e in elements
                )
                if in_photo:
                    return True

            # Not in viewfinder — press back and try navigate
            print(f"  [RECOVER] Pressing back (attempt {retry + 1})")
            self.device.press_key("back")
            time.sleep(0.5)

        return self.navigate_to_mode("PHOTO", max_attempts=3)

    # ------------------------------------------------------------------
    # Core: Recursive exploration
    # ------------------------------------------------------------------

    def _get_element_by_index(self, elements, target_index):
        """Find a parsed UIElement by its index number."""
        for elem in elements:
            if elem.index == target_index:
                return elem
        return None

    def _is_forbidden(self, label: str) -> bool:
        """Check if a label is a forbidden navigation button."""
        return label.strip().upper() in {f.upper() for f in self.FORBIDDEN_LABELS}

    def explore_screen_state(
        self,
        depth: int,
        nav_path: List[str],
        max_depth: int = 2,
        max_actions_per_depth: int = 15,
        test_logger: Optional[TestLogger] = None,
        base_reopen_path: Optional[List[str]] = None
    ):
        """Recursively explore the current screen state.

        depth: current nesting level (0 = base viewfinder)
        nav_path: navigation breadcrumbs e.g. ['Flash'] or ['Flash', 'Flash Auto']
        max_depth: how deep to recurse
        max_actions_per_depth: safety limit per depth level
        base_reopen_path: sequence of clicks to reach this screen from viewfinder
        """

        if depth > max_depth:
            print(f"  {'  ' * depth}[DEPTH] Max depth {max_depth} reached, returning.")
            return

        indent = "  " * depth
        actions_taken = 0

        while actions_taken < max_actions_per_depth:
            actions_taken += 1

            # 1. Capture current state
            screenshot_path = self.device.get_screenshot()
            hierarchy = self.device.get_ui_hierarchy()

            if not screenshot_path or not hierarchy:
                print(f"{indent}[ERROR] Failed to capture state")
                break

            if len(hierarchy) < 50 or "node" not in hierarchy.lower():
                print(f"{indent}[WARN] Empty hierarchy, skipping")
                try: os.remove(screenshot_path)
                except: pass
                time.sleep(1.0)
                continue

            # 2. Ask the LLM what to explore next
            print(f"{indent}[VLM] Asking LLM for next exploration target...")
            action_data, prompt = self.agent.analyze_for_exploration(
                screenshot_path, hierarchy,
                self.journal.to_prompt_text(),
                nav_path, depth
            )

            action_type = action_data.get("action_type", "DONE_EXPLORING")
            target_index = action_data.get("target_index")
            target_label = action_data.get("target_label", "Unknown")
            reasoning = action_data.get("reasoning", "")
            ui_class = action_data.get("ui_classification", "")
            confidence = action_data.get("confidence", 0.0)

            print(f"{indent}  [LLM] {reasoning[:100]}")
            print(f"{indent}  [ACTION] {action_type} -> '{target_label}' (conf: {confidence:.0%})")

            # Clean up screenshot
            try: os.remove(screenshot_path)
            except: pass

            # 3. Handle DONE_EXPLORING
            if action_type == "DONE_EXPLORING":
                print(f"{indent}[DONE] LLM says done exploring this screen.")
                break

            # 4. Handle CLICK
            if action_type == "CLICK" and target_index is not None:
                # Safety: check forbidden labels
                if self._is_forbidden(target_label):
                    print(f"{indent}  [SKIP] '{target_label}' is forbidden (navigates away)")
                    self.journal.add_entry(
                        nav_path + [target_label],
                        "SKIPPED — forbidden navigation button",
                        "forbidden"
                    )
                    continue

                # Parse elements and find the target
                elements = UIHierarchyParser.parse(hierarchy)
                target_elem = self._get_element_by_index(elements, target_index)

                if not target_elem or not target_elem.has_bounds:
                    print(f"{indent}  [WARN] Target index {target_index} not found or has no bounds")
                    self.journal.add_entry(
                        nav_path + [target_label],
                        "SKIPPED — element not found on screen",
                        "missing"
                    )
                    continue

                # Check if already explored
                child_path = nav_path + [target_label]
                if self.journal.is_explored(child_path):
                    print(f"{indent}  [SKIP] Already explored: {' -> '.join(child_path)}")
                    continue

                # --- CLICK THE ELEMENT ---
                cx, cy = target_elem.center
                print(f"{indent}  [CLICK] Clicking '{target_label}' at ({cx},{cy})")
                click_ok = self.device.click_at_coordinates(cx, cy)
                time.sleep(0.5)  # Fast capture for transient dialogs

                # Capture post-click state
                post_hierarchy = self.device.get_ui_hierarchy()
                post_screenshot = self.device.get_screenshot()

                # Diff: detect new elements
                new_elements_found = False
                if post_hierarchy and hierarchy:
                    pre_elements = UIHierarchyParser.parse(hierarchy)
                    post_elements = UIHierarchyParser.parse(post_hierarchy)

                    pre_ids = set(
                        (e.text or "") + (e.description or "") + str(e.bounds)
                        for e in pre_elements if e.clickable and e.has_bounds
                    )
                    new_clickable = [
                        e for e in post_elements
                        if e.clickable and e.has_bounds
                        and ((e.text or "") + (e.description or "") + str(e.bounds)) not in pre_ids
                    ]
                    if new_clickable:
                        new_elements_found = True
                        print(f"{indent}  [NESTED] Found {len(new_clickable)} new elements!")

                # Observe the result via VLM
                observation = "Failed to capture"
                if post_screenshot and post_hierarchy:
                    obs_data, _ = self.agent.analyze_screenshot(
                        post_screenshot, post_hierarchy, "PHOTO",
                        f"I clicked '{target_label}'. Briefly describe what changed.",
                        []
                    )
                    observation = obs_data.get("reasoning", "").replace("\n", " ")
                    try: os.remove(post_screenshot)
                    except: pass

                # Record in journal
                self.journal.add_entry(child_path, observation, ui_class)
                if test_logger:
                    test_logger.log_exploration(child_path, action_data, "success" if click_ok else "failed")

                print(f"{indent}  [OBS] {observation[:100]}")

                # --- RECURSE if new elements appeared (sub-menu/dialog) ---
                if new_elements_found and depth < max_depth:
                    print(f"{indent}  [DIVE] Recursing into nested UI...")
                    reopen_seq = (base_reopen_path or []) + [(cx, cy)]
                    self.explore_screen_state(
                        depth=depth + 1,
                        nav_path=child_path,
                        max_depth=max_depth,
                        max_actions_per_depth=max_actions_per_depth,
                        test_logger=test_logger,
                        base_reopen_path=reopen_seq
                    )

                # --- RECOVER to this screen's parent state ---
                if depth == 0:
                    # We're at base level — just recover to PHOTO viewfinder
                    self.recover_to_photo_base()
                    time.sleep(0.5)
                else:
                    # We're nested — check if we need to press back or reopen
                    curr_h = self.device.get_ui_hierarchy()
                    if curr_h:
                        curr_elements = UIHierarchyParser.parse(curr_h)
                        still_in_photo = any(
                            (e.text or e.description or "").strip().upper() == "PHOTO"
                            for e in curr_elements
                        )
                        if not still_in_photo:
                            self.device.press_key("back")
                            time.sleep(0.5)

                    # Reopen the parent dialog using the batched reopen sequence
                    if base_reopen_path:
                        print(f"{indent}  [REOPEN] Batched reopen of parent dialog...")
                        for click_coords in base_reopen_path:
                            self.device.click_at_coordinates(click_coords[0], click_coords[1])
                            time.sleep(0.3)
                        time.sleep(0.3)

            else:
                # Unknown action type
                print(f"{indent}  [WARN] Unknown action_type: {action_type}")
                break

    # ------------------------------------------------------------------
    # Entry point & Report
    # ------------------------------------------------------------------

    def generate_report(self, timestamp: str):
        """Generate a tree-structured markdown report from the journal."""
        os.makedirs("logs", exist_ok=True)
        report_path = os.path.join("logs", f"report_PHOTO_DEEP_{timestamp}.md")

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# PHOTO Mode Deep Exploration Report\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Model:** {self.agent.model_name}\n")
            f.write(f"**Total elements explored:** {len(self.journal.entries)}\n\n")

            # Group entries by top-level parent
            tree: Dict[str, List[Dict]] = {}
            for entry in self.journal.entries:
                root_label = entry["path"][0] if entry["path"] else "Unknown"
                if root_label not in tree:
                    tree[root_label] = []
                tree[root_label].append(entry)

            for root_label, entries in tree.items():
                f.write(f"## {root_label}\n\n")
                for entry in entries:
                    depth = len(entry["path"]) - 1
                    indent = "  " * depth
                    label = entry["path"][-1]
                    obs = entry["observation"]
                    f.write(f"{indent}- **{label}**: {obs}\n")
                f.write("\n")

        print(f"\n[REPORT] Saved to {report_path}")

    def run_deep_photo_test(self, max_depth: int = 2):
        """Entry point: navigate to PHOTO and recursively explore all UI."""
        print("\n[SUITE] Running Deep PHOTO Mode Exploration")
        print("=" * 60)

        if not self.device.is_connected:
            print("[ERROR] Device not connected")
            return

        if not self.navigate_to_mode("PHOTO"):
            return

        self.device.wait_for_stable_state()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_logger = TestLogger("PHOTO", "Deep UI exploration")

        # Run the recursive exploration
        self.explore_screen_state(
            depth=0,
            nav_path=[],
            max_depth=max_depth,
            max_actions_per_depth=20,
            test_logger=test_logger
        )

        # Generate report
        test_logger.log_result(len(self.journal.entries))
        self.generate_report(timestamp)

        # Print summary
        print("\n" + "=" * 60)
        print(f"[SUMMARY] Explored {len(self.journal.entries)} elements")
        print(f"[SUMMARY] Journal:\n{self.journal.to_prompt_text()}")

        return self.journal.entries

    def cleanup(self):
        """Clean up resources"""
        self.device.disconnect()


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def demo_mode():
    """Run in demo mode (no real device)"""
    print("\n[DEMO] DEMO MODE (No Real Device)")
    print("=" * 60)

    api_key = os.getenv("GEMINI_API_KEY", "")

    try:
        agent = CameraTestingAgent(api_key)
        print("[OK] Camera Testing Agent ready")
        print(f"   Model: {agent.model_name}")

        print("\n[ACTIONS] Available Actions:")
        for action in ActionType:
            print(f"   * {action.value}")

        print("\nTo use with real device:")
        print("   1. Connect Android device via USB")
        print("   2. Enable USB debugging")
        print("   3. Install: pip install uiautomator2")
        print("   4. Run: python orchestrator2.py")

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

        orchestrator.run_deep_photo_test(max_depth=2)
        orchestrator.cleanup()

    except Exception as e:
        print(f"[ERROR] {e}")


def main():
    """Main entry point"""
    load_dotenv()

    print("\n[CAMERA] Agentic Camera Testing Framework v2 (Deep Explorer)")
    print("=" * 60)

    device_mode()


if __name__ == "__main__":
    main()
