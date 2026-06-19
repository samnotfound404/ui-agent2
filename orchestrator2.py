#!/usr/bin/env python3
"""
Camera Testing Orchestrator v2.2 — Deterministic XML-Driven UI Explorer

PHOTO-mode dry-run found 12 additional bugs (A-L). All fixed in this version.

Critical fixes:
  BUG D — Samsung non-clickable dropdown rows: now tap by coordinate (bounds-based)
           even when clickable=False, so Flash Off / Auto / On / On options all tested
  BUG E — Toggle detection uses elem.id only (not description), because Samsung
           changes content-desc on toggle (e.g. "Auto HDR" -> "Auto HDR Off")
  BUG I — Journal fingerprints prefixed with mode name to prevent cross-mode collision
  BUG C — _stable_fp uses _label() (stripped) not raw description
  BUG B — Whitespace stripped from description in stable_fp
  BUG G — Phase 2 always rebuilds dialog item list from fresh re-open snapshot
  BUG H — Wall-clock timeout enforced in both Phase 1 and Phase 2
  BUG J — _open_dialog fallback: if diff shows 0 new but overlay detected, scan direct
  BUG A — Current mode button excluded from testable elements
  BUG F — Dialog-still-open tracks parent container fp, not individual item fps
  BUG K — Zero-label elements get bounds-based stable_fp suffix
  BUG L — navigate_to_mode: dedicated post-click confirmation loop
"""

import os
import json
import time
import re
from datetime import datetime
from typing import Optional, List, Dict, Set, Tuple

from dotenv import load_dotenv

from camera_agent import CameraTestingAgent, UIHierarchyParser, UIElement
from device_manager import DeviceManager


# ────────────────────────────────────────────────────────────────────
# Constants
# ────────────────────────────────────────────────────────────────────

CAMERA_PACKAGE = "com.sec.android.camera"

# Labels that must never be clicked
FORBIDDEN_LABELS: Set[str] = {
    "PORTRAIT", "VIDEO", "MORE", "FUN", "NIGHT", "PRO", "PANORAMA",
    "FOOD", "SLOW MOTION", "HYPERLAPSE", "SINGLE TAKE", "DIRECTOR'S VIEW",
    "EXPERT RAW", "DUAL REC",
    "Take picture", "Capture", "Record video", "Record",
    "Switch to rear camera", "Switch to front camera",
    "View pictures and videos", "Thumbnail",
    "Settings", "Camera settings",
    "Edge panels", "Recent apps", "Home", "Back",
}

# Resource-ID fragments that are always forbidden
FORBIDDEN_RESOURCE_IDS: Set[str] = {
    "setting_button", "option_menu", "shutter_button",
    "record_button", "gallery_button", "front_rear_switch",
    "camera_switch_button", "mode_switch_button",
}

_FORBIDDEN_UPPER: Set[str] = {f.upper() for f in FORBIDDEN_LABELS}

DEFAULT_MODES = ["PHOTO", "VIDEO"]

# Safety limits
MAX_HEIGHT1_ELEMENTS = 60
MAX_HEIGHT2_ELEMENTS = 40
PHASE1_TIMEOUT_SEC = 600   # 10 min per mode phase-1
PHASE2_TIMEOUT_SEC = 600   # 10 min per mode phase-2

# Overlay detection keywords in XML hierarchy
OVERLAY_KEYWORDS = {
    "popup_window", "popup_menu", "popup", "dialog", "bottom_sheet",
    "bottomsheet", "option_panel", "option_list", "list_popup",
    "dropdown", "contextual_menu",
}


# ────────────────────────────────────────────────────────────────────
# Label & Fingerprint helpers
# ────────────────────────────────────────────────────────────────────

def _label(elem: UIElement) -> str:
    """Human-readable label. Strips Samsung content-desc qualifiers and whitespace.
    BUG B+C FIX: whitespace stripped, Samsung suffixes removed."""
    raw = (elem.text or elem.description or elem.id or f"idx:{elem.index}").strip()
    # Strip "PHOTO mode, currently selected" style suffixes
    raw = re.sub(
        r'\s*(mode,?\s*(currently\s*)?(selected|active|not selected).*)',
        '', raw, flags=re.IGNORECASE
    )
    return raw.strip()


def _stable_fp(elem: UIElement) -> str:
    """Stable fingerprint: id + STRIPPED label (no bounds, no raw description).
    BUG C FIX: uses _label() which strips Samsung qualifiers.
    BUG B FIX: whitespace stripped.
    BUG K FIX: if id+label are truly empty (no text, no desc, no id), use bounds."""
    rid = (elem.id or "").strip()
    # Use only text/description for label component (NOT the idx fallback)
    lbl_raw = (elem.text or elem.description or "").strip()
    # Strip Samsung mode qualifiers from the label component
    lbl_raw = re.sub(
        r'\s*(mode,?\s*(currently\s*)?(selected|active|not selected).*)',
        '', lbl_raw, flags=re.IGNORECASE
    ).strip()
    base = f"{rid}|{lbl_raw}"
    # BUG K: if id AND label are both empty, fall back to bounds for uniqueness
    if not rid and not lbl_raw:
        base = f"__empty__|{elem.bounds}"
    return base


def _mode_identity_fp(mode: str, elem: UIElement) -> str:
    """Full identity fingerprint prefixed with mode name.
    BUG I FIX: prevents cross-mode journal collision (Flash in PHOTO ≠ Flash in VIDEO)."""
    return f"{mode}|{elem.id}|{elem.text}|{elem.description}|{elem.bounds}"


def _toggle_find_id(elem: UIElement) -> str:
    """ID used to re-find an element after a toggle click.
    BUG E FIX: uses ONLY resource-id (not description which Samsung changes on toggle).
    Falls back to bounds if id is empty."""
    rid = (elem.id or "").strip()
    if rid:
        return f"by_id:{rid}"
    # Fallback: bounds-based (position should be stable for a toggle)
    return f"by_bounds:{elem.bounds}"


def _is_forbidden(elem: UIElement) -> bool:
    """Forbidden by label or resource-id."""
    lbl = _label(elem).upper()
    if lbl in _FORBIDDEN_UPPER:
        return True
    rid = (elem.id or "").lower()
    return any(frid in rid for frid in FORBIDDEN_RESOURCE_IDS)


def _has_overlay(hierarchy: str) -> bool:
    """True if an overlay/dialog/popup is currently visible in the hierarchy."""
    lower_h = hierarchy.lower()
    return any(kw in lower_h for kw in OVERLAY_KEYWORDS)


def _diff_elements(
    pre: List[UIElement], post: List[UIElement]
) -> Tuple[List[UIElement], List[UIElement]]:
    """New and disappeared elements using stable fingerprints (no bounds)."""
    pre_fps = {_stable_fp(e) for e in pre}
    post_fps = {_stable_fp(e) for e in post}
    new = [e for e in post if _stable_fp(e) not in pre_fps]
    gone = [e for e in pre if _stable_fp(e) not in post_fps]
    return new, gone


def _elements_summary(elements: List[UIElement], max_items: int = 30) -> str:
    lines = []
    for e in elements[:max_items]:
        lbl = _label(e)
        flags = []
        if e.clickable: flags.append("click")
        if e.checked:   flags.append("checked")
        if e.selected:  flags.append("selected")
        flag_str = f" [{','.join(flags)}]" if flags else ""
        lines.append(f"  [{e.index}] {e.type}: {lbl}{flag_str}")
    if len(elements) > max_items:
        lines.append(f"  ... and {len(elements) - max_items} more")
    return "\n".join(lines) if lines else "(none)"


# ────────────────────────────────────────────────────────────────────
# Exploration Journal
# ────────────────────────────────────────────────────────────────────

class ExplorationJournal:
    """Tracks tested elements keyed by mode-prefixed identity fingerprint.
    BUG I FIX: mode prefix prevents cross-mode deduplication collisions."""

    def __init__(self):
        self.tested: Set[str] = set()
        self.entries: List[Dict] = []
        self._counter = 0

    def is_tested(self, mode_identity_fp: str) -> bool:
        return mode_identity_fp in self.tested

    def add(
        self, mode_identity_fp: str, path: List[str], label: str,
        classification: str, observation: str, depth: int,
        extra: Optional[Dict] = None,
    ):
        self._counter += 1
        entry = {
            "id": self._counter, "fingerprint": mode_identity_fp,
            "path": list(path), "label": label,
            "classification": classification, "observation": observation,
            "depth": depth, "timestamp": datetime.now().isoformat(),
        }
        if extra:
            entry.update(extra)
        self.entries.append(entry)
        self.tested.add(mode_identity_fp)

    def count(self) -> int:
        return len(self.entries)

    def summary_text(self) -> str:
        if not self.entries:
            return "(Nothing tested yet)"
        lines = []
        for e in self.entries:
            indent = "  " * e["depth"]
            lines.append(
                f"{indent}[{e['id']}] {' > '.join(e['path'])}: "
                f"({e['classification']}) {e['observation'][:80]}"
            )
        return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────
# Test Logger
# ────────────────────────────────────────────────────────────────────

class TestLogger:
    def __init__(self, mode: str):
        os.makedirs("logs", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join("logs", f"explore_{mode}_{ts}.jsonl")
        self._write({"event": "START", "mode": mode, "ts": datetime.now().isoformat()})
        print(f"  [LOG] {self.log_path}")

    def _write(self, entry: dict):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def log_step(self, data: dict):
        data["event"] = "STEP"
        data["ts"] = datetime.now().isoformat()
        self._write(data)

    def log_end(self, total: int):
        self._write({"event": "END", "total_tested": total, "ts": datetime.now().isoformat()})


# ────────────────────────────────────────────────────────────────────
# Dialog element scanning (BUG D FIX)
# ────────────────────────────────────────────────────────────────────

def _scan_dialog_elements(new_elems: List[UIElement], post_elements: List[UIElement]) -> List[UIElement]:
    """BUG D FIX: Samsung uses non-clickable rows inside clickable containers.
    We collect ALL elements with valid bounds (including clickable=False),
    because uiautomator2 can tap them by coordinate even if not marked clickable."""
    # First try: clickable items (fast path)
    clickable = [e for e in new_elems if e.has_bounds and not _is_forbidden(e)]

    # Second pass: also include non-clickable items with bounds if they look like options
    # (have text or description and are not large containers covering the full screen)
    non_clickable_options = []
    for e in new_elems:
        if e.clickable:
            continue  # already in clickable list
        if not e.has_bounds:
            continue
        if _is_forbidden(e):
            continue
        lbl = _label(e)
        if not lbl:
            continue  # purely structural, no label → skip
        # Skip elements with very large bounds (container, not option row)
        # Options are typically < 400px tall on a 2K screen
        if e.bounds:
            parsed, _ = UIElement.parse_bounds(e.bounds)
            if parsed:
                height = parsed[3] - parsed[1]
                width = parsed[2] - parsed[0]
                # Heuristic: option row is tall enough to tap but not full-width full-height
                if height > 0 and height < 300 and width > 50:
                    non_clickable_options.append(e)

    return clickable + non_clickable_options


# ────────────────────────────────────────────────────────────────────
# ModeTestRunner
# ────────────────────────────────────────────────────────────────────

class ModeTestRunner:
    """Deterministically explores all UI in one camera mode.

    Phase 1: Height-1 — all surface viewfinder elements
    Phase 2: Height-2 — dialogs/dropdowns opened by height-1 elements
    """

    def __init__(
        self, mode: str, device: DeviceManager, agent: CameraTestingAgent,
        journal: ExplorationJournal, logger: TestLogger, use_llm: bool = True,
    ):
        self.mode = mode.upper()
        self.device = device
        self.agent = agent
        self.journal = journal
        self.logger = logger
        self.use_llm = use_llm
        self.dialog_parents: List[Dict] = []

    # ── Navigation ────────────────────────────────────────────────

    def navigate_to_mode(self, max_swipes: int = 10) -> bool:
        """Navigate to self.mode. BUG L FIX: dedicated post-click confirmation."""
        print(f"\n[NAV] Navigating to {self.mode} ...")
        # Swipe in alternating directions to cover full carousel
        swipe_dirs = ["left", "right", "left", "right", "left",
                      "right", "left", "right", "left", "right"]

        for attempt in range(max_swipes):
            hierarchy = self.device.get_ui_hierarchy()
            if not hierarchy:
                time.sleep(0.5)
                continue

            elements = UIHierarchyParser.parse(hierarchy)
            for elem in elements:
                if _label(elem).upper() == self.mode:
                    if elem.selected:
                        print(f"[OK] {self.mode} already selected")
                        return True
                    if elem.has_bounds and elem.clickable:
                        cx, cy = elem.center
                        print(f"  [NAV] Clicking {self.mode} at ({cx},{cy})")
                        self.device.click_at_coordinates(cx, cy)
                        # BUG L FIX: dedicated confirmation loop
                        return self._confirm_mode_active()

            # Mode not on screen — swipe
            direction = swipe_dirs[attempt % len(swipe_dirs)]
            print(f"  [NAV] Swiping {direction} (attempt {attempt+1})")
            self.device.swipe(direction, 200)
            time.sleep(1.0)

        print(f"[FAIL] Could not navigate to {self.mode}")
        return False

    def _confirm_mode_active(self, retries: int = 5) -> bool:
        """BUG L FIX: Poll until mode is confirmed selected."""
        for _ in range(retries):
            time.sleep(1.0)
            h = self.device.get_ui_hierarchy()
            if not h:
                continue
            for elem in UIHierarchyParser.parse(h):
                if _label(elem).upper() == self.mode:
                    if elem.selected or _has_overlay(h) is False:
                        print(f"[OK] {self.mode} mode confirmed active")
                        return True
        print(f"[FAIL] Mode {self.mode} not confirmed after clicking")
        return False

    # ── Safety ────────────────────────────────────────────────────

    def _in_camera(self) -> bool:
        """Are we in the Samsung Camera package? BUG 9 FIX: empty = unknown = False."""
        pkg = self.device.get_current_package()
        if not pkg:
            self.device.press_key("back")
            time.sleep(0.5)
            pkg = self.device.get_current_package()
        return bool(pkg) and CAMERA_PACKAGE in pkg

    def _at_base(self) -> bool:
        """Are we on the clean base viewfinder (no overlay)?
        BUG 11 FIX: overlay presence = not at base."""
        h = self.device.get_ui_hierarchy()
        if not h:
            return False
        mode_found = any(_label(e).upper() == self.mode for e in UIHierarchyParser.parse(h))
        return mode_found and not _has_overlay(h)

    def recover(self, max_back: int = 6) -> bool:
        """Return to base viewfinder. Nuclear option: re-launch."""
        for attempt in range(max_back):
            if not self._in_camera():
                self.device.launch_camera()
                time.sleep(2.5)
            if self._at_base():
                return True
            print(f"  [RECOVER] back #{attempt+1}")
            self.device.press_key("back")
            time.sleep(0.8)

        print("  [RECOVER] Nuclear: full re-launch")
        self.device.launch_camera()
        time.sleep(2.5)
        return self.navigate_to_mode()

    # ── Element filtering ─────────────────────────────────────────

    def _testable(self, hierarchy: str) -> List[UIElement]:
        """All surface-level elements safe to click.
        BUG A FIX: also skips the current mode button itself."""
        result = []
        for e in UIHierarchyParser.parse(hierarchy):
            if not e.has_bounds:
                continue
            if not e.enabled:
                continue
            if e.center == (0, 0):
                continue
            if _is_forbidden(e):
                continue
            # BUG A FIX: skip the current mode's own button
            if _label(e).upper() == self.mode:
                continue
            # Must be at least tappable (clickable OR has a real label we can tap by coord)
            if not e.clickable and not _label(e):
                continue
            result.append(e)
        return result

    # ── Core click-observe-classify ───────────────────────────────

    def _click_and_observe(
        self, elem: UIElement, path: List[str], depth: int,
        pre_elements: List[UIElement], tappable_only: bool = False
    ) -> Dict:
        lbl = _label(elem)
        mode_ifp = _mode_identity_fp(self.mode, elem)  # BUG I FIX
        cx, cy = elem.center

        # Pre-state for toggle detection
        pre_checked = elem.checked
        pre_selected = elem.selected
        toggle_find_key = _toggle_find_id(elem)  # BUG E FIX

        print(f"  [CLICK] '{lbl}' ({cx},{cy}) depth={depth}")
        click_ok = self.device.click_at_coordinates(cx, cy)
        time.sleep(0.8)

        post_h = self.device.get_ui_hierarchy()
        if not post_h:
            self.journal.add(mode_ifp, path, lbl, "error", "No post-state hierarchy", depth)
            return {"classification": "error", "new_elements": [], "opens_dialog": False}

        post_elements = UIHierarchyParser.parse(post_h)
        new_elems, gone_elems = _diff_elements(pre_elements, post_elements)

        # ── Toggle detection (BUG E FIX: find by id, not stable_fp) ──
        post_elem = None
        if toggle_find_key.startswith("by_id:"):
            rid = toggle_find_key[6:]
            post_elem = next((pe for pe in post_elements if (pe.id or "").strip() == rid), None)
        else:
            # by_bounds fallback
            bounds = toggle_find_key[10:]
            post_elem = next((pe for pe in post_elements if pe.bounds == bounds), None)

        is_toggle = False
        if post_elem:
            if post_elem.checked != pre_checked or post_elem.selected != pre_selected:
                is_toggle = True
            # Also check if description changed to reflect toggled state (e.g. "HDR Off")
            elif _label(post_elem).upper() != _label(elem).upper():
                is_toggle = True  # Label change = visual toggle response

        # ── Dialog detection (BUG D FIX: include non-clickable rows) ──
        dialog_candidates = _scan_dialog_elements(new_elems, post_elements)
        opens_dialog = len(dialog_candidates) >= 1 and not is_toggle

        # ── BUG J FIX: secondary overlay check when diff shows nothing ──
        if not opens_dialog and not is_toggle and _has_overlay(post_h):
            # Overlay present but no new elements in diff (Samsung keeps button in XML)
            # Scan ALL post elements not in pre
            pre_fps = {_stable_fp(e) for e in pre_elements}
            overlay_candidates = [
                e for e in post_elements
                if _stable_fp(e) not in pre_fps and e.has_bounds and not _is_forbidden(e)
            ]
            if overlay_candidates:
                dialog_candidates = _scan_dialog_elements(overlay_candidates, post_elements)
                opens_dialog = len(dialog_candidates) >= 1

            # Last resort: even if diff is empty, overlay is open, mark as dialog
            if not opens_dialog:
                opens_dialog = True
                dialog_candidates = []  # Phase 2 will re-scan fresh

        # ── Classify ──
        classification = "unknown"
        obs = ""

        # 1. Smart LLM Observer (Primary Authority for Edge Cases)
        llm_result = {}
        if self.use_llm:
            llm_result = self.agent.observe_click_result(
                element_label=lbl,
                pre_elements_summary=_elements_summary(pre_elements, 20),
                post_elements_summary=_elements_summary(post_elements, 20),
                new_elements_summary=_elements_summary(new_elems, 15),
                disappeared_summary=_elements_summary(gone_elems, 15),
            )

        # 2. Check LLM critical flags first
        if llm_result.get("context_changed_or_left_app") or not self._in_camera():
            classification = "navigation_away"
            obs = "Left camera app or context completely changed"
            opens_dialog = False
            is_toggle = False
            self.recover()

        elif llm_result.get("is_popup_or_permission_prompt"):
            classification = "system_popup"
            obs = "System popup or permission prompt detected"
            opens_dialog = False
            is_toggle = False
            print("  [POPUP] Dismissing system popup/permission prompt...")
            self.device.press_key("back")
            time.sleep(0.5)

        else:
            if llm_result.get("is_scrollable_list"):
                print("  [WARN] Scrollable list detected, Phase 2 will only test visible items")

            # 3. Fallback to heuristics for normal interactions
            if is_toggle:
                classification = "toggle"
                if post_elem:
                    new_state = "ON" if (post_elem.checked or post_elem.selected) else "OFF"
                    new_lbl = _label(post_elem)
                    obs = f"Toggle: {lbl} -> {new_lbl if new_lbl != lbl else new_state}"
                else:
                    obs = f"Toggle detected (element changed state)"
                print(f"  [TOGGLE] Restoring '{lbl}'")
                self.device.click_at_coordinates(cx, cy)
                time.sleep(0.5)
                
            elif opens_dialog:
                classification = "dialog"
                obs = f"Opened panel with {len(dialog_candidates)} scannable element(s)"
                
            else:
                # 4. Use LLM classification if available, else pure heuristic
                llm_class = llm_result.get("result_classification", "unknown")
                if llm_class in ["visual_change", "no_change", "error"]:
                    classification = llm_class
                    obs = f"LLM classified as {llm_class}"
                else:
                    if not new_elems and not gone_elems:
                        classification = "no_change"
                        obs = "No visible change"
                    else:
                        classification = "visual_change"
                        obs = f"{len(new_elems)} new, {len(gone_elems)} gone"

        # Record
        self.journal.add(
            mode_ifp, path, lbl, classification, obs, depth,
            extra={"is_toggle": is_toggle, "opens_dialog": opens_dialog,
                   "dialog_items": len(dialog_candidates)}
        )
        self.logger.log_step({
            "path": path, "label": lbl, "depth": depth,
            "classification": classification, "observation": obs,
            "mode_ifp": mode_ifp, "click_ok": click_ok,
        })

        print(f"  [RESULT] {classification}: {obs[:90]}")

        return {
            "classification": classification,
            "new_elements": dialog_candidates,
            "opens_dialog": opens_dialog,
            "is_toggle": is_toggle,
        }

    # ── Phase 1: Height-1 scan ────────────────────────────────────

    def run_height1_scan(self):
        """Scan all base viewfinder elements. BUG H FIX: wall-clock timeout."""
        print(f"\n{'='*60}")
        print(f"[PHASE 1] {self.mode} Height-1 Scan")
        print(f"{'='*60}")

        if not self.recover():
            print("[ERROR] Cannot reach base viewfinder")
            return

        h = self.device.get_ui_hierarchy()
        if not h:
            print("[ERROR] No hierarchy at start")
            return

        # Build work-queue from STABLE fingerprints (BUG 5 FIX)
        initial = self._testable(h)
        pending: List[str] = []
        seen_sfps: Set[str] = set()
        for e in initial:
            sfp = _stable_fp(e)
            if sfp not in seen_sfps:
                pending.append(sfp)
                seen_sfps.add(sfp)

        print(f"[INFO] {len(pending)} height-1 elements to test:")
        for e in initial:
            print(f"  - '{_label(e)}'  id={e.id}  clickable={e.clickable}")

        tested = 0
        deadline = time.time() + PHASE1_TIMEOUT_SEC  # BUG H FIX

        for sfp in pending:
            # BUG H FIX: wall-clock check
            if time.time() > deadline:
                print(f"[TIMEOUT] Phase 1 timeout after {PHASE1_TIMEOUT_SEC}s")
                break
            if tested >= MAX_HEIGHT1_ELEMENTS:
                print(f"[LIMIT] Max {MAX_HEIGHT1_ELEMENTS} height-1 elements reached")
                break

            # Ensure clean base
            if not self._at_base():
                if not self.recover():
                    print("[ERROR] Lost base state, aborting Phase 1")
                    break

            # Fresh hierarchy
            current_h = self.device.get_ui_hierarchy()
            if not current_h:
                continue
            current_elems = UIHierarchyParser.parse(current_h)

            # Find element by stable fp
            target = next((e for e in current_elems if _stable_fp(e) == sfp), None)
            if not target:
                print(f"  [SKIP] sfp not found: {sfp[:60]}")
                continue

            mode_ifp = _mode_identity_fp(self.mode, target)
            if self.journal.is_tested(mode_ifp):
                continue

            lbl = _label(target)
            path = [self.mode, lbl]
            print(f"\n--- H1 [{tested+1}] '{lbl}' ---")

            result = self._click_and_observe(target, path, depth=0, pre_elements=current_elems)
            tested += 1

            if result.get("opens_dialog"):
                self.dialog_parents.append({
                    "label": lbl,
                    "stable_fp": sfp,
                    "path": path,
                    "initial_dialog_items": result.get("new_elements", []),
                })
                self.device.press_key("back")
                time.sleep(0.6)

            if not self._at_base():
                self.recover()
                time.sleep(0.3)

        print(f"\n[PHASE 1 DONE] Tested {tested} elements, {len(self.dialog_parents)} dialogs found")

    # ── Phase 2: Height-2 scan ────────────────────────────────────

    def _open_dialog_fresh(
        self, parent_label: str, parent_sfp: str, base_elements: List[UIElement]
    ) -> Tuple[Optional[List[UIElement]], Optional[str]]:
        """Open a dialog and return (items, parent_container_stable_fp).
        BUG G FIX: always returns fresh snapshot from current open.
        BUG J FIX: overlay-based fallback when diff is empty.
        BUG D FIX: includes non-clickable option rows."""

        # Find parent
        current_h = self.device.get_ui_hierarchy()
        if not current_h:
            return None, None
        current_elems = UIHierarchyParser.parse(current_h)

        parent = next((e for e in current_elems if _stable_fp(e) == parent_sfp), None)
        if not parent:
            parent = next(
                (e for e in current_elems if _label(e) == parent_label and e.has_bounds),
                None
            )
        if not parent:
            print(f"  [OPEN] Cannot find '{parent_label}'")
            return None, None

        px, py = parent.center
        print(f"  [OPEN] '{parent_label}' at ({px},{py})")
        self.device.click_at_coordinates(px, py)
        time.sleep(1.0)

        post_h = self.device.get_ui_hierarchy()
        if not post_h:
            return None, None

        post_elems = UIHierarchyParser.parse(post_h)
        new_elems, _ = _diff_elements(base_elements, post_elems)

        # BUG D FIX: include non-clickable option rows
        items = _scan_dialog_elements(new_elems, post_elems)

        # BUG J FIX: overlay present but diff empty
        if not items and _has_overlay(post_h):
            print(f"  [OPEN] Overlay detected but diff empty — scanning post-state directly")
            pre_fps = {_stable_fp(e) for e in base_elements}
            extra_new = [e for e in post_elems if _stable_fp(e) not in pre_fps]
            items = _scan_dialog_elements(extra_new, post_elems)
            if not items:
                # Fall back to ALL post elements that look like options
                items = [
                    e for e in post_elems
                    if e.has_bounds and _label(e) and not _is_forbidden(e)
                    and _stable_fp(e) not in {_stable_fp(b) for b in base_elements}
                ]

        if not items:
            print(f"  [OPEN] No dialog items found for '{parent_label}'")
            return None, None

        # BUG F FIX: track parent container stable_fp, not individual item fps
        # The container is the parent element itself (still clickable in post state)
        parent_container_sfp = _stable_fp(parent)
        print(f"  [OPEN] {len(items)} dialog items found")
        return items, parent_container_sfp

    def _dialog_open_check(self, parent_container_sfp: str) -> bool:
        """BUG F FIX: Dialog is open if parent CONTAINER is still in hierarchy,
        OR if an overlay keyword is present."""
        h = self.device.get_ui_hierarchy()
        if not h:
            return False
        # Primary: overlay keywords
        if _has_overlay(h):
            return True
        # Secondary: parent container still present
        current_elems = UIHierarchyParser.parse(h)
        return any(_stable_fp(e) == parent_container_sfp for e in current_elems)

    def run_height2_scan(self):
        """Test all items inside each dialog found in Phase 1.
        BUG G FIX: always rebuilds item list from fresh re-open.
        BUG H FIX: wall-clock timeout."""
        if not self.dialog_parents:
            print("\n[PHASE 2] No dialogs — skipping")
            return

        print(f"\n{'='*60}")
        print(f"[PHASE 2] {self.mode} Height-2 Scan ({len(self.dialog_parents)} dialogs)")
        print(f"{'='*60}")

        deadline = time.time() + PHASE2_TIMEOUT_SEC  # BUG H FIX

        for dp in self.dialog_parents:
            if time.time() > deadline:
                print(f"[TIMEOUT] Phase 2 timeout after {PHASE2_TIMEOUT_SEC}s")
                break

            parent_label = dp["label"]
            parent_sfp = dp["stable_fp"]
            parent_path = dp["path"]

            print(f"\n--- Dialog: '{parent_label}' ---")

            if not self.recover():
                print(f"  [ERROR] Cannot recover for '{parent_label}'")
                continue

            # Capture fresh base state
            base_h = self.device.get_ui_hierarchy()
            if not base_h:
                continue
            base_elements = UIHierarchyParser.parse(base_h)

            # BUG G FIX: always get fresh item list from current open
            items, parent_container_sfp = self._open_dialog_fresh(
                parent_label, parent_sfp, base_elements
            )
            if not items or not parent_container_sfp:
                continue

            # Build pending queue from FRESH snapshot
            pending: List[str] = []
            seen_sfps: Set[str] = set()
            for item in items:
                sfp = _stable_fp(item)
                if sfp not in seen_sfps:
                    pending.append(sfp)
                    seen_sfps.add(sfp)

            print(f"  [INFO] {len(pending)} unique dialog items to test")
            h2_tested = 0

            for d_sfp in pending:
                if time.time() > deadline:
                    break
                if h2_tested >= MAX_HEIGHT2_ELEMENTS:
                    print(f"  [LIMIT] Max {MAX_HEIGHT2_ELEMENTS} height-2 elements")
                    break

                # Ensure dialog is still open
                if not self._dialog_open_check(parent_container_sfp):
                    print(f"  [REOPEN] Dialog closed, re-opening '{parent_label}'")
                    if not self._at_base():
                        self.recover()
                        time.sleep(0.3)

                    reopen_base_h = self.device.get_ui_hierarchy()
                    if not reopen_base_h:
                        break
                    reopen_base_elems = UIHierarchyParser.parse(reopen_base_h)

                    # BUG G FIX: rebuild items from fresh re-open
                    new_items, new_container_sfp = self._open_dialog_fresh(
                        parent_label, parent_sfp, reopen_base_elems
                    )
                    if not new_items or not new_container_sfp:
                        print(f"  [ERROR] Cannot re-open '{parent_label}', skipping remaining")
                        break
                    parent_container_sfp = new_container_sfp

                # Re-capture dialog state
                current_h = self.device.get_ui_hierarchy()
                if not current_h:
                    continue
                current_elems = UIHierarchyParser.parse(current_h)

                target = next((e for e in current_elems if _stable_fp(e) == d_sfp), None)
                if not target:
                    print(f"  [SKIP] Item sfp not found: {d_sfp[:50]}")
                    continue

                mode_ifp = _mode_identity_fp(self.mode, target)
                if self.journal.is_tested(mode_ifp):
                    continue

                d_label = _label(target)
                d_path = parent_path + [d_label]
                print(f"\n  --- H2 [{h2_tested+1}] '{d_label}' in '{parent_label}' ---")

                self._click_and_observe(target, d_path, depth=1, pre_elements=current_elems)
                h2_tested += 1

                if not self._at_base() and not self._dialog_open_check(parent_container_sfp):
                    self.recover()
                    time.sleep(0.4)

            # Dismiss dialog
            print(f"  [CLOSE] Dismissing '{parent_label}' dialog")
            self.device.press_key("back")
            time.sleep(0.6)
            if not self._at_base():
                self.recover()

        print(f"\n[PHASE 2 DONE] Finished {len(self.dialog_parents)} dialog(s)")

    # ── Run ───────────────────────────────────────────────────────

    def run(self) -> int:
        start = self.journal.count()

        if not self.navigate_to_mode():
            print(f"[ERROR] Cannot navigate to {self.mode}")
            return 0

        self.device.wait_for_stable_state()
        time.sleep(1)

        self.run_height1_scan()
        self.run_height2_scan()

        tested = self.journal.count() - start
        print(f"\n[MODE DONE] {self.mode}: {tested} elements tested")
        return tested


# ────────────────────────────────────────────────────────────────────
# Top-Level Orchestrator
# ────────────────────────────────────────────────────────────────────

class CameraTestOrchestrator:
    """Coordinates testing across multiple camera modes."""

    def __init__(self, device_serial: Optional[str] = None, use_llm: bool = True):
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.agent = CameraTestingAgent(self.api_key)
        self.device = DeviceManager(device_serial)
        self.journal = ExplorationJournal()
        self.use_llm = use_llm

        print("[INIT] Camera Test Orchestrator v2.2")
        print(f"   Device   : {self.device.is_connected}")
        print(f"   LLM      : {self.agent.model_name}")
        print(f"   Observe  : {'ON' if use_llm else 'OFF'}")

    def run(self, modes: Optional[List[str]] = None):
        if not self.device.is_connected:
            print("[ERROR] Device not connected")
            return

        modes = modes or DEFAULT_MODES
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        print(f"\n[SUITE] Modes: {', '.join(modes)}")
        print("=" * 60)

        results: Dict[str, int] = {}
        for mode in modes:
            logger = TestLogger(mode)
            runner = ModeTestRunner(
                mode=mode, device=self.device, agent=self.agent,
                journal=self.journal, logger=logger, use_llm=self.use_llm,
            )
            n = runner.run()
            logger.log_end(n)
            results[mode] = n

        self._report(ts, results)

        print("\n" + "=" * 60)
        print("[SUMMARY]")
        total = sum(results.values())
        for mode, n in results.items():
            print(f"  {mode}: {n}")
        print(f"  TOTAL: {total}")

    def _report(self, ts: str, results: Dict[str, int]):
        os.makedirs("logs", exist_ok=True)
        path = os.path.join("logs", f"report_{ts}.md")

        with open(path, "w", encoding="utf-8") as f:
            f.write("# Camera UI Report\n\n")
            f.write(f"**Date:** {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            f.write(f"**Model:** {self.agent.model_name}\n")
            f.write(f"**Total:** {self.journal.count()} elements\n\n")

            f.write("## Per-Mode Summary\n\n| Mode | Elements |\n|---|---|\n")
            for mode, n in results.items():
                f.write(f"| {mode} | {n} |\n")
            f.write("\n")

            cls_counts: Dict[str, int] = {}
            for e in self.journal.entries:
                cls_counts[e["classification"]] = cls_counts.get(e["classification"], 0) + 1

            f.write("## Classifications\n\n| Type | Count |\n|---|---|\n")
            for cls, n in sorted(cls_counts.items()):
                f.write(f"| {cls} | {n} |\n")
            f.write("\n")

            # Group by mode (first element of path)
            by_mode: Dict[str, List[Dict]] = {}
            for e in self.journal.entries:
                mk = e["path"][0] if e["path"] else "?"
                by_mode.setdefault(mk, []).append(e)

            for mk, entries in by_mode.items():
                f.write(f"## {mk} Mode\n\n")
                h0 = [e for e in entries if e["depth"] == 0]
                h1 = [e for e in entries if e["depth"] == 1]

                if h0:
                    f.write("### Surface Elements\n\n")
                    for e in h0:
                        icon = _cls_icon(e["classification"])
                        f.write(f"- {icon} **{e['label']}** ({e['classification']}): {e['observation']}\n")
                    f.write("\n")

                if h1:
                    f.write("### Dialog Elements\n\n")
                    cur_parent = None
                    for e in h1:
                        parent = e["path"][1] if len(e["path"]) > 1 else "?"
                        if parent != cur_parent:
                            cur_parent = parent
                            f.write(f"\n#### {parent}\n\n")
                        icon = _cls_icon(e["classification"])
                        f.write(f"  - {icon} **{e['label']}** ({e['classification']}): {e['observation']}\n")
                    f.write("\n")

        print(f"\n[REPORT] {path}")

    def cleanup(self):
        self.device.disconnect()


def _cls_icon(cls: str) -> str:
    return {
        "toggle": "[T]", "dialog": "[D]", "dropdown": "[DD]",
        "visual_change": "[V]", "no_change": "[-]",
        "navigation_away": "[!]", "error": "[X]",
        "disappeared": "[?]", "unknown": "[?]",
    }.get(cls, "[*]")


# ────────────────────────────────────────────────────────────────────
# Entry points
# ────────────────────────────────────────────────────────────────────

def demo_mode():
    print("\n[DEMO] No real device")
    print("=" * 60)
    try:
        agent = CameraTestingAgent(os.getenv("GEMINI_API_KEY", ""))
        print(f"[OK] Agent: {agent.model_name}")
    except Exception as e:
        print(f"[ERROR] {e}")


def device_mode(serial: Optional[str] = None, modes: Optional[List[str]] = None):
    load_dotenv()
    try:
        o = CameraTestOrchestrator(serial, use_llm=True)
        if not o.device.is_connected:
            demo_mode()
            return
        o.run(modes=modes)
        o.cleanup()
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback; traceback.print_exc()


def main():
    load_dotenv()
    print("\n[CAMERA] Agentic Camera Tester v2.2")
    print("=" * 60)
    device_mode()


if __name__ == "__main__":
    main()
