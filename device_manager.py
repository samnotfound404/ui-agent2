#!/usr/bin/env python3
"""
Device Automation Module
Handles uiautomator2 device control and state management for camera testing
"""

import time
import tempfile
import os
from typing import Optional, Tuple


class DeviceManager:
    """Manages Android device connection and configuration"""

    def __init__(self, device_serial: Optional[str] = None):
        """Initialize device connection"""
        self.device_serial = device_serial
        self.device = None
        self.is_connected = False

        try:
            import uiautomator2 as u2
            self.u2 = u2
            self._connect()
        except ImportError:
            print("[WARN] uiautomator2 not installed")
            print("   Install with: pip install uiautomator2")
            self.u2 = None

    def _connect(self):
        """Connect to device"""
        try:
            if self.device_serial:
                self.device = self.u2.connect(self.device_serial)
            else:
                self.device = self.u2.connect()  # Auto-detect

            # Configure for camera testing
            self._configure_environment()
            self.is_connected = True
            print(f"[OK] Device connected: {self.device_serial or 'auto-detected'}")

        except Exception as e:
            print(f"[ERROR] Failed to connect device: {e}")
            print("   Ensure device is connected and USB debugging is enabled")
            self.is_connected = False

    def _configure_environment(self):
        """Apply device configurations for camera testing"""
        if not self.device:
            return

        try:
            # Bypass idle timeout (camera feed prevents sleep)
            try:
                self.device.settings['wait_for_idle_timeout'] = 0
            except Exception:
                try:
                    self.device.settings['waitForIdleTimeout'] = 0
                except Exception:
                    pass

            # Lock orientation to portrait
            try:
                self.device.freeze_rotation(True)
                self.device.set_orientation("n")  # Portrait natural
            except Exception as orientation_e:
                print(f"[WARN] Failed to lock orientation: {orientation_e}")

            print("[OK] Device configured: settings applied, orientation locked")

        except Exception as e:
            print(f"[WARN] Warning configuring device: {e}")

    def get_screenshot(self, retries: int = 3) -> Optional[str]:
        """Capture screenshot and return file path"""
        if not self.is_connected or not self.device:
            return None

        for attempt in range(retries):
            try:
                # Create temp file
                with tempfile.NamedTemporaryFile(
                    suffix=".png", delete=False
                ) as tmp_file:
                    screenshot_path = tmp_file.name

                # Capture to file
                self.device.screenshot(screenshot_path)
                return screenshot_path

            except Exception as e:
                print(f"[WARN] Failed to capture screenshot (attempt {attempt + 1}/{retries}): {e}")
                if attempt < retries - 1:
                    time.sleep(1.0)
        
        print("[ERROR] Failed to capture screenshot after all retries.")
        return None

    def get_ui_hierarchy(self, retries: int = 3) -> Optional[str]:
        """Get current UI hierarchy XML"""
        if not self.is_connected or not self.device:
            return None

        for attempt in range(retries):
            try:
                return self.device.dump_hierarchy()
            except Exception as e:
                print(f"[WARN] Failed to get UI hierarchy (attempt {attempt + 1}/{retries}): {e}")
                if attempt < retries - 1:
                    time.sleep(1.0)
        
        print("[ERROR] Failed to get UI hierarchy after all retries.")
        return None

    def click_element(self, resource_id: str) -> bool:
        """Click element by resource ID"""
        if not self.is_connected or not self.device:
            return False

        try:
            self.device(resourceId=resource_id).click()
            time.sleep(0.5)
            return True
        except Exception as e:
            print(f"[WARN] Click failed: {e}")
            return False

    def click_at_coordinates(self, x: int, y: int) -> bool:
        """Click at exact screen coordinates (bounds-based approach)"""
        if not self.is_connected or not self.device:
            return False

        try:
            self.device.click(x, y)
            time.sleep(0.5)
            return True
        except Exception as e:
            print(f"[WARN] Coordinate click failed at ({x},{y}): {e}")
            return False

    def swipe(self, direction: str, distance: int = 200) -> bool:
        """Swipe in direction"""
        if not self.is_connected or not self.device:
            return False

        try:
            # Get screen dimensions
            width, height = self.device.window_size()

            # Calculate safe swipe endpoints (avoid edges to prevent BACK gesture)
            # Center of the swipe
            cx, cy = width // 2, int(height * 0.85) # Lower part of screen for mode carousel
            
            half_dist = distance // 2

            if direction == "left":
                self.device.swipe(cx + half_dist, cy, cx - half_dist, cy)
            elif direction == "right":
                self.device.swipe(cx - half_dist, cy, cx + half_dist, cy)
            elif direction == "up":
                self.device.swipe(cx, int(height * 0.7) + half_dist, cx, int(height * 0.7) - half_dist)
            elif direction == "down":
                self.device.swipe(cx, int(height * 0.7) - half_dist, cx, int(height * 0.7) + half_dist)

            time.sleep(0.5)
            return True

        except Exception as e:
            print(f"[WARN] Swipe failed: {e}")
            return False

    def press_key(self, key: str) -> bool:
        """Press hardware key"""
        if not self.is_connected or not self.device:
            return False

        try:
            self.device.press(key)
            time.sleep(0.3)
            return True
        except Exception as e:
            print(f"[WARN] Key press failed: {e}")
            return False

    def check_system_overlays(self) -> bool:
        """Check and dismiss system overlays"""
        if not self.is_connected or not self.device:
            return False

        try:
            hierarchy = self.device.dump_hierarchy()

            # Check for common overlays
            if "com.android.systemui" in hierarchy:
                if any(x in hierarchy.lower() for x in ["battery", "low", "warning"]):
                    self.device.press("back")
                    time.sleep(0.5)
                    return True

            # Check for first-run permission popups
            if "com.android.permissioncontroller" in hierarchy:
                try:
                    if self.device(textMatches="(?i)while using the app").exists:
                        self.device(textMatches="(?i)while using the app").click()
                    elif self.device(textMatches="(?i)allow").exists:
                        self.device(textMatches="(?i)allow").click()
                    else:
                        self.device.press("back")
                    time.sleep(1.0)
                    return True
                except Exception as perm_e:
                    print(f"[WARN] Permission click failed: {perm_e}")

            return False

        except Exception as e:
            print(f"[WARN] Overlay check failed: {e}")
            return False

    def check_thermal_state(self) -> bool:
        """Check if device is overheating (> 40C)"""
        if not self.is_connected or not self.device:
            return False
            
        try:
            output = self.device.shell("dumpsys battery").output
            for line in output.split('\n'):
                if 'temperature' in line:
                    # temperature is usually in tenths of a degree (e.g., 340 = 34.0C)
                    temp_val = int(line.split(':')[1].strip())
                    if temp_val >= 400:
                        print(f"[WARN] Thermal limit reached: {temp_val/10.0}°C")
                        return True
            return False
        except Exception as e:
            print(f"[WARN] Thermal check failed: {e}")
            return False

    def wait_for_stable_state(self, timeout: int = 5) -> bool:
        """Wait for UI to stabilize after actions"""
        if not self.is_connected or not self.device:
            return False

        try:
            # Wait for processing indicators to disappear
            start_time = time.time()
            while time.time() - start_time < timeout:
                hierarchy = self.device.dump_hierarchy()

                # Check for processing indicators
                is_stable = all(
                    keyword not in hierarchy.lower()
                    for keyword in ["progress", "saving", "loading", "processing"]
                )

                if is_stable:
                    return True

                time.sleep(0.5)

            return False

        except Exception as e:
            print(f"[WARN] Stability check failed: {e}")
            return False

    def disconnect(self):
        """Disconnect from device"""
        self.device = None
        self.is_connected = False
        print("[OK] Device disconnected")


class TestSession:
    """Manages a camera testing session"""

    def __init__(self, device_manager: DeviceManager):
        self.device = device_manager
        self.session_id = int(time.time())
        self.test_results = []

    def capture_state(self) -> dict:
        """Capture current device state"""
        return {
            "screenshot": self.device.get_screenshot(),
            "hierarchy": self.device.get_ui_hierarchy(),
            "timestamp": time.time()
        }

    def record_result(self, action: str, status: str, details: str = ""):
        """Record test result"""
        self.test_results.append({
            "timestamp": time.time(),
            "action": action,
            "status": status,
            "details": details
        })

    def get_summary(self) -> dict:
        """Get session summary"""
        total_actions = len(self.test_results)
        successful = sum(1 for r in self.test_results if r["status"] == "success")

        return {
            "session_id": self.session_id,
            "total_actions": total_actions,
            "successful_actions": successful,
            "success_rate": (successful / total_actions * 100) if total_actions > 0 else 0,
            "results": self.test_results
        }
