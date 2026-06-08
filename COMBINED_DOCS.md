# Agentic Camera Testing Framework

Automated Samsung Camera Testing using Gemini Vision (Gemini 2.5 Flash Image), `uiautomator2`, and Stateless Model Context Protocol (MCP).

## 🎯 Core Features

- **Vision-Language Agent**: Uses Gemini 2.5 Flash Image to analyze screenshots and UI hierarchy dynamically.
- **Device Automation**: Controls Android devices via `uiautomator2`. Automatically handles device configuration (orientation lock to portrait, idle timeout bypass).
- **Viewfinder Masking**: Automatically filters out the live camera feed (`TextureView`/`SurfaceView`) from UI analysis to prevent pixel mutation from causing false positive readings.
- **Mode Lock & Verification**: Enforces strict constraints in the LLM prompt to prevent navigating away from the intended mode (e.g., no swiping away from PHOTO mode). Verifies mode stability after every action.
- **Transient State Handling**: Detects processing spinners and saving indicators, waiting for stable UI states before triggering the next agent action.
- **System Overlay Monitoring**: Detects and dismisses universal system overlays (low battery warnings, permission popups).

## 🏗️ Architecture & Data Flow

The framework operates on a **Stateless MCP Protocol**. Unlike traditional server-client models, no session is stored on the server. All context (screenshot, UI XML, action history) is bundled and sent with every single request.

```text
1. DEVICE CAPTURE: Screenshot PNG + UI Hierarchy XML
   ↓
2. UI PARSING: Filter viewfinder + Extract clickable elements
   ↓
3. PROMPT CONSTRUCTION: Mode lock constraints + Action history + UI elements
   ↓
4. VLM ANALYSIS: Gemini 2.5 Flash Image makes an action decision
   ↓
5. ACTION EXECUTION: CLICK, SWIPE, WAIT, PRESS, DONE (via uiautomator2)
   ↓
6. MODE VERIFICATION: Check if still in intended mode. If changed, end test.
   ↓
(Repeat Next Cycle)
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
# OR install individually:
pip install google-generativeai python-dotenv uiautomator2 pillow
```

### 2. Configuration
Your `.env` file should contain your Gemini API key:
```env
GEMINI_API_KEY=your_api_key_here
MCP_PORT=3000
```

### 3. Usage Modes

**Demo Mode (No Device Needed):**
Tests the framework initialization and UI parsing offline.
```bash
python camera_agent.py
```

**Real Device Testing:**
Ensure your Android device is connected with USB debugging enabled.
```bash
python -m uiautomator2 init  # Initialize uiautomator2 on the device
python orchestrator.py       # Run the test suite
```

**Interactive MCP Client / Server Demo:**
Chat directly with the agent or see the stateless MCP server in action.
```bash
python client.py
python server.py
```

## 🎮 Writing Test Scenarios

The framework allows orchestrating complex camera tests by defining `mode`, `objective`, and `max_cycles`:

```python
# Inside orchestrator.py
result = orchestrator.execute_test_cycle(
    mode="PHOTO",
    objective="Take a single photo",
    max_cycles=10
)
```

**Supported VLM Actions:**
- `CLICK`: Tap a UI element by its mapped ID.
- `SWIPE`: Swipe left/right/up/down. *(Restricted by the agent during locked-mode tests to prevent drift)*.
- `WAIT`: Wait for UI stabilization.
- `PRESS`: Hardware key press (e.g., volume for capture, back).
- `DONE`: Conclude the test objective.

## ⚙️ Edge Cases & Troubleshooting

- **Encoding Errors (Windows):** The codebase uses safe `[OK]`, `[ERROR]`, `[WARN]` text tags instead of emojis to prevent `cp1252` encoding crashes on Windows terminals.
- **Empty UI Hierarchy:** Occasional empty XML trees from Android's accessibility layer are safely ignored, triggering a `WAIT` action for the UI to recover.
- **Mode Drift:** If the agent accidentally leaves the intended testing mode (e.g., enters video instead of photo), the framework detects the mode drift and safely terminates the test cycle to preserve test data validity.
- **API Quota Exceeded:** The free tier of Gemini limits usage (e.g., 15 requests/day). Check quotas at `https://ai.dev/rate-limit`.
- **Thermal Throttling:** Prolonged camera tests can cause device heating. Ensure test cycles have adequate resting periods between suites.