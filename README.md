# Android Camera VLM Testing Framework

An automated testing framework for the Android/Samsung Camera app using Gemini 2.5 Flash Vision, UIAutomator2, and a Stateless Model Context Protocol (MCP) design.

## Features
- **VLM-Driven Automation**: The LLM visually inspects screenshots and UI XML to make navigational choices without brittle hardcoded coordinates.
- **Viewfinder Masking**: Automatically filters out the live camera feed from XML processing so pixels updating at 30fps don't trigger false positives.
- **Robust Edge Case Handling**: Handles thermal throttling, Android permission popups, system battery overlays, and Android accessibility layer crashes.
- **Mode Drift Protection**: The LLM visually detects if the camera is in the wrong mode (e.g. VIDEO instead of PHOTO) and safely aborts.
- **Token Efficient**: Action history accumulates only ~5 tokens per cycle. A full 50-cycle test costs <$0.01 on Gemini API pay-as-you-go.

## Prerequisites

1. Python 3.8+
2. An Android device (Samsung recommended) connected via USB
3. USB Debugging enabled on the device
4. Gemini API Key

## Setup & Installation

1. **Clone the repository and install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Or manually install: `pip install google-generativeai python-dotenv uiautomator2 pillow`)*

2. **Initialize UIAutomator2 on your device**:
   Ensure your phone is plugged in and unlocked, then run:
   ```bash
   python -m uiautomator2 init
   ```
   *(You may need to tap "Allow" on the phone screen for USB debugging prompts).*

3. **Set your API Key**:
   Create a `.env` file in the root directory and add:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## How to Run

### Option 1: Full Test Orchestrator (Recommended)
This runs the full automated test suite directly on the connected Android device.
```bash
python orchestrator.py
```
*Logs are automatically saved to the `logs/` directory as JSONL files containing every prompt, response, and action taken.*

### Option 2: Interactive MCP Client
Chat directly with the stateless agent in your terminal to see how it answers questions or processes context.
```bash
python client.py
```

### Option 3: Dry Run / Demo
Run a mock offline test loop to see the VLM prompt construction in action without needing a physical phone connected.
```bash
python camera_agent.py
```

## Troubleshooting
- **"Device not connected"**: Run `adb devices` in your terminal to ensure your computer sees the phone.
- **"google-generativeai not installed"**: Ensure you are using the correct Python virtual environment where you ran the pip install.
- **Agent stalls or loops**: Check the `logs/` directory. You may have hit a Gemini rate limit (on the free tier) or the device's screen may have locked.
