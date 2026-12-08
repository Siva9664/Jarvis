"""
GUI & Computer Control Tools for Jarvis.
Provides mouse clicking, mouse movement, keyboard typing, hotkeys, and screenshot capture.
Uses pyautogui with graceful fallbacks.
"""

from typing import Optional

from agent.jarvis_agent.tools.registry import register_tool

pyautogui = None
PYAUTOGUI_AVAILABLE = False

try:
    # pyautogui needs a usable display backend; tkinter is a cheap probe that
    # fails on headless/minimal installs, so GUI tools degrade instead of crashing.
    import tkinter  # noqa: F401  (availability check only)

    import pyautogui
    pyautogui.FAILSAFE = True
    PYAUTOGUI_AVAILABLE = True
except BaseException:
    pyautogui = None
    PYAUTOGUI_AVAILABLE = False


@register_tool(
    name="mouse_click",
    description="Click the mouse at specified (x, y) screen coordinates or at the current mouse position. Button can be 'left', 'right', or 'double'.",
    dangerous=True,
    confirm_prompt="Click mouse on screen",
)
def mouse_click(x: Optional[int] = None, y: Optional[int] = None, button: str = "left") -> str:
    if not PYAUTOGUI_AVAILABLE or pyautogui is None:
        return "GUI automation is unavailable (pyautogui not installed or graphical display not accessible)."
    try:
        if button == "double":
            pyautogui.doubleClick(x=x, y=y)
        else:
            pyautogui.click(x=x, y=y, button=button)
        return f"Mouse click ({button}) executed at ({x}, {y})."
    except Exception as e:
        return f"Failed to execute mouse click: {str(e)}"


@register_tool(
    name="mouse_move",
    description="Move the mouse pointer to coordinates (x, y) on screen.",
    dangerous=False,
)
def mouse_move(x: int, y: int, duration: float = 0.2) -> str:
    if not PYAUTOGUI_AVAILABLE or pyautogui is None:
        return "GUI automation unavailable."
    try:
        pyautogui.moveTo(x=x, y=y, duration=duration)
        return f"Mouse moved to ({x}, {y})."
    except Exception as e:
        return f"Failed to move mouse: {str(e)}"


@register_tool(
    name="type_text",
    description="Type text using the virtual keyboard into the currently focused window.",
    dangerous=True,
    confirm_prompt="Type text into focused window",
)
def type_text(text: str, interval: float = 0.02) -> str:
    if not PYAUTOGUI_AVAILABLE or pyautogui is None:
        return "GUI automation unavailable."
    try:
        pyautogui.write(text, interval=interval)
        return f"Typed {len(text)} characters into active window."
    except Exception as e:
        return f"Failed to type text: {str(e)}"


@register_tool(
    name="press_key",
    description="Press a keyboard key or hotkey combination (e.g. 'enter', 'esc', 'ctrl+c', 'alt+tab').",
    dangerous=True,
    confirm_prompt="Send keyboard hotkey",
)
def press_key(key_or_combination: str) -> str:
    if not PYAUTOGUI_AVAILABLE or pyautogui is None:
        return "GUI automation unavailable."
    try:
        keys = [k.strip() for k in key_or_combination.split("+")]
        if len(keys) == 1:
            pyautogui.press(keys[0])
        else:
            pyautogui.hotkey(*keys)
        return f"Pressed key combination: {key_or_combination}"
    except Exception as e:
        return f"Failed to press key: {str(e)}"


@register_tool(
    name="take_screenshot",
    description="Take a screenshot of the current computer screen and save it to a file path.",
    dangerous=False,
)
def take_screenshot(save_path: str = "/tmp/jarvis_screenshot.png") -> str:
    if not PYAUTOGUI_AVAILABLE or pyautogui is None:
        return "Screenshot capture unavailable (pyautogui / display missing)."
    try:
        screenshot = pyautogui.screenshot()
        screenshot.save(save_path)
        return f"Screenshot saved to {save_path}"
    except Exception as e:
        return f"Failed to capture screenshot: {str(e)}"
