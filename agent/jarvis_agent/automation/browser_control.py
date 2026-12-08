"""
Browser Automation Engine for JARVIS using Playwright.
Supports headless/headed browser sessions, page navigation, form interactions, and screenshots.
"""

from typing import Any, Dict


class BrowserController:
    def __init__(self, headless: bool = True):
        self.headless = headless
        self.is_playwright_installed = self._check_playwright()

    def _check_playwright(self) -> bool:
        try:
            import playwright  # noqa: F401  (availability check; a real import catches broken installs)
            return True
        except ImportError:
            return False

    def navigate_and_extract(self, url: str) -> Dict[str, Any]:
        """Navigates to URL and extracts text content and title."""
        if not self.is_playwright_installed:
            return {
                "success": False,
                "error": "Playwright is not installed. Run 'pip install playwright && playwright install' to enable browser automation."
            }

        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=self.headless)
                page = browser.new_page()
                page.goto(url, timeout=30000)
                title = page.title()
                text = page.inner_text("body")[:3000] # First 3000 chars
                browser.close()
                return {
                    "success": True,
                    "title": title,
                    "content": text,
                }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def capture_web_screenshot(self, url: str, output_path: str = "/tmp/page_screenshot.png") -> Dict[str, Any]:
        if not self.is_playwright_installed:
            return {"success": False, "error": "Playwright not installed."}

        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=self.headless)
                page = browser.new_page()
                page.goto(url, timeout=30000)
                page.screenshot(path=output_path, full_page=True)
                browser.close()
                return {"success": True, "path": output_path}
        except Exception as e:
            return {"success": False, "error": str(e)}
