"""
Gate 3 Tests: Live Headless Playwright UI, Carbon CRT Hacker Visual Theme,
Red Text-Only ::selection Rule, All 6 Dropdowns, All 6 Tabs, Theme Persistence
Across Reloads, Default-ON Telemetry HUD + Resource-Saving OFF Pause, and
Responsive Mobile Viewport (412x915 Google Pixel 9 Pro XL).
"""
from __future__ import annotations

import asyncio
import socket
from pathlib import Path

import pytest
import uvicorn
from playwright.async_api import async_playwright

from garlic_hub.app import create_app


@pytest.mark.asyncio
async def test_carbon_crt_ui_dropdowns_tabs_theme_and_mobile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GARLIC_LLM_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("GARLIC_PS4_HOST", "127.0.0.1")
    monkeypatch.setenv("GARLIC_PS4_PORT", "59995")

    app = create_app(config_dir=tmp_path / "cfg")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    uv_srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    srv_task = asyncio.create_task(uv_srv.serve())
    while not uv_srv.started:
        await asyncio.sleep(0.05)

    base_url = f"http://127.0.0.1:{port}"
    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(viewport={"width": 1440, "height": 900})
            page = await context.new_page()

            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            await page.goto(base_url, wait_until="networkidle")
            await page.wait_for_timeout(350)

            # 1. Verify Carbon CRT Hacker visual styles (#000000 canvas, carbon-fiber bars, glass panels, CRT green, ::selection red)
            styles = await page.evaluate(
                """() => {
                const bodyStyle = getComputedStyle(document.body);
                const barStyle = getComputedStyle(document.getElementById('top-menubar'));
                const panelStyle = getComputedStyle(document.getElementById('telemetry-hud'));
                let selectionRule = null;
                for (const sheet of document.styleSheets) {
                  for (const rule of sheet.cssRules) {
                    if (rule.selectorText && rule.selectorText.includes('::selection')) {
                      selectionRule = {
                        color: rule.style.getPropertyValue('color').trim(),
                        background: rule.style.getPropertyValue('background').trim(),
                      };
                      break;
                    }
                  }
                }
                const rootVars = getComputedStyle(document.documentElement);
                return {
                  bodyBg: bodyStyle.backgroundColor,
                  bodyColor: bodyStyle.color,
                  barBgImage: barStyle.backgroundImage,
                  panelBg: panelStyle.backgroundColor,
                  selectionRule,
                  selRedVar: rootVars.getPropertyValue('--selection-red').trim(),
                  selBgVar: rootVars.getPropertyValue('--selection-bg').trim(),
                };
            }"""
            )
            assert styles["bodyBg"] == "rgb(0, 0, 0)"
            assert styles["bodyColor"] == "rgb(51, 255, 51)"
            assert "gradient" in styles["barBgImage"]
            assert styles["panelBg"].startswith("rgba(0, 0, 0,")
            assert styles["selectionRule"] is not None
            assert styles["selRedVar"].upper() == "#FF1E2D"
            assert styles["selBgVar"] == "transparent"

            # 2. Click & verify all 6 Top Carbon-Fiber Dropdown Menus
            for menu_name in ("session", "ps4", "agents", "memory", "system", "view"):
                trigger = page.locator(f'.menu-item[data-menu="{menu_name}"] .menu-trigger')
                dropdown = page.locator(f'.menu-item[data-menu="{menu_name}"] .dropdown-menu')
                await trigger.click()
                assert await dropdown.is_visible()
                assert await trigger.get_attribute("aria-expanded") == "true"
            await page.keyboard.press("Escape")

            # 3. Click & verify all 6 Workspace Tabs
            for tab_name in ("chat", "memory", "research", "escalation", "server", "settings"):
                await page.locator(f'.tab-btn[data-tab="{tab_name}"]').click()
                assert await page.locator(f"#tab-{tab_name}").is_visible()

            # 4. Verify Deep Settings Theme Preset + Custom Color Persistence Across Reload
            await page.locator('.preset-card[data-preset-id="amber-phosphor"]').click()
            await page.wait_for_timeout(250)
            amber_color = await page.evaluate("() => getComputedStyle(document.body).color")
            assert amber_color == "rgb(255, 176, 0)"

            await page.reload(wait_until="networkidle")
            await page.wait_for_timeout(300)
            reloaded_color = await page.evaluate("() => getComputedStyle(document.body).color")
            assert reloaded_color == "rgb(255, 176, 0)"

            # Reset back to Carbon CRT Green
            await page.locator('.tab-btn[data-tab="settings"]').click()
            await page.locator("#btn-reset-theme").click()
            await page.wait_for_timeout(250)
            reset_color = await page.evaluate("() => getComputedStyle(document.body).color")
            assert reset_color == "rgb(51, 255, 51)"

            # 5. Verify Default-ON Telemetry HUD & Resource-Saving OFF Toggle
            hud = page.locator("#telemetry-hud")
            assert await hud.is_visible()
            assert await page.locator("#telemetry-state-label").inner_text() == "ON"

            await page.locator("#btn-telemetry-master").click()
            await page.wait_for_timeout(300)
            assert await page.locator("#telemetry-state-label").inner_text() == "OFF"
            assert app.state.telemetry.enabled is False
            assert len(app.state.telemetry._subscribers) == 0

            # Toggle back ON
            await page.locator("#btn-telemetry-master").click()
            await page.wait_for_timeout(300)
            assert await page.locator("#telemetry-state-label").inner_text() == "ON"

            # 6. Verify Responsive Mobile Viewport (412x915 — Google Pixel 9 Pro XL)
            await page.set_viewport_size({"width": 412, "height": 915})
            await page.locator('.tab-btn[data-tab="chat"]').click()
            await page.wait_for_timeout(200)
            overflow_ok = await page.evaluate(
                "() => document.documentElement.scrollWidth <= window.innerWidth + 1"
            )
            assert overflow_ok is True

            assert console_errors == [], f"Unexpected browser console errors: {console_errors}"
            assert page_errors == [], f"Unexpected uncaught page errors: {page_errors}"
            await browser.close()
    finally:
        uv_srv.should_exit = True
        await srv_task
