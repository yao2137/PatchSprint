"""Capture the screenshots used in the report and the slides from the running application.

Start the application first (python app.py --port 7861), then run this script with
an interpreter that has Playwright and a local Chrome:

    python scripts/capture_screenshots.py --url http://127.0.0.1:7861 --out results/demo \
        --edge "CanItEdit: <problem name>"

Every image is a real state of the application; nothing is edited afterwards.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEWPORT = {"width": 1440, "height": 1000}
PANEL_HEIGHT = 340  # CSS pixels of the right-hand column shown in a panel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:7861")
    ap.add_argument("--out", type=Path, default=Path("results/demo"))
    ap.add_argument("--edge", default=None, help="label of an example with little copied text, for the edge case")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2, locale="en-US")

        def ready() -> None:
            # The app keeps a heartbeat connection open, so the network never goes idle; wait for the page itself.
            page.wait_for_selector("text=Edit file", timeout=60_000)
            time.sleep(1.5)

        page.goto(args.url, wait_until="load")
        ready()

        def panel(name: str, height: int = PANEL_HEIGHT, top: str = ".ps-cards") -> None:
            """Screenshot of the right-hand column, starting at the element `top`."""
            box = page.locator(".ps-cards").bounding_box()
            y = page.locator(top).first.bounding_box()["y"]
            clip = {"x": box["x"] - 8, "y": y - 8, "width": box["width"] + 16, "height": height}
            page.screenshot(path=str(args.out / f"shot_{name}.png"), clip=clip)

        def inputs(name: str, height: int = PANEL_HEIGHT) -> None:
            """Screenshot of the left-hand column from its top: controls, instruction, and the start of the file."""
            cards = page.locator(".ps-cards").bounding_box()
            left = page.get_by_label("Example").first.bounding_box()
            x = left["x"] - 24
            clip = {"x": x, "y": cards["y"] - 8, "width": cards["x"] - 16 - x, "height": height}
            page.screenshot(path=str(args.out / f"shot_{name}.png"), clip=clip)

        def app(name: str) -> None:
            """Both columns, from the controls down to the end of the file editor."""
            cards = page.locator(".ps-cards").bounding_box()
            left = page.get_by_label("Example").first.bounding_box()
            bottom = page.get_by_role("button", name="Continue with the edited file").bounding_box()
            x, y = left["x"] - 24, cards["y"] - 8
            clip = {"x": x, "y": y, "width": cards["x"] + cards["width"] + 8 - x, "height": bottom["y"] + bottom["height"] + 16 - y}
            page.screenshot(path=str(args.out / f"shot_{name}.png"), clip=clip)

        def run_edit() -> None:
            page.get_by_role("button", name="Edit file").click()
            # The result card of an earlier run also says "faster": wait until it is gone, then until the new one appears.
            page.wait_for_function("!document.querySelector('.ps-cards').innerText.includes('faster')", timeout=60_000)
            page.wait_for_selector("text=faster", timeout=300_000)
            time.sleep(0.6)

        # Warm-up run of the default example, so that the recorded run shows steady-state speed.
        run_edit()

        # (a) input, before the recorded run: reload to clear the previous result.
        page.reload(wait_until="load")
        ready()
        inputs("input")

        # (b) while running: PatchSprint finished, standard decoding still going.
        page.get_by_role("button", name="Edit file").click()
        page.wait_for_selector(".ps-add", timeout=120_000)          # the diff of the PatchSprint result is on screen
        page.wait_for_function("document.querySelectorAll('.ps-card')[1].innerText.includes('running')", timeout=120_000)
        time.sleep(1.2)
        panel("running")

        # (c) result, (d) token origin, edited file
        page.wait_for_selector("text=faster", timeout=300_000)
        time.sleep(0.6)
        panel("result")
        app("app")
        page.get_by_role("tab", name="Where the speed comes from").click()
        time.sleep(0.5)
        panel("origin", top="[role=tablist]")     # start at the tab bar: the colored file is the content here
        page.get_by_role("tab", name="Edited file").click()
        time.sleep(0.5)
        panel("edited", top="[role=tablist]")
        page.get_by_role("tab", name="Diff").click()

        # draft length 4 on the same example
        number = page.locator("input[type=number]").first
        number.fill("4")
        number.press("Enter")
        run_edit()
        panel("k4")
        number.fill("16")
        number.press("Enter")

        # (f) error handling: no instruction, on a fresh page so that no earlier result is shown
        page.reload(wait_until="load")
        ready()
        instruction = page.get_by_label("Instruction")
        instruction.fill("")
        instruction.press("Tab")   # the textbox submits its value when it loses focus
        time.sleep(0.3)
        page.get_by_role("button", name="Edit file").click()
        page.wait_for_selector("text=Not started:", timeout=30_000)
        time.sleep(0.4)
        panel("error")

        # (e) edge case: an example with little copied text
        if args.edge:
            page.reload(wait_until="load")
            ready()
            page.get_by_label("Example").first.click()
            page.get_by_role("option", name=args.edge).click()
            time.sleep(0.8)
            run_edit()   # warm-up
            run_edit()
            panel("edge")

        browser.close()
    print("screenshots ->", args.out)


if __name__ == "__main__":
    main()
