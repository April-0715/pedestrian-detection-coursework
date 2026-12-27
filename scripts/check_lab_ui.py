"""Optional Edge regression test. Requires Playwright and a local Microsoft Edge installation."""

from __future__ import annotations

import argparse
import csv
import io
import logging
import sys
import threading
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.system.app import app


def verify(page, url, screenshots):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(30000)
    page.goto(url)
    loc = page.locator

    def shot(name):
        if screenshots:
            page.screenshot(path=str(ROOT / f"results/figures/lab_{name}.png"))

    expect(loc("#yolov8n .metric")).to_contain_text("1.000")
    expect(loc("#ssdlite [data-kind=fn]")).to_contain_text("1")
    expect(loc("#hog_svm [data-kind=fp]")).to_contain_text("12")
    page.wait_for_function("document.getElementById('device').textContent !== '连接中'")
    for width, height in [(320, 720), (390, 844), (844, 768), (1024, 768), (1920, 1080), (1366, 768)]:
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("document.body.scrollWidth <= window.innerWidth")
        if width > 840:
            assert loc("#yolov8n .frame").bounding_box()["height"] > 160
    page.wait_for_function("Array.from(document.images).filter(x=>!x.hidden).every(x=>x.complete)")
    shot("comparison")
    loc("#ssdlite [data-kind=fn]").click()
    loc("#items button").last.click()
    expect(loc("#detail")).to_be_visible()
    shot("missed")
    page.keyboard.press("Escape")
    loc("#browse").click()
    loc("#keyword").fill("PennPed00043")
    loc("#findModel").select_option("hog_svm")
    loc("#order").select_option("fp")
    expect(loc("#gallery")).to_contain_text("误检 12")
    loc("#gallery button").first.click()
    for kind in ["fp", "gt"]:
        button = loc(f"#layers [data-kind={kind}]")
        initial = button.get_attribute("aria-pressed")
        button.click()
        assert initial != button.get_attribute("aria-pressed")
        button.click()
    loc("#dataset").select_option("MOT17")
    expect(loc("#source")).to_contain_text("MOT17")
    loc("#dataset").select_option("")
    expect(loc("#source")).to_contain_text("PennPed00043")
    loc("#scopeSelect").select_option("all")
    expect(loc("#experimentScores")).to_contain_text("1173")
    loc("#save").click()
    loc("#expConf").press("Home")
    for _ in range(4):
        loc("#expConf").press("ArrowRight")
    expect(loc("#experimentScores")).to_contain_text("794")
    loc("#save").click()
    loc("#version").select_option("lab")
    expect(loc("#experimentScores")).to_contain_text("698")
    loc("#save").click()
    loc("#save").scroll_into_view_if_needed()
    page.evaluate("document.querySelector('.experiment').scrollIntoView()")
    shot("experiment")
    loc("#expIou").press("ArrowRight")
    expect(loc("#scope")).to_contain_text("IoU 0.55")
    loc("#history button").last.click()
    expect(loc("#iou")).to_have_value("50")
    expect(loc("#conf")).to_have_value("55")
    expect(loc("#experimentScores")).to_contain_text("1173")
    with page.expect_download() as info:
        loc("#export").click()
    rows = list(csv.reader(io.StringIO(info.value.path().read_text(encoding="utf-8-sig"))))
    assert len(rows) == 10 and all(len(r) == 13 for r in rows)
    loc("#scopeSelect").select_option("image")
    loc("#file").set_input_files(ROOT / "data/samples/sample_penn_fudan.jpg")
    expect(loc("#source")).to_contain_text("无标注", timeout=60000)
    expect(loc("#iou")).to_be_disabled()
    assert "F1" not in loc("#models").inner_text()
    loc("nav a[href='#report']").click()
    expect(loc("#controlReport")).to_contain_text("随机种子")
    expect(loc("#variants tr")).to_have_count(5)
    page.set_viewport_size({"width": 1440, "height": 960})
    loc("nav a[href='#live']").click()
    loc("#liveVersion").select_option("lab")
    loc("#sourceSelect").select_option("clip")
    loc("#clip").set_input_files(ROOT / "data/samples/demo_pedestrians.mp4")
    loc("#btnStart").click()
    loc("#poster").wait_for(state="hidden")

    def status():
        return page.request.get(url + "/api/live/status").json()

    first = status()
    loc("#confRange").press("ArrowRight")
    expect(loc("#confHint")).to_contain_text("0.30", timeout=15000)
    current = status()
    assert current["generation"] == first["generation"] and current["frames"] > first["frames"]
    assert current["crossings"] is not None
    page.wait_for_function("document.getElementById('toast').hidden")
    shot("live")
    loc("#btnStart").wait_for(state="visible", timeout=60000)
    last = status()
    assert not last["running"] and last["frames"] == 150, last
    print("Local video ended cleanly", last["frames"], last["crossings"])
    page.goto(url + "/?autostart=1&model=ssd&conf=0.35")
    expect(loc("#confHint")).to_contain_text("0.35", timeout=45000)
    assert status()["model"] == "ssdlite"
    loc("#btnStop").click()
    loc("#btnStart").wait_for(state="visible")
    page.goto(url + "/classic")
    loc("#liveImg").wait_for(state="attached")
    assert not errors, errors
    print("Edge regression suite passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    with make_server("127.0.0.1", 0, app, threaded=True) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="msedge")
                verify(browser.new_page(), f"http://127.0.0.1:{server.server_port}", args.screenshots)
                browser.close()
        finally:
            server.shutdown()
