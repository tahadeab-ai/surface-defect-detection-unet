"""Branch-only browser fixture. No real checkpoint, user document, or deployment."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import socket
import stat
import struct
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

import cv2
import gradio as gr
import numpy as np
import torch
from playwright.sync_api import TimeoutError as BrowserTimeout, expect, sync_playwright

SOURCE_FILES = (
    "app/app.py",
    "src/__init__.py",
    "src/inference.py",
    "src/dataset.py",
    "src/model.py",
)
BASE_VERSION = "6.34.0"
BROWSER_VERSION = "161.0.8219.4"
PORT = 7860
URL = f"http://127.0.0.1:{PORT}"
INPUT_LABEL = "Surface image (upload or paste)"
SUBMITTED_LABEL = "Analyzed source image"
OVERLAY_LABEL = "Predicted region overlay"
MASK_LABEL = "Binary mask (0 = background, 255 = retained region)"
STAGE = "BOOT"


def need(condition):
    if not condition:
        raise ValueError("Bounded browser qualification check failed")


def marker(name):
    print("SURFACE_BROWSER_" + name, flush=True)


def stage(name):
    global STAGE
    STAGE = name
    marker("STAGE_" + name)


def private_copy(repo, root):
    need(not root.exists())
    root.mkdir(mode=0o700)
    for relative in SOURCE_FILES:
        source = repo / relative
        entry = source.lstat()
        need(stat.S_ISREG(entry.st_mode) and 0 < entry.st_size <= 131072)
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as original, target.open("xb") as copied:
            shutil.copyfileobj(original, copied)
        need(hashlib.sha256(target.read_bytes()).digest() == hashlib.sha256(source.read_bytes()).digest())
    need(not (root / "checkpoints").exists())
    return root


def fixture_image(path, width, height, rgb):
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = rgb
    need(not path.exists() and cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)))
    return hashlib.sha256(image.tobytes()).hexdigest()


def component_block(page, label):
    item = page.get_by_text(label, exact=True)
    expect(item).to_have_count(1)
    expect(item).to_be_visible()
    # Verified against Gradio 6.34.0 Block.svelte: nearest .block wrapper.
    block = item.locator("xpath=ancestor::*[contains(concat(' ', normalize-space(@class), ' '), ' block ')][1]")
    expect(block).to_have_count(1)
    return block


def image_shape_and_color(block, width, height, color=None, sample=None):
    image = block.locator("img")
    expect(image).to_have_count(1)
    expect(image).to_be_visible()
    handle = image.element_handle()
    need(handle is not None)
    block.page.wait_for_function(
        "(el) => el.complete && el.naturalWidth > 0 && el.naturalHeight > 0", arg=handle,
        timeout=10000,
    )
    result = image.evaluate("""(el, sample) => {
        const canvas = document.createElement('canvas');
        canvas.width = el.naturalWidth;
        canvas.height = el.naturalHeight;
        const ctx = canvas.getContext('2d', {willReadFrequently: true});
        ctx.drawImage(el, 0, 0);
        return [el.naturalWidth, el.naturalHeight,
                ...ctx.getImageData(sample ? sample[0] : Math.floor(el.naturalWidth/2),
                                    sample ? sample[1] : Math.floor(el.naturalHeight/2), 1, 1).data];
    }""", sample)
    need(result[:2] == [width, height])
    # Browser-side output may be encoded lossily. Require unmistakable
    # center RGB identity, while the callback proves exact input bytes.
    if color is not None:
        need(all(abs(result[2 + i] - color[i]) <= 15 for i in range(3)) and result[5] == 255)


def upload(page, path, width, height, color):
    block = component_block(page, INPUT_LABEL)
    remove = block.get_by_role("button", name="Remove Image", exact=True)
    if remove.count():
        expect(remove).to_have_count(1)
        remove.click()
        expect(block.locator("img")).to_have_count(0)
    button = block.get_by_role("button", name="Drop an image file here to upload", exact=True)
    expect(button).to_have_count(1)
    expect(button).to_be_enabled()
    with page.expect_file_chooser(timeout=10000) as chooser:
        button.click()
    chooser.value.set_files(str(path))
    image_shape_and_color(block, width, height, color)


def browser_context(browser, width, height, scheme):
    context = browser.new_context(
        viewport={"width": width, "height": height},
        device_scale_factor=1, color_scheme=scheme, locale="en-US",
        service_workers="block", accept_downloads=False,
    )
    counts = {"blocked_external": 0, "analysis": 0, "invalid_queue": 0, "page_error": 0}

    def route_request(route):
        target = urlparse(route.request.url)
        if target.scheme in ("http", "https") and target.hostname == "127.0.0.1" and target.port == PORT:
            route.continue_()
        else:
            # No raw URL or body in receipts. The network namespace also
            # excludes external interfaces and routes for server and browser.
            counts["blocked_external"] += 1
            route.abort()

    context.route("**/*", route_request)
    page = context.new_page()
    page.set_default_timeout(10000)
    page.on("pageerror", lambda _: counts.__setitem__("page_error", counts["page_error"] + 1))
    return context, page, counts


def monitor_analysis(page, counts, analysis_index):
    def check(request):
        if request.method != "POST" or urlparse(request.url).path != "/gradio_api/queue/join":
            return
        try:
            body = request.post_data_json
            index = body["fn_index"]
            if type(index) is not int:
                raise ValueError
            if index == analysis_index:
                counts["analysis"] += 1
        except Exception:
            counts["invalid_queue"] += 1
    page.on("request", check)


def layout(page, width, height, dark):
    need(page.viewport_size == {"width": width, "height": height})
    page.wait_for_function(
        "(dark) => document.body.classList.contains('dark') === dark", arg=dark, timeout=10000,
    )
    need(page.evaluate("""() => document.documentElement.scrollWidth <= innerWidth + 1
                             && document.body.scrollWidth <= innerWidth + 1"""))
    for item in (
        page.get_by_role("heading", name="Surface inspection", exact=True),
        page.get_by_role("button", name="Analyze image", exact=True),
        component_block(page, INPUT_LABEL),
        component_block(page, SUBMITTED_LABEL),
        component_block(page, OVERLAY_LABEL),
    ):
        expect(item).to_be_visible()
        box = item.bounding_box()
        need(box is not None and box["x"] >= -1 and box["x"] + box["width"] <= width + 1)
    need(page.get_by_role("button", name="Analyze image", exact=True).bounding_box()["height"] >= 40)


def contrast(locator):
    expect(locator).to_be_visible()
    value = locator.evaluate("""el => {
        const canvas = document.createElement('canvas'); canvas.width=canvas.height=1;
        const ctx=canvas.getContext('2d',{willReadFrequently:true});
        const rgba = v => {
            ctx.clearRect(0,0,1,1); ctx.fillStyle=v; ctx.fillRect(0,0,1,1);
            return Array.from(ctx.getImageData(0,0,1,1).data);
        };
        const over = (fg,bg) => fg.slice(0,3).map((v,i)=>v*(fg[3]/255)+bg[i]*(1-fg[3]/255));
        const chain=[]; let n=el;
        while(n){ const style=getComputedStyle(n);
            if(style.backgroundImage !== 'none' || Number(style.opacity) !== 1) return null;
            chain.unshift(rgba(style.backgroundColor)); n=n.parentElement;
        }
        let bg=[255,255,255]; for(const layer of chain) bg=over(layer,bg);
        const fg=over(rgba(getComputedStyle(el).color),bg);
        const linear=x=>{x/=255;return x<=0.04045?x/12.92:((x+0.055)/1.055)**2.4;};
        const y=c=>0.2126*linear(c[0])+0.7152*linear(c[1])+0.0722*linear(c[2]);
        const a=y(fg),b=y(bg); return (Math.max(a,b)+0.05)/(Math.min(a,b)+0.05);
    }""")
    need(isinstance(value, (int, float)) and math.isfinite(value) and value >= 4.5)
    return round(value, 2)


def capture(page, destination, viewport_width, viewport_height):
    need(not destination.exists())
    data = page.screenshot(full_page=True, animations="disabled", timeout=15000)
    need(33 <= len(data) <= 4 * 1024 * 1024 and
         data[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" and data[-8:-4] == b"IEND")
    width, height = struct.unpack(">II", data[16:24])
    need(width == viewport_width and viewport_height <= height <= 5000)
    with destination.open("xb") as target:
        target.write(data)


def empty_result(page):
    expect(component_block(page, SUBMITTED_LABEL).locator("img")).to_have_count(0)
    expect(component_block(page, OVERLAY_LABEL).locator("img")).to_have_count(0)
    # Metric headings remain defined; each must have its own placeholder.
    for name in ("Retained regions", "Predicted pixel coverage", "Processing time"):
        header = page.get_by_role("heading", name=name, exact=True)
        expect(header).to_be_visible()
        expect(header.locator("xpath=..").get_by_text("—", exact=True)).to_have_count(1)
    expect(page.get_by_text("No analyzed submission.", exact=True)).to_be_visible()


def show_mask(page):
    # The exact Gradio 6.34.0 Accordion source includes a visible triangle
    # in the button name and toggles its 'open' class (no aria-expanded).
    accordion = page.get_by_role("button", name=re.compile(r"^Binary prediction mask(?:\s+▼)?$"))
    expect(accordion).to_have_count(1)
    if not accordion.evaluate("(el) => el.classList.contains('open')"):
        accordion.click()
    block = component_block(page, MASK_LABEL)
    return block


def settings_by_keyboard(page):
    settings = page.get_by_role("button", name=re.compile(r"^Analysis settings(?:\s+▼)?$"))
    expect(settings).to_be_visible()
    settings.focus()
    page.keyboard.press("Enter")
    slider = page.get_by_role("slider", name="range slider for Defect probability cutoff", exact=True)
    expect(slider).to_be_visible()
    # Reach the actual range control by Tab, then change it with arrow keys.
    for _ in range(12):
        if slider.evaluate("(el) => document.activeElement === el"):
            break
        page.keyboard.press("Tab")
    need(slider.evaluate("(el) => document.activeElement === el"))
    page.keyboard.press("ArrowRight")
    need(math.isclose(float(slider.input_value()), 0.55, abs_tol=1e-8))
    return slider


def explicit_analyze(page):
    button = page.get_by_role("button", name="Analyze image", exact=True)
    expect(button).to_be_enabled()
    button.focus()
    page.keyboard.press("Enter")


def counts_ok(counts, analysis_count):
    need(counts["analysis"] == analysis_count and counts["invalid_queue"] == 0 and counts["page_error"] == 0)


def require_calls(fixture, expected):
    actual = fixture.receipt()
    need(len(actual) == len(expected))
    for (shape, digest, cutoff, area), (wanted_shape, wanted_digest, wanted_cutoff, wanted_area) in zip(actual, expected):
        need(shape == wanted_shape and digest == wanted_digest and area == wanted_area and
             math.isclose(cutoff, wanted_cutoff, rel_tol=0.0, abs_tol=1e-8))


def snapshot_details(page, width, height, cutoff, area):
    details = page.get_by_text("Probability cutoff:", exact=True).locator("xpath=..")
    expect(details).to_have_count(1)
    expect(details).to_contain_text(f"{cutoff:.2f}")
    expect(details).to_contain_text(f"{area} px²")
    expect(details).to_contain_text(f"{width} × {height} px")


def prepare_fixture_model(inference):
    real = inference.DefectSegmenter

    class FixtureSegmenter(real):
        def __init__(self, *args, **kwargs):
            self.threshold = 0.5
            self.min_contour_area = 15
            self.device = torch.device("cpu")
            self.target_size = (32, 32)
            self.transform = lambda image: {"image": torch.zeros(3, 32, 32, dtype=torch.float32)}
            self.model = self.synthetic_logits
            self.calls = []
            self.lock = threading.Lock()
            self.first_started = threading.Event()
            self.release_first = threading.Event()

        def synthetic_logits(self, tensor):
            need(tuple(tensor.shape) == (1, 3, 32, 32))
            with self.lock:
                number = len(self.calls)
            if number == 3:
                raise RuntimeError("PRIVATE_SYNTHETIC_FAILURE")
            logits = torch.full((1, 1, 32, 32), -12.0)
            if number == 1:
                logits[:, :, 8:24, 8:24] = 12.0
            return logits

        def predict_image(self, image_input, threshold=None):
            with self.lock:
                self.calls.append((tuple(image_input.shape), hashlib.sha256(image_input.tobytes()).hexdigest(),
                                   float(threshold), int(self.min_contour_area)))
                number = len(self.calls)
                need(number <= 3)
            if number == 1:
                self.first_started.set()
                need(self.release_first.wait(45))
            return super().predict_image(image_input, threshold=threshold)

        def receipt(self):
            with self.lock:
                return list(self.calls)

    inference.DefectSegmenter = FixtureSegmenter
    return real, FixtureSegmenter


def main(args):
    stage("EXACT_SOURCE")
    need(os.geteuid() != 0 and os.getpid() == 1 and Path("/proc/1/status").is_file())
    need(gr.__version__ == BASE_VERSION and importlib.metadata.version("playwright") == "1.66.1")
    need(torch.__version__.split("+")[0] == "2.7.1" and torch.version.cuda is None)
    need(np.__version__ == "1.26.4" and cv2.__version__ == "4.10.0")
    need([name for _, name in socket.if_nameindex()] == ["lo"])
    repo = Path(args.repo).resolve(strict=True)
    workspace = Path(args.case).resolve()
    workspace.mkdir(mode=0o700)
    source = private_copy(repo, workspace / "source")
    sys.path.insert(0, str(source))
    need("app.app" not in sys.modules and "src.inference" not in sys.modules)
    inference = importlib.import_module("src.inference")
    need(Path(inference.__file__).resolve() == source / "src/inference.py" and inference.HAS_TORCH)
    missing_path = source / "checkpoints/best_unet_resnet34.pth"
    need(not missing_path.exists())
    try:
        inference.DefectSegmenter(checkpoint_path=str(missing_path), device="cpu")
    except FileNotFoundError:
        marker("REAL_MISSING_CHECKPOINT_REFUSAL")
    else:
        raise ValueError("Missing checkpoint was not refused")
    fixture = None
    # Existing app-generated sample textures are synthetic, deterministic in
    # this test process, and written only into the private source copy.
    np.random.seed(42)
    if args.mode == "fixture":
        real, fixture_class = prepare_fixture_model(inference)
        try:
            app = importlib.import_module("app.app")
        finally:
            inference.DefectSegmenter = real
        fixture = app.segmenter
        need(isinstance(fixture, fixture_class))
        marker("FIXTURE_SYNTHETIC_SUBCLASS_ONLY")
    else:
        app = importlib.import_module("app.app")
        need(app.segmenter is None and inference.DefectSegmenter.__module__ == "src.inference")
        marker("REAL_APP_MODEL_UNAVAILABLE")
    need(Path(app.__file__).resolve() == source / "app/app.py" and not missing_path.exists())
    functions = [(i, f) for i, f in app.demo.fns.items() if f.fn is app.inspect_snapshot]
    need(len(functions) == 1)
    analysis_index, function = functions[0]
    need(type(analysis_index) is int and function.concurrency_limit == 1 and function.trigger_mode == "once")

    first_color, second_color = (170, 40, 25), (20, 65, 180)
    first, second = workspace / "synthetic-a.png", workspace / "synthetic-b.png"
    first_hash = fixture_image(first, 96, 64, first_color)
    second_hash = fixture_image(second, 128, 80, second_color)
    screens = Path(args.screens).resolve(strict=True)
    stage("LOOPBACK_LAUNCH")
    launch = app.demo.launch(server_name="127.0.0.1", server_port=PORT, share=False, show_error=False,
                             prevent_thread_lock=True, inbrowser=False, quiet=True)
    need(launch[1].rstrip("/") == URL and launch[2] is None)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                need(browser.version == BROWSER_VERSION)
                marker("BROWSER_VERSION_PASS")
                if args.mode == "missing":
                    for width, height, scheme in ((1280, 900, "light"), (390, 844, "dark")):
                        stage("MISSING_" + scheme.upper())
                        context, page, counts = browser_context(browser, width, height, scheme)
                        try:
                            monitor_analysis(page, counts, analysis_index)
                            page.goto(URL, wait_until="domcontentloaded", timeout=20000)
                            status = page.get_by_role("heading", name="MODEL UNAVAILABLE — no inspection performed")
                            expect(status).to_be_visible()
                            expect(page.get_by_role("button", name="Analyze image", exact=True)).to_be_disabled()
                            upload(page, first, 96, 64, first_color)
                            expect(status).to_be_visible()
                            expect(page.get_by_role("button", name="Analyze image", exact=True)).to_be_disabled()
                            empty_result(page)
                            expect(show_mask(page).locator("img")).to_have_count(0)
                            layout(page, width, height, scheme == "dark")
                            title_ratio = contrast(page.get_by_role("heading", name="Surface inspection", exact=True))
                            status_ratio = contrast(status)
                            marker(f"CONTRAST_MISSING_{scheme.upper()} {title_ratio:.2f} {status_ratio:.2f}")
                            counts_ok(counts, 0)
                            capture(page, screens / f"missing-{scheme}.png", width, height)
                        finally:
                            context.close()
                        marker("MISSING_" + scheme.upper() + "_UI_PASS")
                    marker("MISSING_EXACT_ANALYSIS_REQUESTS_0")
                else:
                    stage("FIXTURE_READY")
                    context, page, counts = browser_context(browser, 1280, 900, "light")
                    try:
                        monitor_analysis(page, counts, analysis_index)
                        page.goto(URL, wait_until="domcontentloaded", timeout=20000)
                        expect(page.get_by_text("Local model loaded.", exact=True)).to_be_visible()
                        empty_result(page)
                        upload(page, first, 96, 64, first_color)
                        cutoff = settings_by_keyboard(page)
                        area = page.get_by_role("slider", name="range slider for Minimum contour area (px²)", exact=True)
                        expect(area).to_be_visible()
                        counts_ok(counts, 0)
                        need(fixture.receipt() == [])
                        marker("INPUT_EDIT_ZERO_CALLS")
                        stage("FIRST_HELD")
                        explicit_analyze(page)
                        need(fixture.first_started.wait(15))
                        require_calls(fixture, [((64, 96, 3), first_hash, 0.55, 15)])
                        upload(page, second, 128, 80, second_color)
                        cutoff.focus()
                        page.keyboard.press("ArrowRight")
                        area.focus()
                        page.keyboard.press("ArrowRight")
                        need(math.isclose(float(cutoff.input_value()), 0.60, abs_tol=1e-8) and int(float(area.input_value())) == 20)
                        counts_ok(counts, 1)
                        need(len(fixture.receipt()) == 1)
                        marker("FIRST_INFLIGHT_EDIT_NO_EXTRA_CALL")
                        fixture.release_first.set()
                        stage("FIRST_BOUND")
                        heading = page.get_by_role("heading", name="Predicted regions retained", exact=True)
                        expect(heading).to_be_visible()
                        snapshot_details(page, 96, 64, 0.55, 15)
                        image_shape_and_color(component_block(page, SUBMITTED_LABEL), 96, 64, first_color)
                        # Point outside the positive region but inside the
                        # legacy opaque badge: actual overlay must preserve it.
                        image_shape_and_color(component_block(page, OVERLAY_LABEL), 96, 64, first_color, sample=(12, 12))
                        mask_block = show_mask(page)
                        image_shape_and_color(mask_block, 96, 64)
                        marker(f"CONTRAST_FIRST {contrast(heading):.2f}")
                        expect(page.get_by_role("heading", name="Retained regions", exact=True).locator("xpath=..")).to_contain_text("1")
                        expect(page.get_by_text("FAIL — DEFECT DETECTED", exact=False)).to_have_count(0)
                        layout(page, 1280, 900, False)
                        counts_ok(counts, 1)
                        capture(page, screens / "fixture-positive-light.png", 1280, 900)
                        marker("FIRST_SNAPSHOT_BOUND_PASS")
                        stage("SECOND_BOUND")
                        page.set_viewport_size({"width": 390, "height": 844})
                        page.emulate_media(color_scheme="dark")
                        explicit_analyze(page)
                        heading = page.get_by_role("heading", name="No regions retained at these settings", exact=True)
                        expect(heading).to_be_visible()
                        snapshot_details(page, 128, 80, 0.60, 20)
                        image_shape_and_color(component_block(page, SUBMITTED_LABEL), 128, 80, second_color)
                        image_shape_and_color(component_block(page, OVERLAY_LABEL), 128, 80, second_color)
                        image_shape_and_color(show_mask(page), 128, 80, (0, 0, 0))
                        require_calls(fixture, [((64, 96, 3), first_hash, 0.55, 15),
                                                ((80, 128, 3), second_hash, 0.60, 20)])
                        counts_ok(counts, 2)
                        layout(page, 390, 844, True)
                        marker(f"CONTRAST_SECOND {contrast(heading):.2f}")
                        expect(page.get_by_role("heading", name="Retained regions", exact=True).locator("xpath=..")).to_contain_text("0")
                        expect(page.get_by_role("heading", name="Predicted pixel coverage", exact=True).locator("xpath=..")).to_contain_text("0.000%")
                        expect(page.get_by_text("PASS — SURFACE NOMINAL", exact=False)).to_have_count(0)
                        capture(page, screens / "fixture-zero-dark.png", 390, 844)
                        marker("SECOND_NO_REGION_COMPACT_PASS")
                        stage("THIRD_ERROR")
                        explicit_analyze(page)
                        expect(page.get_by_role("heading", name="INSPECTION UNAVAILABLE — no result")).to_be_visible()
                        empty_result(page)
                        expect(show_mask(page).locator("img")).to_have_count(0)
                        expect(page.get_by_text("PRIVATE_SYNTHETIC_FAILURE", exact=False)).to_have_count(0)
                        require_calls(fixture, [((64, 96, 3), first_hash, 0.55, 15),
                                                ((80, 128, 3), second_hash, 0.60, 20),
                                                ((80, 128, 3), second_hash, 0.60, 20)])
                        counts_ok(counts, 3)
                        capture(page, screens / "fixture-error-dark.png", 390, 844)
                        marker("THIRD_FAILURE_CLEARS_PASS")
                        marker("FIXTURE_EXACT_ANALYSIS_CALLS_3")
                    finally:
                        fixture.release_first.set()
                        context.close()
            finally:
                browser.close()
    finally:
        if fixture is not None:
            fixture.release_first.set()
        app.demo.close()
    stage("TEARDOWN")
    with socket.socket() as probe:
        probe.settimeout(1)
        need(probe.connect_ex(("127.0.0.1", PORT)) != 0)
    need(not missing_path.exists())
    marker("LOOPBACK_TEARDOWN_PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("missing", "fixture"))
    parser.add_argument("--repo", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--screens", required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as exc:
        category = ("BROWSER_TIMEOUT" if isinstance(exc, BrowserTimeout) else
                    "ASSERTION" if isinstance(exc, AssertionError) else
                    "CHECK" if isinstance(exc, ValueError) else
                    "OS" if isinstance(exc, OSError) else "OTHER")
        marker("HOLD_" + STAGE + "_" + category)
        sys.exit(1)
