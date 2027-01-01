"""Branch-only real missing-checkpoint browser matrix. No real model, user data, or deployment."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import math
import os
import re
import shutil
import socket
import stat
import struct
import sys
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


def diag_expect(label, locator):
    stage("DIAG_" + label)
    return expect(locator)


def failure_category(exc):
    return ("BROWSER_TIMEOUT" if isinstance(exc, BrowserTimeout) else
            "ASSERTION" if isinstance(exc, AssertionError) else
            "CHECK" if isinstance(exc, ValueError) else
            "OS" if isinstance(exc, OSError) else "OTHER")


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


def component_label(page, label):
    # Gradio 6.34.0 BlockLabel.svelte: a real label with this exact test id.
    # Named example buttons use a gallery, not a duplicate input columnheader.
    return page.locator('label[data-testid="block-label"]').and_(page.get_by_text(label, exact=True))


def prove_input_label_partition(page):
    all_text = page.get_by_text(INPUT_LABEL, exact=True)
    item = component_label(page, INPUT_LABEL)
    header = page.locator('th[role="columnheader"]').and_(page.get_by_role("columnheader", name=INPUT_LABEL, exact=True)).and_(all_text)
    diag_expect("INPUT_GLOBAL_TEXT_COUNT", all_text).to_have_count(1)
    diag_expect("INPUT_COMPONENT_LABEL_COUNT", item).to_have_count(1)
    diag_expect("INPUT_COMPONENT_LABEL_VISIBLE", item).to_be_visible()
    diag_expect("INPUT_EXAMPLES_HEADER_COUNT", header).to_have_count(0)
    # Exact sole component label, no duplicate example table header.
    marker("INPUT_LABEL_PARTITION_PASS")


def component_block(page, label):
    item = component_label(page, label)
    diag_expect("COMPONENT_LABEL_COUNT", item).to_have_count(1)
    diag_expect("COMPONENT_LABEL_VISIBLE", item).to_be_visible()
    # Verified against Gradio 6.34.0 Block.svelte: nearest .block wrapper.
    block = item.locator("xpath=ancestor::*[contains(concat(' ', normalize-space(@class), ' '), ' block ')][1]")
    diag_expect("COMPONENT_BLOCK_COUNT", block).to_have_count(1)
    return block


def image_shape_and_color(block, width, height, color=None, sample=None):
    image = block.locator("img")
    diag_expect("IMAGE_COUNT", image).to_have_count(1)
    diag_expect("IMAGE_VISIBLE", image).to_be_visible()
    stage("DIAG_IMAGE_ELEMENT")
    handle = image.element_handle()
    need(handle is not None)
    stage("DIAG_IMAGE_LOAD")
    block.page.wait_for_function(
        "(el) => el.complete && el.naturalWidth > 0 && el.naturalHeight > 0", arg=handle,
        timeout=10000,
    )
    stage("DIAG_IMAGE_PIXELS")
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


def select_example(page, viewport_width):
    # Actual pinned Dataset.svelte presents native gallery buttons for the
    # example_labels; no table columns or off-screen horizontal header.
    buttons = []
    for name in ("Scratch texture", "Pitted texture", "Plain texture"):
        button = page.get_by_role("button", name=name, exact=True)
        diag_expect("EXAMPLE_BUTTON_COUNT", button).to_have_count(1)
        diag_expect("EXAMPLE_BUTTON_VISIBLE", button).to_be_visible()
        diag_expect("EXAMPLE_BUTTON_ENABLED", button).to_be_enabled()
        stage("DIAG_EXAMPLE_BUTTON_BOUNDS")
        box = button.bounding_box()
        need(box is not None and box["width"] > 0 and box["height"] > 0 and
             box["x"] >= -1 and box["x"] + box["width"] <= viewport_width + 1)
        need(button.evaluate("""el => {
            const b = el.getBoundingClientRect();
            const r = document.createRange(); r.selectNodeContents(el);
            const rects = [...r.getClientRects()];
            return el.scrollWidth <= el.clientWidth + 1 && rects.length > 0 &&
                rects.every(x => x.left >= b.left - 1 && x.right <= b.right + 1 &&
                    x.top >= b.top - 1 && x.bottom <= b.bottom + 1);
        }"""))
        buttons.append(button)
    diag_expect("EXAMPLE_RESET_NOTICE", page.get_by_text(
        "Selecting a texture loads the image and resets the settings to "
        "0.50 cutoff and 15 px². It does not analyze the image.", exact=True
    )).to_be_visible()
    stage("DIAG_EXAMPLE_SELECT")
    buttons[0].click()
    image_shape_and_color(component_block(page, INPUT_LABEL), 256, 256)


def upload(page, path, width, height, color):
    block = component_block(page, INPUT_LABEL)
    remove = block.get_by_role("button", name="Remove Image", exact=True)
    if remove.count():
        diag_expect("REMOVE_COUNT", remove).to_have_count(1)
        stage("DIAG_REMOVE_CLICK")
        remove.click()
        diag_expect("REMOVE_IMAGE_EMPTY", block.locator("img")).to_have_count(0)
    button = block.get_by_role("button", name="Drop an image file here to upload", exact=True)
    diag_expect("UPLOAD_BUTTON_COUNT", button).to_have_count(1)
    diag_expect("UPLOAD_BUTTON_ENABLED", button).to_be_enabled()
    stage("DIAG_UPLOAD_CHOOSER")
    with page.expect_file_chooser(timeout=10000) as chooser:
        button.click()
    stage("DIAG_UPLOAD_FILES")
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
    stage("DIAG_LAYOUT_VIEWPORT")
    need(page.viewport_size == {"width": width, "height": height})
    stage("DIAG_LAYOUT_SCHEME")
    page.wait_for_function(
        "(dark) => document.body.classList.contains('dark') === dark", arg=dark, timeout=10000,
    )
    stage("DIAG_LAYOUT_OVERFLOW")
    need(page.evaluate("""() => document.documentElement.scrollWidth <= innerWidth + 1
                             && document.body.scrollWidth <= innerWidth + 1"""))
    for item in (
        page.get_by_role("heading", name="Surface inspection", exact=True),
        page.get_by_role("button", name="Analyze image", exact=True),
        component_block(page, INPUT_LABEL),
        component_block(page, SUBMITTED_LABEL),
        component_block(page, OVERLAY_LABEL),
    ):
        diag_expect("LAYOUT_ITEM_VISIBLE", item).to_be_visible()
        stage("DIAG_LAYOUT_ITEM_BOUNDS")
        box = item.bounding_box()
        need(box is not None and box["x"] >= -1 and box["x"] + box["width"] <= width + 1)
    stage("DIAG_LAYOUT_BUTTON_HEIGHT")
    need(page.get_by_role("button", name="Analyze image", exact=True).bounding_box()["height"] >= 40)
    for label in (SUBMITTED_LABEL, OVERLAY_LABEL, MASK_LABEL):
        item = component_block(page, label)
        stage("DIAG_EMPTY_OUTPUT_HEIGHT")
        box = item.bounding_box()
        # Allow framework label/padding overhead, but not the old 280px
        # image placeholder, while retaining the visible empty panel.
        need(box is not None and 0 < box["height"] <= 240)


def contrast(locator):
    diag_expect("CONTRAST_ITEM_VISIBLE", locator).to_be_visible()
    stage("DIAG_CONTRAST_COMPUTED")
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
    diag_expect("EMPTY_SUBMITTED_IMAGE", component_block(page, SUBMITTED_LABEL).locator("img")).to_have_count(0)
    diag_expect("EMPTY_OVERLAY_IMAGE", component_block(page, OVERLAY_LABEL).locator("img")).to_have_count(0)
    # Metric headings remain defined; each must have its own placeholder.
    for name in ("Regions", "Mask coverage", "Run time"):
        header = page.get_by_role("heading", name=name, level=4, exact=True)
        diag_expect("EMPTY_METRIC_HEADING", header).to_be_visible()
        diag_expect("EMPTY_METRIC_PLACEHOLDER", header.locator("xpath=..").get_by_text("—", exact=True)).to_have_count(1)
        stage("DIAG_METRIC_HEADING_BOUNDS")
        need(header.evaluate("""el => {
            const b = el.getBoundingClientRect();
            const r = document.createRange(); r.selectNodeContents(el);
            const rects = [...r.getClientRects()];
            return b.width > 0 && b.left >= -1 && b.right <= innerWidth + 1 &&
                el.scrollWidth <= el.clientWidth + 1 && rects.length > 0 &&
                rects.every(x => x.left >= b.left - 1 && x.right <= b.right + 1 &&
                    x.top >= b.top - 1 && x.bottom <= b.bottom + 1);
        }"""))
    diag_expect("EMPTY_SUBMISSION_TEXT", page.get_by_text("No analyzed submission.", exact=True)).to_be_visible()


def show_mask(page):
    # The exact Gradio 6.34.0 Accordion source includes a visible triangle
    # in the button name and toggles its 'open' class (no aria-expanded).
    accordion = page.get_by_role("button", name=re.compile(r"^Binary prediction mask(?:\s+▼)?$"))
    diag_expect("MASK_ACCORDION_COUNT", accordion).to_have_count(1)
    stage("DIAG_MASK_OPEN_STATE")
    if not accordion.evaluate("(el) => el.classList.contains('open')"):
        stage("DIAG_MASK_OPEN_CLICK")
        accordion.click()
    block = component_block(page, MASK_LABEL)
    return block


def counts_ok(counts, analysis_count):
    need(counts["analysis"] == analysis_count and counts["invalid_queue"] == 0 and counts["page_error"] == 0)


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
    # Only the genuine missing-checkpoint path is admitted in this matrix.
    need(args.mode == "missing")
    np.random.seed(42)
    app = importlib.import_module("app.app")
    need(app.segmenter is None and inference.DefectSegmenter.__module__ == "src.inference")
    marker("REAL_APP_MODEL_UNAVAILABLE")
    need(Path(app.__file__).resolve() == source / "app/app.py" and not missing_path.exists())
    functions = [(i, f) for i, f in app.demo.fns.items() if f.fn is app.inspect_snapshot]
    need(len(functions) == 1)
    analysis_index, function = functions[0]
    need(type(analysis_index) is int and function.concurrency_limit == 1 and function.trigger_mode == "once")

    first_color = (170, 40, 25)
    first = workspace / "synthetic-a.png"
    fixture_image(first, 96, 64, first_color)
    screens = Path(args.screens).resolve(strict=True)
    need(not list(screens.iterdir()))
    failure = None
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
                matrix = (
                    ("DESKTOP_LIGHT", 1280, 900, "light"),
                    ("DESKTOP_DARK", 1280, 900, "dark"),
                    ("COMPACT_LIGHT", 390, 844, "light"),
                    ("COMPACT_DARK", 390, 844, "dark"),
                )
                for label, width, height, scheme in matrix:
                    stage("MISSING_" + label)
                    context, page, counts = browser_context(browser, width, height, scheme)
                    try:
                        monitor_analysis(page, counts, analysis_index)
                        stage("DIAG_NAVIGATE")
                        page.goto(URL, wait_until="domcontentloaded", timeout=20000)
                        status = page.get_by_role("heading", name="MODEL UNAVAILABLE — no inspection performed")
                        diag_expect("STATUS_INITIAL", status).to_be_visible()
                        diag_expect("ANALYZE_DISABLED_INITIAL", page.get_by_role("button", name="Analyze image", exact=True)).to_be_disabled()
                        stage("DIAG_UPLOAD")
                        prove_input_label_partition(page)
                        stage("DIAG_EXAMPLES")
                        select_example(page, width)
                        counts_ok(counts, 0)
                        upload(page, first, 96, 64, first_color)
                        diag_expect("STATUS_AFTER_UPLOAD", status).to_be_visible()
                        diag_expect("ANALYZE_DISABLED_AFTER_UPLOAD", page.get_by_role("button", name="Analyze image", exact=True)).to_be_disabled()
                        stage("DIAG_EMPTY_RESULT")
                        empty_result(page)
                        stage("DIAG_MASK")
                        diag_expect("MASK_IMAGE_EMPTY", show_mask(page).locator("img")).to_have_count(0)
                        stage("DIAG_LAYOUT")
                        layout(page, width, height, scheme == "dark")
                        stage("DIAG_TITLE_CONTRAST")
                        title_ratio = contrast(page.get_by_role("heading", name="Surface inspection", exact=True))
                        stage("DIAG_STATUS_CONTRAST")
                        status_ratio = contrast(status)
                        marker(f"CONTRAST_MISSING_{label} {title_ratio:.2f} {status_ratio:.2f}")
                        stage("DIAG_COUNTS")
                        counts_ok(counts, 0)
                        stage("DIAG_CAPTURE")
                        destination = screens / ("missing-" + label.lower().replace("_", "-") + ".png")
                        capture(page, destination, width, height)
                        stage("DIAG_POST_CAPTURE_COUNTS")
                        counts_ok(counts, 0)
                    except Exception as exc:
                        failure = (label, STAGE, failure_category(exc))
                        need(counts["analysis"] == 0 and counts["invalid_queue"] == 0)
                    finally:
                        context.close()
                    if failure is not None:
                        break
                    stage("DIAG_CONTEXT_CLOSED_COUNTS")
                    counts_ok(counts, 0)
                    marker("MISSING_MATRIX_CASE_PASS_" + label)
                if failure is None:
                    marker("MISSING_MATRIX_ALL_FOUR_NO_ANALYSIS")
            finally:
                browser.close()
    finally:
        app.demo.close()
    stage("TEARDOWN")
    with socket.socket() as probe:
        probe.settimeout(1)
        need(probe.connect_ex(("127.0.0.1", PORT)) != 0)
    need(not missing_path.exists())
    marker("LOOPBACK_TEARDOWN_PASS")
    if failure is not None:
        marker("MATRIX_FAILURE_" + "_".join(failure))
        sys.exit(2)
    expected = {"missing-desktop-light.png", "missing-desktop-dark.png",
                "missing-compact-light.png", "missing-compact-dark.png"}
    need({item.name for item in screens.iterdir()} == expected)
    marker("MISSING_MATRIX_COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("missing",))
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
