"""Task-scoped independent offline browser inspection, not a production test."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import time
from importlib.metadata import version
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent
CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
INSTRUMENT = """(() => {
window.__glCalls=[];window.__glContexts=[];
const original=HTMLCanvasElement.prototype.getContext;
HTMLCanvasElement.prototype.getContext=function(kind,...args){
 const gl=original.call(this,kind,...args);
 if(gl && (kind==='webgl'||kind==='webgl2') && !window.__glContexts.includes(gl))window.__glContexts.push(gl);
 return gl;
};
for(const type of ['WebGLRenderingContext','WebGL2RenderingContext']){
 const cls=window[type];if(!cls)continue;
 for(const name of ['drawArrays','drawElements']){
  const previous=cls.prototype[name];
  cls.prototype[name]=function(mode,...args){
   window.__glCalls.push({canvas:this.canvas.id,name,mode,count:args[name==='drawArrays'?1:0]});
   if(window.__glCalls.length>1000)window.__glCalls.shift();
   return previous.call(this,mode,...args);
  };
 }
}
})();"""


def snapshot(page):
    return page.evaluate("window.viewerQA.getSnapshot()")


def set_frame(page, index):
    page.evaluate("i=>window.viewerQA.setFrame(i)", index)
    page.wait_for_timeout(40)
    return snapshot(page)


def verify_snapshot(state, metadata, mode):
    expected_n = 50000 if mode == "points" else 2000
    assert state["ready"] and state["mode"] == mode
    assert state["selectedCount"] == expected_n
    frame = state["frameIndex"]
    assert abs(state["time_us"] - metadata["times_s"][frame] * 1e6) < 1e-8
    for case in ("A", "P"):
        records, coverage = state["cases"][case], state["coverage"][case]
        assert records["drawnPointCount"] == coverage["pointCount"] == expected_n
        assert coverage["uniqueIDs"] == expected_n
        assert sum(coverage["counts"].values()) == expected_n
        if mode == "points":
            actual = [coverage["counts"][name] for name in ("active", "stuck", "escaped")]
            assert actual == metadata["cases"][case]["counts_active_stuck_escaped"][frame]
            assert records["particleTrackLineVertices"] == records["trackSegments"] == 0
    if mode == "tracks":
        assert state["sampleIds"] == metadata["sample_ids"]


def inspect_page(browser, metadata, filename, mode):
    page = browser.new_page(viewport={"width": 1800, "height": 1080}, device_scale_factor=1)
    page.add_init_script(INSTRUMENT)
    errors, console_errors, network = [], [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
    page.on("request", lambda request: network.append(request.url) if request.url.startswith(("http://", "https://")) else None)
    page.route(re.compile(r"^https?://"), lambda route: route.abort())
    started = time.perf_counter()
    page.goto((ROOT / filename).as_uri(), wait_until="load", timeout=120000)
    page.wait_for_function("window.viewerQA !== undefined", timeout=120000)
    ready = page.evaluate("({ready:window.viewerQA.ready,error:window.viewerQA.error})")
    assert ready["ready"], ready
    initial = snapshot(page)
    verify_snapshot(initial, metadata, mode)
    load_s = time.perf_counter() - started
    page.locator("#play").click()
    page.wait_for_timeout(400)
    continued = snapshot(page)
    assert continued["playing"] and continued["frameIndex"] > initial["frameIndex"]
    assert continued["time_us"] >= initial["time_us"]
    verify_snapshot(continued, metadata, mode)
    page.locator("#play").click()
    set_frame(page, initial["frameIndex"])
    point_ids = page.evaluate("window.viewerQA.checkPointIDs()")
    assert all(row["count"] == row["unique"] == initial["selectedCount"] for row in point_ids.values())
    assert all(row["min"] == 0 and row["max"] == initial["selectedCount"] - 1 for row in point_ids.values())
    renderers = page.evaluate("window.viewerQA.rendererInfo()")
    snapshots = {"initial": initial, "first_play_continues_from_initial": continued}
    screenshots = []

    def capture(name):
        path = OUTPUT / f"{mode}_{name}.png"
        page.screenshot(path=str(path), full_page=True)
        screenshots.append(path.name)

    target = 10 if mode == "points" else 25
    page.evaluate("window.__glCalls=[]")
    state = set_frame(page, target)
    verify_snapshot(state, metadata, mode)
    snapshots["detail"] = state
    calls = page.evaluate("window.__glCalls")
    for case in ("A", "P"):
        assert any(call["canvas"] == f"canvas{case}" and call["mode"] == 0 and call["count"] == initial["selectedCount"] for call in calls)
    capture("3d_detail")

    page.locator("#previous").click()
    assert snapshot(page)["frameIndex"] == target - 1
    page.locator("#next").click()
    assert snapshot(page)["frameIndex"] == target
    page.locator("#timeline").evaluate("el=>{el.value=31;el.dispatchEvent(new Event('input',{bubbles:true}));}")
    assert snapshot(page)["frameIndex"] == 31
    set_frame(page, target)

    for projection in ("xy", "xz", "yz", "3d"):
        page.locator(f'[data-projection="{projection}"]').click()
        assert snapshot(page)["projection"] == projection
        if projection == "xy":
            capture("xy_detail")
    camera_before = snapshot(page)["camera"]
    box = page.locator("#canvasA").bounding_box()
    center = (box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    page.mouse.move(*center)
    page.mouse.down()
    page.mouse.move(center[0] + 100, center[1] + 35, steps=8)
    page.mouse.up()
    camera_rotated = snapshot(page)["camera"]
    assert camera_rotated != camera_before
    page.mouse.wheel(0, -250)
    camera_zoomed = snapshot(page)["camera"]
    assert camera_zoomed != camera_rotated
    page.keyboard.down("Shift")
    page.mouse.down()
    page.mouse.move(center[0] + 125, center[1] + 65, steps=4)
    page.mouse.up()
    page.keyboard.up("Shift")
    assert snapshot(page)["camera"] != camera_zoomed
    for button in ("sourceZoom", "waferZoom", "overview"):
        page.locator(f"#{button}").click()
        verify_snapshot(snapshot(page), metadata, mode)
    page.locator("#geometry").uncheck()
    assert all(not value["geometryVisible"] and value["geometryVertices"] == 0 for value in snapshot(page)["cases"].values())
    page.locator("#geometry").check()
    assert all(value["geometryVisible"] and value["geometryVertices"] > 0 for value in snapshot(page)["cases"].values())

    page.locator("#speed").select_option("1000")
    set_frame(page, 0)
    page.locator("#play").click()
    page.wait_for_timeout(700)
    playing = snapshot(page)
    assert playing["playing"] and playing["frameIndex"] > 0
    page.locator("#play").click()
    assert not snapshot(page)["playing"]
    paused = snapshot(page)["frameIndex"]
    page.wait_for_timeout(150)
    assert snapshot(page)["frameIndex"] == paused
    snapshots["playback_advanced"] = playing

    extra = {}
    if mode == "tracks":
        set_frame(page, 25)
        segment_counts = {}
        for trail in ("50", "100", "250", "all"):
            page.locator("#trail").select_option(trail)
            segment_counts[trail] = {case: value["trackSegments"] for case, value in snapshot(page)["cases"].items()}
        for case in ("A", "P"):
            assert segment_counts["50"][case] <= segment_counts["100"][case] <= segment_counts["250"][case] <= segment_counts["all"][case]
        page.locator("#fullTracks").click()
        page.locator("#focusId").select_option("0")
        full_tracks = snapshot(page)
        assert all(value["focusSegments"] > 0 for value in full_tracks["cases"].values())
        capture("full_2000_tracks")
        page.locator("#focusId").select_option("-1")
        assert all(value["focusSegments"] == 0 for value in snapshot(page)["cases"].values())
        page.locator("#trackOpacity").evaluate("el=>{el.value=.2;el.dispatchEvent(new Event('input',{bubbles:true}));}")
        verify_snapshot(snapshot(page), metadata, mode)
        extra = {"trail_segment_counts": segment_counts, "full_tracks": full_tracks}

    page.locator("#horizon").select_option("30000")
    final = set_frame(page, 120)
    verify_snapshot(final, metadata, mode)
    for case, coverage in final["coverage"].items():
        expected = metadata["cases"][case]["counts_active_stuck_escaped"][-1] if mode == "points" else metadata["cases"][case]["sample_final_counts"]
        assert [coverage["counts"][name] for name in ("active", "stuck", "escaped")] == expected
    snapshots["final_30ms"] = final
    capture("final_30ms")
    page.locator("#horizon").select_option("2000")
    assert snapshot(page)["time_us"] <= 2000

    timings = []
    for frame in (0, 5, 10, 25, 50, 65, 120):
        timings.append(page.evaluate("i=>{const t=performance.now();window.viewerQA.setFrame(i);return performance.now()-t;}", frame))
    set_frame(page, target)
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(150)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    capture("mobile_detail")
    gl_errors = page.evaluate("window.__glContexts.map(gl=>({canvas:gl.canvas.id,error:gl.getError(),lost:gl.isContextLost()}))")
    assert all(row["error"] == 0 and not row["lost"] for row in gl_errors), gl_errors
    assert not errors and not console_errors and not network, (errors, console_errors, network)
    record = {"file": filename, "sha256": hashlib.sha256((ROOT / filename).read_bytes()).hexdigest(),
              "mode": mode, "ordinary_file_url": True, "load_seconds": load_s,
              "draw_row_indices": point_ids, "draw_row_meaning": "zero-based local canonical rows; actual selected stable IDs are independently checked via sampleIds/metadata", "renderers": renderers, "snapshots": snapshots,
              "actual_gl_calls_at_detail": calls, "gl_error_check": gl_errors,
              "interaction_checks": ["first_play_from_initial_display", "previous/next", "timeline_input", "3d_xy_xz_yz", "drag_rotate", "wheel_zoom", "shift_pan", "source_wafer_overview_presets", "geometry_toggle", "play_pause", "full30ms_seek", "responsive390px"] + (["trail_window", "full2000_history", "focus_particle", "track_opacity"] if mode == "tracks" else []),
              "set_frame_cpu_ms": {"samples": timings, "median": statistics.median(timings), "maximum": max(timings), "meaning": "Browser JS dispatch + renderer submission under QA instrumentation; not isolated GPU completion or scientific solver benchmark"},
              "screenshots": screenshots, "page_errors": errors, "console_errors": console_errors,
              "attempted_external_requests": network, **extra}
    page.close()
    return record


def main():
    metadata = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
    output = {"scope": "Independent actual offline Chrome UI/render inspection of generated saved-result figures", "playwright": version("playwright"), "flags": ["--enable-unsafe-swiftshader"], "allow_file_access_bypass": False, "checks": []}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(CHROME), headless=True, args=output["flags"])
        output["chrome_version"] = browser.version
        for filename, mode in (("all_particles_animation.html", "points"), ("trajectories_2000.html", "tracks")):
            record = inspect_page(browser, metadata, filename, mode)
            output["checks"].append(record)
            (OUTPUT / "browser_qa.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"mode": mode, "load_s": record["load_seconds"], "renderers": record["renderers"], "screenshots": record["screenshots"]}, ensure_ascii=True), flush=True)
        browser.close()
    output["status"] = "passed"
    (OUTPUT / "browser_qa.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("All actual browser UI/coverage checks passed.", flush=True)


if __name__ == "__main__":
    main()
