"""Check the page in the app's own window (WebView2, so Windows only), as the browser tests cannot. The window stays hidden,
muted and without the focus, so the PC can be in use meanwhile. Keys are real key events, sent through the window's
debugging port; a key pressed by hand passes through Windows first, which this does not show.

    python tools/window_check.py                      every tab opens, and F1 shows its part of the guide
    python tools/window_check.py "js:tab('pattern')" key:F7 "wait:LV.playing" picture:out.png

Steps run in order: js:CODE prints the code's value, key:KEY presses it (Playwright's names: F1, Control+Enter),
wait:CODE waits until it is true, picture:FILE saves what the window shows. The song is a small temporary one with two
channels (js:openSong('PATH') opens another: give it a copy), and so is the app's user folder.

Exit 0 when all went well, 1 when a step failed or the page reported an error, 2 for a wrong argument."""
import argparse
import logging
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GUIDE_TOP = """(()=>{const t=$('guide-text'),y=t.getBoundingClientRect().top;
    return [...t.querySelectorAll('b')].find(b=>b.getBoundingClientRect().bottom>y+2).textContent})()"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tour(page, wait):
    """F1 on every tab and the start screen; True when each showed its part of the guide."""
    good = True
    for tab, part in page.evaluate("Object.entries(GUIDE_AT)"):
        page.evaluate("t => { toggle('start', t === 'start'); if (t !== 'start') tab(t); document.activeElement.blur() }", tab)
        page.keyboard.press("F1")
        wait("$('guide').open && $('guide-parts').length > 1")
        shown = page.evaluate(GUIDE_TOP)
        good = good and shown == part
        print("ok  " if shown == part else "BAD ", f"{tab}: {shown}")
        page.keyboard.press("Escape")
        wait("!$('guide').open")
    return good


def run(steps, port, timeout):
    """The steps (or the tour) in the window behind the debugging port; True when all went well."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        for last in [False] * 60 + [True]:  # WebView2 starts, and a moment later opens the page
            try:
                browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                page = next(pg for c in browser.contexts for pg in c.pages if "127.0.0.1" in pg.url)
                break
            except Exception:
                if last:
                    raise
                time.sleep(0.5)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        def wait(code):  # by the clock: a hidden page may draw no frames
            page.wait_for_function(code, polling=50, timeout=timeout * 1000)
        wait("typeof S !== 'undefined' && S?.song?.facts && !$('song-loading').open")  # the page opens the song
        good = True if steps else tour(page, wait)
        for kind, arg in steps:
            if kind == "js":
                print(f"js:{arg} = {page.evaluate(arg)!r}")
            elif kind == "key":
                page.keyboard.press(arg)
            elif kind == "wait":
                wait(arg)
            else:
                page.screenshot(path=arg, timeout=timeout * 1000)
                print("picture:", Path(arg).resolve())
        for e in errors:
            print("page error:", e)
        return good and not errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", metavar="STEP", help="js:CODE, key:KEY, wait:CODE or picture:FILE (none: F1 on every tab)")
    ap.add_argument("--timeout", type=float, default=30, help="seconds a wait: step may take (default 30)")
    a = ap.parse_args()
    steps = [re.fullmatch(r"(js|key|wait|picture):(.+)", s, re.S) for s in a.steps]
    for text, step in zip(a.steps, steps):
        if not step:
            ap.error(f"not a step: {text!r} (js:CODE, key:KEY, wait:CODE or picture:FILE)")
    if sys.platform != "win32":
        ap.error("the app's own window needs Windows")

    tmp, good = Path(tempfile.mkdtemp(prefix="vt-window-check-")), []
    os.environ["APPDATA"] = str(tmp / "user")  # before the app's modules read it
    os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = "--mute-audio"
    import webview
    from tests.test_gui import RATE, SONG, sine
    from vulturetracker import gui, server
    from vulturetracker.wavload import write_wav
    if gui.no_webview2():
        ap.error("this PC lacks Microsoft's WebView2 runtime")

    def drive():
        try:
            good.append(run([s.groups() for s in steps], port, a.timeout))
        except Exception as e:
            print("FAILED:", type(e).__name__, str(e).split("\nCall log")[0])
        finally:
            server.Handler.window.destroy()

    try:
        (tmp / "user").mkdir()
        write_wav(tmp / "a.wav", RATE, [sine(440)])
        write_wav(tmp / "b.wav", RATE, [sine(880)])
        (tmp / "song.yaml").write_bytes(SONG.encode("utf-8"))
        port = webview.settings["REMOTE_DEBUGGING_PORT"] = free_port()
        create = webview.create_window
        webview.create_window = lambda *args, **kw: create(*args, **{**kw, "hidden": True, "focus": False})
        threading.Thread(target=drive, daemon=True).start()
        gui.serve(tmp / "song.yaml", port=free_port())  # until the window is destroyed
    finally:
        if server.Handler.state:
            server.Handler.state.close()
        logging.shutdown()
        for _ in range(40):  # WebView2's processes let go of their files a moment after the window
            shutil.rmtree(tmp, ignore_errors=True)
            if not tmp.exists():
                break
            time.sleep(0.25)
    print("passed" if good == [True] else "failed")
    return 0 if good == [True] else 1


if __name__ == "__main__":
    sys.exit(main())
