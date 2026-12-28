"""The page (vulturetracker/gui.html): values from the song that reach the markup stay text. The static check runs
everywhere; the browser check drives the page in Playwright's Chromium (pip install playwright; VT_CHROMIUM names a
browser to use instead of Playwright's own) and is skipped without one."""
import contextlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from vulturetracker import gui, server
from vulturetracker.library import read_audio
from vulturetracker.wavload import write_wav

from tests import page_fixture
from tests.test_gui import RATE, SONG_BLOCK, SONG_INS, sine

PlaywrightError = page_fixture.PlaywrightError
sync_playwright = page_fixture.sync_playwright

HTML = gui.HTML.read_text(encoding="utf-8")


class TestPage(unittest.TestCase):
    def test_agent_provider_setup_and_model_discovery(self):
        if sync_playwright is None:
            self.skipTest("playwright not installed")
        from vulturetracker import agent
        from tests.test_agent import AgentTests
        fixture = AgentTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        self.addCleanup(fixture.doCleanups)
        st = fixture.state()
        port = fixture._fake([{"data": [{"id": "local-tool-model"}]}])
        with mock.patch.object(server.Handler, "state", st):
            srv = server._Server(("127.0.0.1", 0), server.Handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with page_fixture.browser_context() as context:
                    page = context.new_page()
                    errors = []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{srv.server_address[1]}/?token={srv.token}")
                    page.wait_for_function("typeof S !== 'undefined' && S && S.song && S.chat")
                    page.evaluate("document.body.classList.add('agent-on');AG.view='set';renderAgent()")
                    self.assertEqual(page.locator("#ag-provider option").count(), 7)
                    page.select_option("#ag-provider", "gemini")
                    self.assertEqual(page.input_value("#ag-model"), "gemini-3.8-flash")
                    self.assertTrue(page.is_disabled("#ag-base"))
                    self.assertFalse(page.is_visible("#ag-find"))
                    page.fill("#ag-key", "fixture-key")
                    page.evaluate("document.activeElement.blur();renderAgent()")
                    self.assertEqual(page.input_value("#ag-key"), "fixture-key")
                    self.assertEqual(page.input_value("#ag-provider"), "gemini")
                    page.evaluate("agSave()")
                    self.assertEqual(agent.load_settings()["provider"], "gemini")
                    page.click("#ag-v-set")
                    page.select_option("#ag-provider", "lmstudio")
                    self.assertEqual(page.input_value("#ag-base"), "http://localhost:1234/v1")
                    self.assertEqual(page.input_value("#ag-key"), "")
                    page.select_option("#ag-provider", "ollama")
                    self.assertEqual(page.input_value("#ag-base"), "http://localhost:11434/v1")
                    page.fill("#ag-base", f"http://127.0.0.1:{port}/v1")
                    page.click("#ag-find")
                    page.wait_for_function("document.getElementById('ag-model-status').textContent.startsWith('Connected')")
                    self.assertEqual(page.input_value("#ag-model"), "local-tool-model")
                    self.assertTrue(page.is_visible("#ag-model-pick"))
                    page.evaluate("renderAgent()")
                    self.assertEqual(page.input_value("#ag-provider"), "ollama")
                    page.evaluate("agSave()")
                    self.assertEqual(agent.load_settings()["model"], "local-tool-model")
                    self.assertFalse(agent.public_settings()["has_key"])
                    # A real Gemini reply: bold text spans an inline code fragment. Code must stay literal,
                    # and model-authored HTML must remain inert while the surrounding emphasis renders.
                    rendered = page.evaluate("""text=>{
                      AG.view='chat';S.chat.messages=[{role:'agent',text}];renderAgent();
                      const tx=document.querySelector('.agm.agent .tx');
                      return {bold:[...tx.querySelectorAll('b')].map(x=>x.textContent),
                        code:[...tx.querySelectorAll('code')].map(x=>x.textContent),
                        italic:[...tx.querySelectorAll('i')].map(x=>x.textContent),
                        images:tx.querySelectorAll('img').length,text:tx.textContent};
                    }""", "1. **Initial read (`p2`, row 1)**: `**literal**`\n__Also bold__ and *italic*.\n<img src=x onerror=alert(1)>")
                    self.assertEqual(rendered["bold"], ["Initial read (p2, row 1)", "Also bold"])
                    self.assertEqual(rendered["code"], ["p2", "**literal**"])
                    self.assertEqual(rendered["italic"], ["italic"])
                    self.assertEqual(rendered["images"], 0)
                    self.assertIn("<img src=x onerror=alert(1)>", rendered["text"])
                    # Real controls against the HTTP handler; model replies are local test doubles.
                    with mock.patch.object(gui, 'CHAT', agent.Chat()) as chat:
                        chat.provider=('ollama',f'http://127.0.0.1:{port}/v1','local-tool-model')
                        chat.history=[{'role':'system','content':agent.SYSTEM},
                                      {'role':'user','content':'Keep the drums. '*300}]
                        chat.display=[{'role':'you','text':'Keep the drums.'}]
                        page.wait_for_function('S.chat.can_compact && !S.chat.busy')
                        self.assertIn('Context ~',page.inner_text('#ag-tokens'))
                        reply={'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':'Keep the approved drums.'}}]}
                        with mock.patch.object(agent,'compatible_request',return_value=reply):
                            page.click('#ag-compact')
                            page.wait_for_function("S.chat.messages.some(m=>m.text.startsWith('Context compacted.')) && !S.chat.busy")
                            self.assertNotIn("Keep the approved drums.", page.inner_text("#ag-msgs"))
                        started,release=threading.Event(),threading.Event()
                        def delayed(*args):
                            started.set();release.wait(5)
                            return reply
                        try:
                            with mock.patch.object(agent,'compatible_request',side_effect=delayed):
                                page.fill('#ag-in','Work on channel 9')
                                page.click('#ag-send')
                                page.wait_for_function('S.chat.busy')
                                self.assertTrue(started.wait(2))
                                self.assertTrue(page.is_disabled('#ag-compact'))
                                self.assertTrue(page.is_disabled('#ag-send'))
                                page.fill('#ag-in','Preserve this draft')
                                page.press('#ag-in','Enter')
                                self.assertEqual(page.input_value('#ag-in'),'Preserve this draft')
                                page.click('#ag-stop')
                                page.wait_for_function("!S.chat.busy && S.chat.messages.some(m=>m.text.startsWith('Stopped.'))")
                                self.assertTrue(page.is_disabled('#ag-stop'))
                                self.assertFalse(page.is_disabled('#ag-send'))
                                self.assertEqual(page.input_value('#ag-in'),'Preserve this draft')
                        finally:
                            release.set()
                        if os.environ.get('VT_AGENT_SCREENSHOT'):
                            page.screenshot(path=os.environ['VT_AGENT_SCREENSHOT'])
                self.assertEqual(errors, [])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_values_in_inline_handlers_go_through_attr(self):
        # a value inside an inline handler (onclick="typeIn(this,...,"<value>")") is HTML first and JavaScript second:
        # `&quot;` in a song title decodes to a quote that ends the JavaScript string. attr() escapes the & as well.
        self.assertIn("const attr=x=>esc(JSON.stringify(x)).replace(/'/g,'&#39;')", HTML)
        self.assertNotIn(".replace(/\"/g,'&quot;')", HTML)
        self.assertEqual(len(re.findall(r"\.replace\(/'/g,'&#39;'\)", HTML)), 1)  # attr's own

    def test_a_name_with_an_entity_in_it_stays_text(self):
        if sync_playwright is None:
            self.skipTest("playwright not installed")
        title, chan = "x&quot;);alert(7);//", "c&quot;);alert(8);//"  # legal: 19 ASCII characters each
        text = SONG_BLOCK.replace("title: T", f"title: '{title}'").replace("- {name: A}", f"- {{name: '{chan}'}}")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_wav(d / "a.wav", RATE, [sine(440)], root_note=69)
            write_wav(d / "b.wav", RATE, [sine(880)])
            (d / "song.yaml").write_bytes(text.encode("utf-8"))
            st = server.Handler.state = gui.State(d / "song.yaml")
            self.assertIsNone(st.error)
            srv = server._Server(("127.0.0.1", 0), server.Handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            dialogs = []
            try:
                with page_fixture.browser_context() as context:
                    page = context.new_page()
                    page.on("dialog", lambda dlg: (dialogs.append(dlg.message), dlg.dismiss()))
                    page.goto(f"http://127.0.0.1:{srv.server_address[1]}/?token={srv.token}")
                    page.wait_for_function("typeof S !== 'undefined' && S && S.song && S.song.facts")
                    page.evaluate("tab('song')")
                    page.click("#song-mod .tv >> nth=0")   # the title, click to type
                    typed_title = page.input_value(".typein")
                    page.keyboard.press("Escape")
                    page.click("#song-ch .nm.tv >> nth=0")  # the channel name
                    typed_chan = page.input_value(".typein")
                    page.keyboard.press("Escape")
                self.assertEqual((dialogs, typed_title, typed_chan), ([], title, chan))
            finally:
                srv.shutdown()
                srv.server_close()
                server.Handler.state = None
                for _ in range(400):  # the state's worker renders on its own thread: let it finish before the dir goes
                    if not (st.jobs.qsize() or any(r["status"] in ("queued", "rendering") for r in st.renders.values())):
                        break
                    time.sleep(0.05)
                st.close()

    def test_pattern_editing_in_the_page(self):
        # T3: the page's editing code in the browser: a note entered at the cursor from the piano keys, a channel
        # selected and transposed, copy and paste, humanize, an echo, undo; every change lands in the song file. And a notice the server
        # gives (a meta file it could not read) is shown once
        if sync_playwright is None:
            self.skipTest("playwright not installed")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_wav(d / "a.wav", RATE, [sine(440)], root_note=69)
            write_wav(d / "b.wav", RATE, [sine(880)])
            song = d / "song.yaml"
            song.write_bytes(SONG_BLOCK.encode("utf-8"))
            (d / "song.tryout.json").write_text("{", encoding="utf-8")
            st = server.Handler.state = gui.State(song)
            srv = server._Server(("127.0.0.1", 0), server.Handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            dialogs, text = [], lambda: song.read_bytes().decode("utf-8")  # noqa: E731
            try:
                with page_fixture.browser_context() as context:
                    page = context.new_page()
                    page.on("dialog", lambda dlg: (dialogs.append(dlg.message), dlg.dismiss()))
                    page.goto(f"http://127.0.0.1:{srv.server_address[1]}/?token={srv.token}")
                    page.wait_for_function("typeof S !== 'undefined' && S && S.song && S.song.facts")
                    page.evaluate("tab('pattern')")
                    page.wait_for_function("PAT.rows && PAT.rows.length === 4")
                    # PASTEKEY: Ctrl+V waits for the browser's paste event (or 300 ms) before it edits anything
                    settle = lambda: page.wait_for_function("EDQ.n === 0 && PAT.key && PAT.revision && !PASTEKEY")  # noqa: E731
                    page.evaluate("document.activeElement && document.activeElement.blur()")
                    page.keyboard.press("Control+Space")  # edit mode
                    page.evaluate("$('lv-oct').value = 5; setCursor(0, 1, 0, 0)")
                    page.keyboard.press("x")       # D-5 on the piano keys, with INS 01
                    page.wait_for_function("!MIDI.pending")  # with CHORD (the default) a key goes in 60 ms later, as MIDI does
                    settle()
                    self.assertIn("      01: D-5 01 ... ... | ... .. ... ...\n", text())
                    page.keyboard.press("Control+l")           # the whole channel
                    page.keyboard.press("Control+q")           # a semitone up
                    settle()
                    self.assertIn("      00: C#5 01 ... ... | ... .. ... ...\n      01: D#5 01", text())
                    page.evaluate("SEL = null; setCursor(0, 0, 0, 0)")
                    page.keyboard.press("Control+c")
                    page.evaluate("setCursor(0, 3, 1, 0)")
                    page.keyboard.press("Control+v")
                    settle()
                    self.assertIn("      03: ... .. ... ... | C#5 01 ... ...\n", text())
                    page.evaluate("Math.random = () => 0; SEL = null; setCursor(0, 0, 0, 0); selHumanize()")  # the most down
                    settle()
                    self.assertIn("      00: C#5 01 v58 ... |", text())
                    # ECHO: the cursor's channel into a new channel on the right, one row later at half the volume
                    page.click('#pat-advanced summary')
                    page.evaluate("SEL = null; setCursor(0, 0, 0, 0)")
                    page.select_option("#echo-to", "new:48")
                    page.fill("#echo-rows", "1")
                    page.fill("#echo-lvl", "50")
                    page.click("#selbar >> text=ECHO")
                    settle()
                    self.assertIn("    - {name: A echo, pan: 48}\n", text())
                    self.assertIn("      01: D#5 01 ... ... | ... .. ... ... | C#5 01 v29 ...\n", text())
                    self.assertIn("echo of channel 1 into new channel 3: 2 cells", page.text_content("#sel-msg"))
                    for _ in range(5):
                        page.keyboard.press("Control+z")
                        settle()
                    self.assertEqual(len(dialogs), 1)
                    self.assertIn("song.tryout.json could not be read", dialogs[0])
                    with page.expect_event("dialog"):  # another song's notice shows even when it reads the same
                        page.evaluate("S.song.path = 'another song'; refresh()")
                self.assertEqual(text(), SONG_BLOCK)
            finally:
                srv.shutdown()
                srv.server_close()
                server.Handler.state = None
                for _ in range(400):
                    if not (st.jobs.qsize() or any(r["status"] in ("queued", "rendering") for r in st.renders.values())):
                        break
                    time.sleep(0.05)
                st.close()

    def test_samples_tab_reports_and_resets_its_view(self):
        # SLICE's report shows in the Samples tab (it used to land in the Pattern tab's line), MULTISAMPLE + PATTERN reach
        # the server, and an edit that changes the length (STRETCH) shows the whole new WAV instead of the old view
        if sync_playwright is None:
            self.skipTest("playwright not installed")
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_wav(d / "a.wav", RATE, [sine(440)], root_note=69)
            write_wav(d / "b.wav", RATE, [sine(880)])
            hits = np.zeros(int(0.9 * RATE))
            for k, t0 in enumerate((0.0, 0.3, 0.6)):
                i = np.arange(int(0.29 * RATE))
                hits[int(t0 * RATE):int(t0 * RATE) + len(i)] = 0.6 * np.sin(2 * np.pi * 220 * 2 ** (k * 4 / 12) * i / RATE) * np.exp(-i / 2000)
            write_wav(d / "hits.wav", RATE, [np.round(hits * 32767).astype(int).tolist()])
            (d / "song.yaml").write_bytes(SONG_INS.replace("  2: {file: b.wav, name: B tone}\n",
                                                           "  2: {file: b.wav, name: B tone}\n  3: {file: hits.wav, name: Hits}\n").encode())
            st = server.Handler.state = gui.State(d / "song.yaml")
            srv = server._Server(("127.0.0.1", 0), server.Handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            errors = []
            try:
                with page_fixture.browser_context(viewport={"width": 1400, "height": 900}) as context:
                    page = context.new_page()
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{srv.server_address[1]}/?token={srv.token}")
                    page.wait_for_function("typeof S !== 'undefined' && S && S.song && S.song.facts")
                    page.evaluate("tab('smp');SMP_SEL='3';renderSmp()")
                    page.wait_for_function("W.data && W.data.num === 3")
                    page.click("#t-smp span.btn:text-is('FIND')")
                    page.wait_for_function("W.slices && W.slices.points.length === 3")
                    page.select_option("#slc-as", "multi")
                    page.check("#slc-pat")
                    page.click("#t-smp span.btn:text-is('SLICE → SLOTS')")
                    page.wait_for_function("SMP_MSG.includes('pattern')", timeout=15000)
                    page.wait_for_function("!EDQ.n && !$('smp-msg').textContent.includes('writing')")  # the refresh re-renders it
                    self.assertIn("plays each over the keys nearest its note (A-4, C#5, F-5)", page.inner_text("#smp-msg"))
                    self.assertEqual(page.inner_text("#sel-msg"), "")
                    self.assertIn("hits_slices", [pt.name for pt in st.mod.patterns])
                    page.evaluate("SMP_SEL='4';renderSmp()")
                    page.wait_for_function("W.data && W.data.num === 4")
                    frames = page.evaluate("W.data.frames")
                    page.evaluate("smpView(100, 2000)")
                    page.fill("#fx-stretch", "200")
                    page.click("#t-smp span.btn:text-is('STRETCH')")
                    page.wait_for_function(f"W.data && W.data.frames === {2 * frames} && W.a === 0 && W.b === {2 * frames}",
                                           timeout=20000)
                    page.fill("#fx-gpitch", "12")  # GRANULAR: a new WAV of the same length, the slot pointed at it
                    page.click("#t-smp span.btn:text-is('GRANULAR')")
                    page.wait_for_function("!EDQ.n && String(S.song?.sample_entries?.['4']?.file || '').includes('granular')", timeout=20000)
                    self.assertIn("granular", str(st.song["samples"][4].get("file")))
                    page.wait_for_function(f"!EDQ.n && W.data && W.data.frames === {2 * frames}", timeout=20000)
                self.assertEqual(errors, [])
            finally:
                srv.shutdown()
                srv.server_close()
                server.Handler.state = None
                st.close()
                for _ in range(400):
                    if not any(r["status"] in ("queued", "rendering") for r in st.renders.values()):
                        break
                    time.sleep(0.05)

    def test_faust_tab_renders_in_the_page(self):
        # the FAUST tab compiles the example in the page (faustwasm), shows its sliders, renders a note, uploads it as a
        # new slot with the note as its base note; a compile error is shown and the next compile works
        from vulturetracker import faust
        if sync_playwright is None or not faust.have():
            self.skipTest("needs playwright and faustwasm")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_wav(d / "a.wav", RATE, [sine(440)])
            write_wav(d / "b.wav", RATE, [sine(880)])
            (d / "song.yaml").write_bytes(SONG_INS.encode())
            st = server.Handler.state = gui.State(d / "song.yaml")
            srv = server._Server(("127.0.0.1", 0), server.Handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            errors = []
            try:
                with page_fixture.browser_context(viewport={"width": 1400, "height": 900}) as context:
                    page = context.new_page()
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{srv.server_address[1]}/?token={srv.token}")
                    page.wait_for_function("typeof S !== 'undefined' && S && S.song && S.song.facts")
                    page.evaluate("localStorage.removeItem('faustcode'); tab('faust')")
                    page.wait_for_function("$('fa-code').value.length > 0")
                    page.click("#t-faust span.btn:text-is('COMPILE')")
                    page.wait_for_function("FA.ctrls.length === 6", timeout=30000)
                    self.assertEqual(page.locator("#fa-ctrls input").count(), 3)  # bend, cutoff, detune; freq, gate, gain set by the note
                    page.fill("#fa-note", "A-4")
                    page.fill("#fa-name", "saw")
                    page.click("#t-faust span.btn:text-is('→ NEW SLOT')")
                    page.wait_for_function("$('fa-msg').textContent.includes('new slot')", timeout=30000)
                    self.assertEqual(st.song["samples"][3], {"file": "faust-saw.wav", "name": "faust-saw", "stereo": True,
                                                             "base_note": "A-4"})
                    page.fill("#fa-note", "C-5 E-5 G-5")  # a chord: a voice per note, its first note the root
                    page.fill("#fa-name", "triad")
                    page.evaluate("$('fa-msg').textContent = ''")
                    page.click("#t-faust span.btn:text-is('→ NEW SLOT')")
                    page.wait_for_function("$('fa-msg').textContent.includes('new slot')", timeout=30000)
                    self.assertIn("file: faust-triad.wav", (d / "song.yaml").read_text())
                    self.assertEqual(st.song["samples"][4], {"file": "faust-triad.wav", "name": "faust-triad", "stereo": True})
                    x, rate, info = read_audio(d / "faust-triad.wav")
                    self.assertEqual((info["root"], len(x)), (60, round(1.5 * rate)))  # HOLD 1 + TAIL 0.5
                    seg = x[int(0.1 * rate): int(0.9 * rate)]
                    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
                    hz = np.fft.rfftfreq(len(seg), 1 / rate)
                    at = [spec[np.abs(hz - f) < 3].max() for f in (261.63, 329.63, 392.0)]  # E and G are no harmonics of C
                    self.assertGreater(min(at), max(at) / 4, at)
                    page.fill("#fa-code", "process = foo;")
                    page.click("#t-faust span.btn:text-is('COMPILE')")
                    page.wait_for_function("$('fa-err').textContent.includes('undefined symbol')")
                    page.click("#t-faust span.btn:text-is('EXAMPLE')")
                    page.wait_for_function("$('fa-err').textContent === '' && FA.ctrls.length === 6")
                self.assertEqual(errors, [])
            finally:
                srv.shutdown()
                srv.server_close()
                server.Handler.state = None
                st.close()
                for _ in range(400):
                    if not any(r["status"] == "rendering" for r in st.renders.values()):
                        break
                    time.sleep(0.05)

    def test_faust_live_keys_and_midi(self):
        # the FAUST tab's live node: built by COMPILE, the piano keys play voices at their pitch until let go, a slider
        # reaches the sounding node, MIDI notes and the pitch wheel play it only while the tab is open, ■ silences it at
        # once, leaving the tab lets go, COMPILE while a note sounds swaps the node; levels read from an AnalyserNode
        from vulturetracker import faust
        if sync_playwright is None or not faust.have():
            self.skipTest("needs playwright and faustwasm")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_wav(d / "a.wav", RATE, [sine(440)])
            write_wav(d / "b.wav", RATE, [sine(880)])
            (d / "song.yaml").write_bytes(SONG_INS.encode())
            st = server.Handler.state = gui.State(d / "song.yaml")
            srv = server._Server(("127.0.0.1", 0), server.Handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            errors = []
            level = "(()=>{const a=FA.an,x=new Float32Array(a.fftSize);a.getFloatTimeDomainData(x);let m=0;for(const v of x)m=Math.max(m,Math.abs(v));return m})()"
            try:
                with page_fixture.browser_context(viewport={"width": 1400, "height": 900}) as context:
                    page = context.new_page()
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{srv.server_address[1]}/?token={srv.token}")
                    page.wait_for_function("typeof S !== 'undefined' && S && S.song && S.song.facts")
                    page.evaluate("localStorage.removeItem('faustcode'); tab('faust')")
                    page.wait_for_function("$('fa-code').value.length > 0")
                    page.click("#t-faust span.btn:text-is('COMPILE')")
                    page.wait_for_function("FA.node && FA.nodeCode === $('fa-code').value", timeout=30000)
                    page.evaluate("FA.an = PK.ctx.createAnalyser(); FA.node.connect(FA.an); document.activeElement.blur()")
                    self.assertLess(page.evaluate(level), 1e-4)
                    for k in "zcb":  # C-5 E-5 G-5 at OCT 5: three voices
                        page.keyboard.down(k)
                    page.wait_for_function(f"Object.keys(FA.held).length === 3 && {level} > 0.05", timeout=5000)
                    self.assertEqual(sorted(h["note"] for h in page.evaluate("Object.values(FA.held)")), [60, 64, 67])
                    page.evaluate("faSet('cutoff', 500)")  # a slider while they sound: on every voice, no recompile
                    page.wait_for_function("Math.abs(FA.node.getParamValue('/vt/cutoff') - 500) < 1e-3")
                    for k in "zcb":
                        page.keyboard.up(k)
                    page.wait_for_function(f"Object.keys(FA.held).length === 0 && {level} < 1e-3", timeout=5000)

                    page.evaluate("MIDI.on = true; midiMsg([0x90, 64, 100])")  # fake MIDI: a note and the wheel
                    page.wait_for_function(f"FA.held.m64 && {level} > 0.02", timeout=5000)
                    page.evaluate("FA.node.setInputParamHandler((p, v) => { if (p.endsWith('/bend')) window.bend = v }); midiMsg([0xE0, 0x7f, 0x7f])")
                    page.wait_for_function("Math.abs(window.bend - 2) < 0.01")  # the processor's [midi:pitchwheel] control
                    page.evaluate("midiMsg([0x80, 64, 0]); midiMsg([0xE0, 0, 0x40])")
                    page.wait_for_function(f"!FA.held.m64 && {level} < 1e-3", timeout=5000)

                    page.keyboard.down("z")  # ■ silences at once
                    page.wait_for_function(f"{level} > 0.02", timeout=5000)
                    page.click("#t-faust span.btn:text-is('■')")
                    page.wait_for_function(f"{level} < 1e-4", timeout=500)
                    page.keyboard.up("z")

                    page.keyboard.down("x")  # leaving the tab lets go; MIDI then goes where it went before
                    page.wait_for_function(f"{level} > 0.02", timeout=5000)
                    page.evaluate("tab('pattern'); midiMsg([0x90, 60, 100])")
                    page.wait_for_function(f"{level} < 1e-3", timeout=5000)
                    self.assertEqual(page.evaluate("[Object.keys(FA.held).length, 'km60' in LV.held]"), [0, True])
                    page.keyboard.up("x")
                    page.evaluate("midiMsg([0x80, 60, 0]); tab('faust')")

                    page.keyboard.down("z")  # COMPILE while it sounds: a new node, the old one released and dropped
                    page.wait_for_function(f"{level} > 0.02", timeout=5000)
                    page.evaluate("window.oldNode = FA.node; $('fa-code').value = $('fa-code').value.replace('0.3, 0, 2', '0.5, 0, 2')")
                    page.click("#t-faust span.btn:text-is('COMPILE')")
                    page.wait_for_function("FA.node !== oldNode && FA.nodeCode === $('fa-code').value", timeout=30000)
                    page.wait_for_function(f"{level} < 1e-3", timeout=5000)  # the analyser hangs on the old node
                    page.keyboard.up("z")
                    page.evaluate("FA.node.connect(FA.an)")
                    page.keyboard.down("v")  # the next key plays the new node
                    page.wait_for_function(f"FA.held.kv && FA.held.kv.node === FA.node && {level} > 0.02", timeout=5000)
                    page.keyboard.up("v")
                    page.evaluate("tab('paint'); PT.amp.fill(0); PT.amp[30 * PT.cols + 5] = 1; document.activeElement.blur()")
                    page.keyboard.down("z")  # PAINT's keys keep their buffer, in the same context
                    page.keyboard.up("z")
                    page.wait_for_function("PK.buf && PK.root === 60 && PK.srcs.size === 1", timeout=30000)
                    self.assertEqual(page.evaluate("[$('pt-msg').textContent, Object.keys(FA.held).length]"), ["", 0])
                self.assertEqual(errors, [])
            finally:
                srv.shutdown()
                srv.server_close()
                server.Handler.state = None
                st.close()

    @contextlib.contextmanager
    def page_on(self, song_text):
        """(page, State, page errors) on a disposable song served on a free port; the server goes afterwards."""
        with page_fixture.open_page(song_text, clear_storage=(), check_errors=False) as (page, st, _d):
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            yield page, st, errors

    def test_faust_live_same_pitch_voices(self):
        # audit-100 A3: two keys on one pitch: the live node's key-off went by pitch and let the older voice go
        from vulturetracker import faust
        if not faust.have():
            self.skipTest("needs faustwasm")
        gate = 'process = button("gate") * hslider("gain", 1, 0, 1, 0.01) <: _, _;'
        level = "(()=>{const a=FA.an,x=new Float32Array(a.fftSize);a.getFloatTimeDomainData(x);let m=0;for(const v of x)m=Math.max(m,Math.abs(v));return m})()"
        with self.page_on(SONG_INS) as (page, st, errors):
            page.evaluate("code => { localStorage.removeItem('faustcode'); tab('faust'); $('fa-code').value = code; "
                          "$('lv-oct').value = 5; MIDI.on = true; MIDI.vel = true; faCompile() }", gate)
            page.wait_for_function("FA.node && FA.nodeCode === $('fa-code').value", timeout=30000)
            page.evaluate("FA.an = PK.ctx.createAnalyser(); FA.node.connect(FA.an); document.activeElement.blur(); $('fa-vel').value = 100")
            # A3: the piano's C-5 (velocity 100), then MIDI's C-5 (30) let go: the piano's voice sounds on, not MIDI's
            page.keyboard.down("z")
            page.evaluate("midiMsg([0x90, 60, 30])")
            page.wait_for_function(f"{level} > 0.95", timeout=5000)
            page.evaluate("midiMsg([0x80, 60, 0])")
            time.sleep(0.3)
            self.assertAlmostEqual(page.evaluate(level), 100 / 127, delta=0.01)
            page.keyboard.up("z")
            page.wait_for_function(f"{level} < 1e-4", timeout=5000)
            self.assertEqual(errors, [])

    def test_faust_live_controls_and_failed_code(self):
        # audit-100 A6, A7, A8 on the FAUST tab's live node
        from vulturetracker import faust
        if not faust.have():
            self.skipTest("needs faustwasm")
        midi = ('import("stdfaust.lib");\nbend = hslider("bend[midi:pitchwheel]", 0, -2, 2, 0.01);\n'
                'cutoff = hslider("cutoff[midi:ctrl 1]", 1800, 100, 8000, 1);\n'
                'process = os.osc(hslider("freq", 440, 20, 4000, 0.01) * ba.semi2ratio(bend)) * button("gate") '
                ': fi.lowpass(1, cutoff) <: _, _;')
        with self.page_on(SONG_INS) as (page, st, errors):
            page.evaluate("code => { localStorage.removeItem('faustcode'); tab('faust'); $('fa-code').value = code; "
                          "MIDI.on = true; faCompile() }", midi)
            page.wait_for_function("FA.node && FA.nodeCode === $('fa-code').value", timeout=30000)
            page.evaluate("window.P = {}; FA.node.setInputParamHandler((p, v) => { window.P[p] = v })")
            # A6: a CC the code maps moves the slider and what PREVIEW and the saves render, not only the live sound
            page.evaluate("midiMsg([0xB0, 1, 127])")
            page.wait_for_function("FA.vals.cutoff === 8000")
            self.assertEqual(page.evaluate("[...document.querySelectorAll('#fa-ctrls .vrow')].find(r => "
                                           "r.textContent.startsWith('cutoff')).querySelector('input').value"), "8000")
            # A7: the wheel let go on another tab: leaving the FAUST tab puts the bend back
            page.evaluate("midiMsg([0xE0, 0x7f, 0x7f])")
            page.wait_for_function("Math.abs(P['/vt/bend'] - 2) < 0.01")
            page.evaluate("tab('pattern'); midiMsg([0xE0, 0, 0x40]); tab('faust')")
            page.wait_for_function("P['/vt/bend'] === 0", timeout=2000)
            # A8: code that does not compile is compiled once, not again at every key or MIDI note
            page.evaluate("""$('fa-code').value = 'process = foo;'; window.NC = 0; const c = FA.m.compileFaust;
                             FA.m = {...FA.m, compileFaust: (...a) => { NC++; return c(...a) }}""")
            for n in (60, 62, 64):
                page.evaluate(f"midiMsg([0x90, {n}, 100]); midiMsg([0x80, {n}, 0])")
                page.wait_for_function("!FA.cjob && $('fa-msg').textContent.includes('undefined symbol : foo')", timeout=30000)
            self.assertEqual(page.evaluate("NC"), 1)
            page.click("#t-faust span.btn:text-is('COMPILE')")  # COMPILE compiles it again
            page.wait_for_function("NC === 2 && !FA.cjob", timeout=30000)
            self.assertEqual(errors, [])

    def test_piano_keys_by_position(self):
        # audit-100 L1: the piano keys go by the key's place (e.code), as OpenMPT's do: QWERTZ's bottom-left key ('y')
        # and AZERTY's ('w') are C like QWERTY's 'z'; Shift+2 ('@') is still the 2; an event without a code (the
        # harness's) goes by its character. On every tab that plays them, and in edit mode
        with self.page_on(SONG_INS) as (page, st, errors):
            down = "(key, code, shift) => document.dispatchEvent(new KeyboardEvent('keydown', {key, code, shiftKey: !!shift, bubbles: true, cancelable: true}))"
            page.evaluate("window.HIT = []; lvNoteOn = (k, ...a) => { HIT.push(k) }; pkPlay = k => { HIT.push(k) }; "
                          "lvNoteOff = k => { HIT.push('-' + k) }; $('lv-oct').value = 5")
            page.evaluate("tab('pattern')")
            for key, code in (("y", "KeyZ"), ("w", "KeyZ"), ("z", "")):
                page.evaluate(f"({down})('{key}', '{code}')")
            page.evaluate("document.dispatchEvent(new KeyboardEvent('keyup', {key: 'y', code: 'KeyZ', bubbles: true}))")
            for t in ("paint", "faust", "ins"):
                page.evaluate(f"tab('{t}'); INS_SEL = '1'")
                page.evaluate(f"({down})('y', 'KeyZ')")
                page.evaluate(f"({down})('@', 'Digit2', true)")
            self.assertEqual(page.evaluate("HIT"), ["z", "z", "z", "-z", "z", "2", "z", "2", "z", "2"])
            page.evaluate("tab('pattern'); setEdit(true); $('midi-chord').checked = false; CUR.o = PAT.order; CUR.row = 0; "
                          "CUR.ch = 0; CUR.col = 0; renderPat()")
            page.evaluate(f"({down})('y', 'KeyZ')")
            page.wait_for_function("!EDQ.n && PAT.rows[0][0].startsWith('C-5')")
            self.assertIn("C-5 01", st.song_path.read_text())  # the server took it
            self.assertEqual(errors, [])

    def test_note_cut_off_and_fade_keys_are_openmpts(self):
        # the owner's call 2026-10-01: OpenMPT's IT-style keys (DefaultKeyBindings.h), by the key's place: 1 cuts, the
        # key left of it is a note-off and with Shift a fade, as is the key above Enter; AZERTY's 1 key types '&'
        with self.page_on(SONG_INS) as (page, st, errors):
            page.evaluate("tab('pattern'); setEdit(true); $('midi-chord').checked = false; $('lv-step').value = 1; "
                          "CUR.o = PAT.order; CUR.row = 0; CUR.ch = 0; CUR.col = 0; renderPat()")
            down = "([key, code, shift]) => document.dispatchEvent(new KeyboardEvent('keydown', {key, code, shiftKey: shift, bubbles: true, cancelable: true}))"
            got = []
            for ev in (("1", "Digit1", False), ("`", "Backquote", False), ("~", "Backquote", True), ("\\", "Backslash", False),
                       ("&", "Digit1", False), ("`", "", False)):
                page.evaluate("CUR.row = 0; renderPat()")
                page.evaluate(down, list(ev))
                page.wait_for_function("!EDQ.n")
                got.append(page.evaluate("PAT.rows[0][0].slice(0, 3)"))
                self.assertIn(got[-1] + " ", st.song_path.read_text())  # the server took it
            self.assertEqual(got, ["^^^", "===", "~~~", "~~~", "^^^", "==="])
            self.assertEqual(errors, [])

    def test_page_modules_skip_without_playwright(self):
        # Every browser page module and mixed browser class must skip cleanly without Playwright installed.
        code = ("import pathlib, sys, unittest; sys.modules['playwright'] = sys.modules['playwright.sync_api'] = None; "
                "targets = [f'tests.{p.stem}' for p in sorted(pathlib.Path('tests').glob('test_*_page.py')) "
                "if p.stem != 'test_page'] + "
                "['tests.test_page.TestPage.test_agent_provider_setup_and_model_discovery', "
                "'tests.test_rehearsal_delivery.TestRehearsalDeliveryPage', "
                "'tests.test_real_interchange.TestRealInterchangePage', "
                "'tests.test_rehearsal_playback.TestRehearsalPage']; "
                "r = unittest.main(module=None, argv=['x', *targets], exit=False).result; "
                "print(len(r.errors), len(r.failures), len(r.skipped), r.testsRun)")
        out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent, capture_output=True,
                             text=True, timeout=180)
        errors, failures, skipped, run = map(int, out.stdout.split())
        self.assertEqual((errors, failures, skipped == run, run > 200), (0, 0, True, True), out.stderr[-1200:])

    @mock.patch.dict(os.environ, {"VT_FAKE_AUDIO": "1"})
    def test_record_tab_controls_hold_between_polls(self):
        # found on a real Scarlett: the tab polls ten times a second, and each poll rebuilt the takes table (a click on ▶
        # was lost between press and release) and put the open rate back into RATE (48000 could not be picked)
        if sync_playwright is None:
            self.skipTest("playwright not installed")
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_wav(d / "a.wav", RATE, [sine(440)], root_note=69)
            write_wav(d / "b.wav", RATE, [sine(880)])
            (d / "song.yaml").write_bytes(SONG_BLOCK.encode("utf-8"))
            st = server.Handler.state = gui.State(d / "song.yaml")
            srv = server._Server(("127.0.0.1", 0), server.Handler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with page_fixture.browser_context() as context:
                    page = context.new_page()
                    page.goto(f"http://127.0.0.1:{srv.server_address[1]}/?token={srv.token}")
                    page.wait_for_function("typeof S !== 'undefined' && S && S.song && S.song.facts")
                    page.evaluate("tab('rec')")
                    page.wait_for_function("REC.st && REC.st.devices && REC.st.devices.length")
                    page.click("#rec-open")
                    page.wait_for_function("REC.st.status.open && REC.st.status.rate === 44100")
                    t = np.arange(RATE) / RATE
                    st.save_take((0.5 * np.sin(2 * np.pi * 196 * t))[None], RATE, {"name": "pluck", "dest": "keep"})
                    page.wait_for_function("document.querySelector('#rec-takes .btn')")
                    play = page.query_selector("#rec-takes .btn")
                    time.sleep(0.5)  # five polls
                    self.assertTrue(play.evaluate("e => e.isConnected"))
                    page.select_option("#rec-rate", "48000")  # reopens at the new rate
                    page.wait_for_function("REC.st.status.open && REC.st.status.rate === 48000")
                    time.sleep(0.3)
                    self.assertEqual(page.input_value("#rec-rate"), "48000")
            finally:
                srv.shutdown()
                srv.server_close()
                if server.Handler.recorder:
                    server.Handler.recorder.close()
                server.Handler.state = server.Handler.recorder = server.Handler.rec_devices = None
                st.close()

    @page_fixture.skip_without_playwright
    def test_the_look_for_a_song_on_a_pc_that_is_off_can_be_left(self):
        """Windows looks for it for seconds. CANCEL and Esc give the app back at once, with its song; left alone, the look
        ends with the system's message."""
        share, answer, real = r"\\pc\music\song.yaml", threading.Event(), Path.stat
        self.addCleanup(answer.set)

        def look(path, *args, **kw):
            if str(path) != share:
                return real(path, *args, **kw)
            answer.wait(20)
            raise FileNotFoundError(53, "The network path was not found", share)
        with mock.patch.object(Path, "stat", look), page_fixture.open_page() as (page, st, d):
            dialogs = []
            page.on("dialog", lambda dlg: (dialogs.append(dlg.message), dlg.dismiss()))
            for leave in (lambda: page.click("#song-load-cancel"), lambda: page.keyboard.press("Escape")):
                page.evaluate("path => { openSong(path) }", share)  # not waited for
                page.wait_for_selector("#song-load-cancel", timeout=5000)
                leave()
                page.wait_for_function("!$('song-loading').open", timeout=5000)
                self.assertEqual(page.evaluate("fetch('/api/state').then(r => r.json()).then(j => j.song.path)"),
                                 str(st.song_path))
                page.wait_for_function("!OPEN.size && !BUSY.es", timeout=5000)  # nor does the page wait for it, with a bar
            self.assertIs(server.Handler.state, st)
            # a song that is there opens as before, and its window closing (told a frame later) does not leave the next look
            self.assertTrue(page.evaluate("async ([here, share]) => { const ok = await openSong(here); openSong(share); return ok }",
                                          [str(st.song_path), share]))
            self.assertIsNot(server.Handler.state, st)
            page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
            self.assertTrue(page.evaluate("$('song-loading').open"))
            self.assertEqual(dialogs, [])
            answer.set()
            page.wait_for_function("!$('song-loading').open", timeout=5000)
            self.assertEqual(len(dialogs), 1)
            self.assertIn("The network path was not found", dialogs[0])

    @page_fixture.skip_without_playwright
    def test_a_bar_for_every_wait(self):
        """A request still open after half a second shows a bar: what the app is doing, and how far that is, or how long it took
        the last time. It goes once the result is there. Quick requests, an open Windows dialog and the page's own questions
        show none, and those questions do not pile up while the app is busy."""
        from vulturetracker import agent
        go, edit, look = threading.Event(), gui.State.song_edit, gui.State.snapshot
        self.addCleanup(go.set)

        def slow(st, *args, **kw):
            go.wait(20)
            return edit(st, *args, **kw)

        def tool(st, args):
            server.progress(3, 8)
            go.wait(20)
            return {"ok": True}
        window = mock.Mock()
        window.create_file_dialog.side_effect = lambda *a, **k: go.wait(20) and None
        up, tempo = "$('busy').matches(':popover-open')", "songEdit([{op: 'module', key: 'tempo', value: %d}])"
        said = "[$('busy-what').textContent, $('busy').querySelector('.busy-time').textContent, $('busy').querySelector('progress').position]"
        with page_fixture.open_page(clear_storage=("took",)) as (page, st, _d):
            page.evaluate("window.UPS = 0; $('busy').addEventListener('toggle', e => { UPS += e.newState === 'open' })")
            with mock.patch.object(gui.State, "song_edit", lambda st, *a, **k: (time.sleep(0.2), edit(st, *a, **k))[1]):
                took = page.evaluate("async () => { const t = performance.now(); await %s; return performance.now() - t }" % (tempo % 99))
            if took < 500:  # on a slow machine even this edit may need the bar
                self.assertEqual(page.evaluate("UPS"), 0)
            page.evaluate("UPS = 0")
            with mock.patch.dict(sys.modules, {"webview": mock.Mock()}), mock.patch.object(server.Handler, "window", window):
                page.evaluate("() => { act('sf2presets', {browse: true}) }")
                page.wait_for_timeout(1500)
                window.create_file_dialog.assert_called_once()
                go.set()
                page.wait_for_function("!OPEN.size && !BUSY.es", timeout=5000)
            with mock.patch.object(gui.State, "snapshot", lambda st, *a, **k: (time.sleep(2.2), look(st, *a, **k))[1]):
                page.wait_for_function("[...OPEN].some(r => r.ticks > 18)", timeout=9000)  # late, but nobody asked for it
            self.assertEqual(page.evaluate("UPS"), 0)
            with mock.patch.object(gui.State, "song_edit", slow):
                for time_text, moves in ((r"\d+ s", True), (r"\d+ of about \d+ s", False)):
                    go.clear()
                    page.evaluate(f"() => {{ {tempo % 98} }}")  # not waited for
                    page.wait_for_function(f"{up} && $('busy').querySelector('.busy-time').textContent[0] > 0", timeout=5000)
                    what, shown, place = page.evaluate(said)
                    self.assertEqual(what, "song: module")
                    self.assertRegex(shown, f"^{time_text}$")
                    self.assertEqual(place < 0, moves, "a bar that only moves has no place")
                    # the result holds the page up when it is there, as drawing a long score does: the bar stays through that
                    page.evaluate("""() => { window.STAYED = null; const there = setInterval(() => {
                        if (OPEN.size || EDQ.n || stateRefreshing) return;
                        clearInterval(there);
                        setTimeout(() => { const t = performance.now(); while (performance.now() - t < 600);
                            setTimeout(() => { STAYED = $('busy').matches(':popover-open') }, 20) }, 120) }, 10) }""")
                    go.set()
                    page.wait_for_function("STAYED !== null", timeout=9000)
                    self.assertTrue(page.evaluate("STAYED"))
                    page.wait_for_function(f"!{up} && !EDQ.n && !BUSY.es", timeout=5000)
            page.evaluate("tab('pattern')")
            page.wait_for_function("PAT.rows && PAT.order === 0")
            go.clear()
            with mock.patch.dict(agent.TOOLS, {"measure": ("", {}, tool)}):  # nobody clicks: the page's own questions wait
                work = threading.Thread(target=agent.run, args=(st, "measure", {}), daemon=True)
                work.start()
                page.wait_for_function(up, timeout=8000)
                page.evaluate("[1, 2, 3].forEach(row => setTimeout(() => { CUR.row = row; agSyncSel() }, row * 500))")
                page.wait_for_timeout(2500)
                what, shown, place = page.evaluate(said)
                self.assertEqual((what, place), ("agent: measure", 3 / 8))
                self.assertRegex(shown, r"^3 of 8 · \d+ s$")
                self.assertLessEqual(page.evaluate("OPEN.size"), 3)  # the state, the page's own and the selection
                go.set()
                work.join(5)
            page.wait_for_function(f"!{up} && !BUSY.es", timeout=5000)

    @page_fixture.skip_without_playwright
    def test_the_page_opens_the_song_given_at_the_start(self):
        """The window is there first; its page opens the song the app was started with. One that is gone is said on the start
        screen."""
        self.addCleanup(setattr, server.Handler, "first_song", None)
        with page_fixture.open_page() as (page, st, d):
            said = []
            page.on("dialog", lambda dlg: (said.append(dlg.message), dlg.dismiss()))
            for song, done in ((d / "gone.yaml", "$('startmodal').classList.contains('on')"),
                               (d / "song.yaml", "S?.song?.facts && !$('startmodal').classList.contains('on')")):
                server.Handler.state, server.Handler.first_song = None, str(song)
                page.reload()
                page.wait_for_function(f"typeof S !== 'undefined' && S && !$('song-loading').open && {done}", timeout=15000)
            self.assertEqual(len(said), 1)
            self.assertIn("gone.yaml", said[0])
            self.assertIsNot(server.Handler.state, st)
            self.assertEqual(server.Handler.state.song_path.name, "song.yaml")
            self.assertIsNone(server.Handler.first_song)

    @page_fixture.skip_without_playwright
    def test_an_effect_picked_by_name(self):
        """EFFECTS… and the Menu key list the effects, or in the volume column its commands: the pick goes into the cursor's
        cell and keeps the value there as far as OpenMPT's Note Properties does. One undo step, and none without a change."""
        with self.page_on(SONG_INS) as (page, st, errors):
            page.evaluate("tab('pattern'); window.STRAY = []; addNote = () => STRAY.push('N'); "
                          "addEventListener('contextmenu', () => STRAY.push('menu'))")
            page.wait_for_function("PAT.rows && EFH")
            page.evaluate("document.activeElement?.blur(); setCursor(0, 1, 0, 0)")
            isopen, steps = "$('fx-list').open", lambda: len(st.history)  # noqa: E731

            def pick(*keys, button=False):
                """The list opened, `keys` pressed in it: the entry it stood on when it opened."""
                page.click("text=EFFECTS…") if button else page.keyboard.press("ContextMenu")
                self.assertEqual(page.evaluate(f"[{isopen}, document.activeElement.id]"), [True, "fx-pick"])
                was = page.evaluate("$('fx-pick').selectedIndex < 0 ? null : $('fx-pick').value")
                for k in keys:
                    page.keyboard.press(k)
                page.wait_for_function(f"!{isopen} && !EDQ.n && PAT.key")
                return was

            def cell(text, col, row=1):
                """The row's first cell on the page and in the file, and the cursor's column on that row."""
                self.assertEqual(page.evaluate("r => [PAT.rows[r][0], CUR.row, CUR.col]", row), [text, row, col])
                self.assertIn(f"0{row}: {text}", st.song_path.read_text(encoding="utf-8"))
            self.assertEqual(pick("d", "Enter"), "")      # not in edit mode, from an empty cell, by its letter
            cell("... .. ... D00", 4)
            page.evaluate("setEdit(true)")
            page.keyboard.press("0")
            page.keyboard.press("6")                      # its value, typed where the cursor went
            page.wait_for_function("!EDQ.n && PAT.key")
            cell("... .. ... D06", 4)
            n = steps()
            self.assertEqual(pick("Enter"), "D")          # the same again: nothing to write
            self.assertEqual(pick("ArrowDown", "Escape"), "D")
            self.assertEqual(pick("ArrowDown", "ContextMenu"), "D")
            self.assertEqual(pick("Shift+Tab", "n", "Escape"), "D")  # on CLOSE: N adds no listening note
            self.assertEqual(steps(), n)
            cell("... .. ... D06", 4)
            page.click("text=EFFECTS…")
            page.click("#fx-pick option[value=S7A]")
            page.wait_for_function(f"!{isopen} && !EDQ.n && PAT.key")
            cell("... .. ... S7A", 4)
            self.assertEqual(steps(), n + 1)
            page.keyboard.press("ArrowDown")              # goes to the pattern again, not to a list
            cell("... .. ... ...", 4, row=2)
            page.keyboard.press("ArrowUp")
            self.assertEqual(pick("Home", "Enter", button=True), "S7A")
            cell("... .. ... ...", 4)
            page.evaluate("setCursor(0, 1, 0, 2)")
            self.assertEqual(pick("p", "Enter"), "")
            cell("... .. p00 ...", 2)
            self.assertEqual(page.evaluate("[...$('fx-pick').options].map(o => o.value).join('')"), "vpabcdefgh")
            page.keyboard.press("6")
            page.keyboard.press("4")
            page.wait_for_function("!EDQ.n && PAT.key")
            self.assertEqual(pick("g", "Enter"), "p")     # the volume column's slides go to 9
            cell("... .. g09 ...", 2)
            page.evaluate("patUndo(false)")
            page.wait_for_function("!EDQ.n && PAT.key")
            cell("... .. p64 ...", 2)
            # what the server refuses does not stay on the page
            page.route("**/api/edit", lambda route: route.fulfill(json={"error": "not here"}))
            self.assertEqual(pick("v", "Enter"), "p")
            page.wait_for_function("PAT.rows[1][0] === '... .. p64 ...' && EDQ.err === 'not here'", timeout=5000)
            page.unroute("**/api/edit")
            # nothing goes into a cell other than the one the list was opened for, and a MIDI key enters no note under it
            before = st.song_path.read_bytes()
            page.keyboard.press("ContextMenu")
            page.evaluate("midiNoteOn(60, 100); setCursor(0, 2, 0, 0)")
            page.keyboard.press("Enter")
            self.assertIn("the cursor moved", page.evaluate("$('lv-status').textContent"))
            page.evaluate("CUR.o = 1; fxList(); CUR.o = 0")  # the cursor in a pattern that is not on show
            self.assertFalse(page.evaluate(isopen))
            self.assertIn("click the cell", page.evaluate("$('lv-status').textContent"))
            # nor does the view follow a playing song into the next pattern before the list is closed
            page.evaluate("setEdit(false); fxList(); playPos = () => ({o: 1, row: 0})")
            self.assertEqual(page.evaluate("[viewOrder(), (followPlayhead(), PAT.order)]"), [0, 0])
            page.keyboard.press("Escape")
            page.wait_for_function("PAT.order === 1 && !EDQ.n && !MIDI.pending")
            self.assertEqual(st.song_path.read_bytes(), before)
            # values as OpenMPT moves them (EffectInfo.cpp: GetEffectFromIndex, MapValueToPos, MapPosToValue)
            for key, had, now in (("A", 0, "A01"), ("D", 0x4F, "D4F"), ("D", 0xF4, "DF4"), ("D", 0x40, "D40"), ("D", 0x46, "D06"),
                                  ("E", 0x46, "E46"), ("M", 0x40, "M40"), ("M", 0x46, "M06"), ("V", 0x80, "V80"), ("V", 0x91, "V01"),
                                  ("Z", 0x91, "Z7F"), ("S3", 0x06, "S30"), ("S3", 0xD6, "S33"), ("SD", 0x06, "SD0"), ("SD", 0xD6, "SD6"),
                                  ("SD", 0xE1, "SDF"), ("S73", 0xD6, "S73"), ("SB", 0, "SB1"), ("SB", 0xB3, "SB3"), ("SB0", 0xB3, "SB0")):
                self.assertEqual(page.evaluate("([k, v]) => fxFit(k, v)", [key, had]), now)
            self.assertEqual(page.evaluate("['S73', 'S35', 'S95', 'A04'].map(e => effText(e).slice(0, 25))"),
                             ["S73: set this note's NNA ", "S35: vibrato waveform: 0 ", "S95: unknown S command", "A04: set speed: ticks per"])
            self.assertEqual(page.evaluate("STRAY"), [])  # nor did the browser's own menu open
            self.assertEqual(errors, [])

    def test_ctrl_enter_plays_the_cursors_row(self):
        """Ctrl+Enter, OpenMPT's Play Row: the live engine plays the row at the cursor, which goes a row down, into the next
        pattern too. A playing song becomes that one row; F5 goes on from it, F8 and Esc silence it, and so does another song
        position chosen."""
        from tests.test_tablature_syntax import NATIVE_SONG
        listen = """() => { tab('pattern'); document.activeElement.blur(); window.SENT = [];
            const post = MessagePort.prototype.postMessage;  // what the page tells the engine to do
            MessagePort.prototype.postMessage = function (m, ...rest) {
                if (['load', 'step', 'play', 'stop'].includes(m.type)) SENT.push([m.type, m.order, m.row].filter(v => v != null).join(' '));
                return post.call(this, m, ...rest) };
            // Ctrl+Enter while the song plays: the step to the row playing just then
            window.STEP = () => { const {o, row} = playPos();
                document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', ctrlKey: true, bubbles: true, cancelable: true}));
                return `step ${o} ${row}` } }"""
        level = "(()=>{const x=new Float32Array(LV.an.fftSize);LV.an.getFloatTimeDomainData(x);return Math.max(...x)})()"
        marked = "document.querySelector('#pat .pt.now')?.dataset.r"
        stopped = "!LV.playing && !LV.pos.playing"  # the engine's own word: it reports its place every 11 ms
        with page_fixture.open_page(muted=True) as (page, st, d):
            before = st.song_path.read_bytes()

            def sent(*last):
                page.wait_for_function("last => JSON.stringify(SENT.slice(-last.length)) === JSON.stringify(last)", arg=list(last), timeout=15000)

            def at(o, row):
                page.evaluate("([o, row]) => setCursor(o, row, 0, 0)", [o, row])
            page.evaluate(listen)
            page.wait_for_function("PAT.rows")
            at(0, 0)
            page.keyboard.press("Control+Enter")
            page.keyboard.press("Escape")  # taken back while the engine still starts: never sent
            sent("load")
            at(0, 0)
            page.keyboard.press("Control+Enter")
            page.wait_for_function(f"{level} > 0.01", timeout=5000)
            self.assertEqual(page.evaluate("SENT"), ["load", "step 0 0"])
            self.assertEqual(page.evaluate("[CUR.o, CUR.row, LV.playing]"), [0, 1, False])
            page.wait_for_function(f"{marked} === '0'")  # the row played, the cursor is a row further on
            page.keyboard.down("Control")  # held: each repeat of the key is a step
            for _ in range(5):
                page.keyboard.down("Enter")
            page.keyboard.up("Enter")
            page.keyboard.up("Control")
            sent(*(f"step {o} {row}" for o, row in ((0, 1), (0, 2), (0, 3), (1, 0), (1, 1))))
            self.assertEqual(page.evaluate("[CUR.o, CUR.row, PAT.order, $('pat-follow').checked]"), [1, 2, 1, True])
            late = page.evaluate("""async () => { const n = SENT.length, e = new KeyboardEvent('keydown', {key: 'Enter', ctrlKey: true,
                repeat: true, bubbles: true, cancelable: true}); await new Promise(r => setTimeout(r, 150)); document.dispatchEvent(e);
                return SENT.length - n }""")
            self.assertEqual(late, 0)  # a repeat that waited behind slow drawing: the key may be up by now
            at(1, 3)  # the song's last row: the cursor stays
            page.click("#lv-row")
            sent("step 1 3")
            self.assertEqual(page.evaluate("[CUR.o, CUR.row]"), [1, 3])
            page.keyboard.press("F5")  # goes on with what rings: no position
            sent("step 1 3", "play")
            page.wait_for_function("LV.playing && LV.pos.playing && playPos().row !== CUR.row")
            # the song plays: it becomes the row playing, with no stop first; in edit mode, whose view stays, the cursor's
            row = page.evaluate("STEP()")
            sent("play", row)
            page.wait_for_function(stopped)
            page.keyboard.press("F5")
            page.wait_for_function("LV.playing && LV.pos.playing")
            o = page.evaluate("() => { setEdit(true); const o = PAT.order; setCursor(o, 2, 0, 0); STEP(); setEdit(false); return o }")
            sent("play", f"step {o} 2")
            page.wait_for_function(stopped)
            # F8 silences it and F5 goes on; Esc is a stop, after which F5 plays from the start
            page.keyboard.press("F8")
            sent(f"step {o} 2", "stop")
            page.keyboard.press("F5")
            sent("stop", "play")
            page.wait_for_function("LV.playing && LV.pos.playing")
            page.keyboard.press("Escape")
            page.wait_for_function(stopped)
            # another song position chosen ends what rings, and F5 starts there; the wheel only moves the view
            for choose in ("$('pat-next').click()", "ORD_SEL = 1; ordEdit()"):
                at(0, 0)
                page.keyboard.press("Control+Enter")
                sent("step 0 0")
                page.evaluate("patOrder(1, true)")
                page.evaluate("patOrder(0, true)")
                page.wait_for_function(f"{marked} === '0'")
                sent("step 0 0")
                page.wait_for_function("$('lvu0').style.width > '1%'")
                page.evaluate(choose)
                sent("step 0 0", "stop")
                page.wait_for_function("$('lvu0').style.width === '0%'")
                page.keyboard.press("F5")
                sent("stop", "play 1 0")
                page.wait_for_function("LV.playing && LV.pos.playing")
                page.keyboard.press("Escape")
                page.wait_for_function(stopped)
            at(0, 0)
            page.keyboard.press("Control+Enter")
            sent("stop", "step 0 0")
            page.keyboard.press("Escape")
            sent("step 0 0", "stop")
            page.wait_for_function(f"{level} < 1e-4 && !{marked}", timeout=5000)
            page.keyboard.press("F5")
            sent("stop", "play 0 0")
            page.wait_for_function("LV.playing && LV.pos.playing")
            page.keyboard.press("Escape")
            page.wait_for_function(stopped)
            self.assertEqual(st.song_path.read_bytes(), before)
            # a note entered just before is heard in its row: the step waits until the engine has the edited song
            page.evaluate("setEdit(true); $('midi-chord').checked = false; $('lv-step').value = 0")
            at(0, 1)
            page.keyboard.press("z")
            page.keyboard.press("Control+Enter")
            sent("load", "step 0 1")
            self.assertIn("01: C-5 01 ", st.song_path.read_text())
        with page_fixture.open_page(NATIVE_SONG, muted=True) as (page, st, d):
            page.evaluate(listen)
            page.wait_for_function("PAT.rows")
            was = page.evaluate("JSON.stringify(CUR)")
            page.keyboard.press("Control+Enter")
            page.wait_for_function("$('lv-status').textContent.includes('plays from its TAB score')", timeout=5000)
            self.assertEqual(page.evaluate("[JSON.stringify(CUR), SENT.length]"), [was, 0])

    GUIDE_TOP = """(()=>{const t=$('guide-text'),y=t.getBoundingClientRect().top;
        return [...t.querySelectorAll('b')].find(b=>b.getBoundingClientRect().bottom>y+2).textContent})()"""

    def f1(self, page, part):
        """F1 with the focus wherever it is: the guide opens at that part. Returns once it is drawn."""
        page.keyboard.press("F1")
        page.wait_for_function("$('guide').open && $('guide-parts').length > 1", timeout=5000)
        self.assertEqual(page.evaluate(self.GUIDE_TOP), part)

    def esc(self, page):
        page.keyboard.press("Escape")
        page.wait_for_function("!$('guide').open", timeout=5000)

    @page_fixture.skip_without_playwright
    def test_f1_opens_the_guide_at_the_shown_tab(self):
        """F1 shows GUIDE.md over whatever is open, at the shown tab's part. While it is open no key and no MIDI note
        reaches the song: typed in the guide, or after a click beside it, when they go to the page behind."""
        now = "JSON.stringify([sel, S.candidates.map(c => c.rejected), audio.paused, LV.playing, CUR, EDIT, solo, S.slot])"
        keys = ["x", "ArrowDown", "Space", "m", "n", "z", "1", "Delete", "F5", "Control+z"]
        with page_fixture.open_page(muted=True) as (page, st, d):
            before = st.song_path.read_bytes()
            page.evaluate("MIDI.on = true; $('midi-chord').checked = false; act('add', {globs: 'b.wav'}).then(() => pick(S.candidates[0].id))")
            page.wait_for_function("S.candidates[0] && sel === S.candidates[0].id", timeout=10000)
            for tab, part in (("tryout", "The TRYOUT tab"), ("pattern", "The PATTERN tab"), ("export", "Export.")):
                page.evaluate("t => { tab(t); setEdit(t === 'pattern'); document.activeElement.blur() }", tab)
                page.wait_for_function("t => t !== 'pattern' || PAT.rows", arg=tab)
                was = page.evaluate(now)
                self.f1(page, part)
                for beside in (False, True):
                    if beside:
                        page.mouse.click(4, 4)
                    for key in keys:
                        page.keyboard.press(key)
                    page.evaluate("midiMsg([0x90, 62, 100]); midiMsg([0x80, 62, 0])")
                self.esc(page)
                self.assertEqual(page.evaluate(now), was, tab)
            page.evaluate("EDQ.chain")
            self.assertEqual((st.song_path.read_bytes(), len(st.notes or [])), (before, 0))
            # the same key and the same MIDI note, the guide closed: they do reach it
            page.evaluate("tab('tryout'); document.activeElement.blur()")
            page.keyboard.press("x")
            page.wait_for_function("S.candidates[0].rejected", timeout=5000)
            page.evaluate("tab('pattern'); setEdit(true); midiMsg([0x90, 62, 100]); midiMsg([0x80, 62, 0]); setEdit(false)")
            page.wait_for_function("!EDQ.n", timeout=10000)
            self.assertNotEqual(st.song_path.read_bytes(), before)
            # from a text field, which keeps its text and the focus; F1 again closes it
            page.evaluate("tab('tryout')")
            page.fill("#globs", "drums/*.wav")
            page.keyboard.press("Control+F1")  # OpenMPT's key for its options, not for help
            self.assertFalse(page.evaluate("$('guide').open"))
            self.f1(page, "The TRYOUT tab")
            page.keyboard.press("F1")
            page.wait_for_function("!$('guide').open", timeout=5000)
            self.assertEqual(page.evaluate("[document.activeElement.id, $('globs').value]"), ["globs", "drums/*.wav"])
            # over another window and on the start screen, which stay open; the list goes to any part
            page.evaluate("toggle('start', true); $('transcribe-dialog').showModal()")
            self.f1(page, "GUI: choosing samples in context")
            self.assertTrue(page.evaluate("$('guide').contains(document.elementFromPoint(innerWidth / 2, innerHeight / 2))"))
            page.select_option("#guide-parts", "The RACK tab")
            self.assertEqual(page.evaluate(self.GUIDE_TOP), "The RACK tab")
            self.esc(page)
            self.assertEqual(page.evaluate("[$('transcribe-dialog').open, $('startmodal').classList.contains('on')]"), [True, True])

    @page_fixture.skip_without_playwright
    def test_f1_over_a_native_score_and_without_the_guide(self):
        """In TAB / SCORE the caret and the score stay as they are; a copy without GUIDE.md says where it is."""
        from tests.test_tablature_syntax import NATIVE_SONG
        real = gui.document
        with page_fixture.open_page(NATIVE_SONG, muted=True) as (page, st, d):
            before = st.song_path.read_bytes()
            page.evaluate("tab('tab'); setEdit(true)")
            page.wait_for_selector(".vt-tab-score svg", timeout=20000)
            page.wait_for_function("!SCORE.fetching && !EDQ.n")
            page.locator("#tab-editor").focus()
            where = "JSON.stringify([CUR, SCORE.view.revision, document.querySelector('[data-ui=at]').value])"
            was = page.evaluate(where)
            self.f1(page, "Native TAB / SCORE (in development)")
            for key in ("5", "Delete", "ArrowRight", "r", "Control+z"):
                page.keyboard.press(key)
            self.esc(page)
            page.wait_for_function("!SCORE.fetching && !EDQ.n")
            self.assertEqual((page.evaluate(where), st.song_path.read_bytes()), (was, before))
            page.keyboard.press("ArrowRight")  # the guide closed: the editor has its focus back
            page.wait_for_function(f"was => {where} !== was", arg=was, timeout=5000)
        with mock.patch.object(gui, "document", lambda name: "" if name == "GUIDE.md" else real(name)), \
                page_fixture.open_page() as (page, st, d):
            page.keyboard.press("F1")
            page.wait_for_function("$('guide-text').textContent.includes('not in this copy')", timeout=5000)
            self.esc(page)


if __name__ == "__main__":
    unittest.main()
