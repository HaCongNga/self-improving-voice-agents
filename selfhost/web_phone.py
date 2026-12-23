"""Web phone: talk to the agent from a laptop browser through ONE forwarded TCP port.

Why: WebRTC audio does not get through VS Code port forwarding. On 2026-12-22 a laptop
browser joined the room (signalling on 7880 worked) but every ICE check failed: the server
offers 127.0.0.1 candidates, and Chrome never reached them over the forwarded 7881.

How: this page sends the microphone as 24 kHz 16-bit PCM over a WebSocket. On the server,
a bridge joins the LiveKit room as the borrower (WebRTC over loopback, which works, see
scripts/room_check.py) and relays audio both ways, plus the live transcript as text.

    .venv/bin/python selfhost/web_phone.py        # serves http://127.0.0.1:8090
    VS Code Ports panel: forward 8090, open http://localhost:8090, pick an account, Call.

Collections calls are practice calls: they skip the calling-hours block and keep no contact
history. The prize line is an inbound call, so no calling-hours rules apply to it.
Use headphones: the agent stops talking when it hears itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import timedelta
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from dotenv import load_dotenv
from livekit import api, rtc

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env.local")
log = logging.getLogger("web_phone")

RATE = 24000
FRAME = 480  # 20 ms
# what the page offers: label and the dispatch metadata for the agent
CALLS = {
    "PRIZE-VN": ("Prize line, you call Xổ số Hoa Mai (Vietnamese)", {"scenario": "prize", "market": "VN"}),
    "PRIZE-US": ("Prize line, you call Northwind Lottery (English)", {"scenario": "prize", "market": "US"}),
    "ACC-4001": ("Collections, Maya calls Nguyễn Thị Lan (Vietnamese)", {"account_id": "ACC-4001"}),
    "ACC-1001": ("Collections, Maya calls Jordan Lee (English)", {"account_id": "ACC-1001"}),
    "ACC-2001": ("Collections, Maya calls Dewi Lestari (Bahasa Indonesia)", {"account_id": "ACC-2001"}),
}


def help_text() -> dict[str, str]:
    """What to say, per call type: test ticket codes, or the borrower's details."""
    lottery = json.loads((ROOT / "data" / "lottery.json").read_text())
    accounts = {a["account_id"]: a for a in json.loads((ROOT / "data" / "accounts.json").read_text())["accounts"]}
    out = {}
    for key in CALLS:
        if key.startswith("PRIZE-"):
            market = key.split("-")[1]
            rows = [f"{t['code'][:4]} {t['code'][4:]}: {t['demo']}" for t in lottery["tickets"] if t["market"] == market]
            out[key] = "Test tickets (read the code digit by digit): " + " | ".join(rows)
        else:
            a = accounts[key]
            name = f"{a['last_name']} {a['first_name']}" if a["market"] == "VN" else f"{a['first_name']} {a['last_name']}"
            out[key] = f"You are {name}, date of birth {a['date_of_birth']}."
    return out


def token(room: str, call: str) -> str:
    return (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity("borrower")
        .with_name("Borrower")
        .with_ttl(timedelta(hours=1))
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .with_room_config(
            api.RoomConfiguration(
                agents=[
                    api.RoomAgentDispatch(
                        agent_name="collections-demo",
                        metadata=json.dumps({**CALLS[call][1], "practice": True}),
                    )
                ]
            )
        )
        .to_jwt()
    )


async def index(_: web.Request) -> web.Response:
    options = "".join(f'<option value="{k}">{v[0]}</option>' for k, v in CALLS.items())
    page = PAGE.replace("{options}", options).replace("{help}", json.dumps(help_text(), ensure_ascii=False))
    return web.Response(text=page, content_type="text/html")


async def phone(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=1 << 20, heartbeat=20)
    await ws.prepare(request)
    account_id = request.query.get("account", "")
    if account_id not in CALLS:
        await ws.send_json({"type": "status", "text": "unknown call type"})
        await ws.close()
        return ws

    room_name = f"web-{account_id.lower()}-{uuid.uuid4().hex[:6]}"
    room = rtc.Room()
    tasks: set[asyncio.Task] = set()
    mic_sid: dict[str, str] = {}

    def spawn(coro) -> None:
        t = asyncio.ensure_future(coro)
        tasks.add(t)
        t.add_done_callback(tasks.discard)

    async def send_json(obj: dict) -> None:
        if not ws.closed:
            await ws.send_json(obj)

    @room.on("track_subscribed")
    def _on_track(track: rtc.Track, _pub, participant: rtc.RemoteParticipant) -> None:
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return

        async def pump() -> None:
            async for ev in rtc.AudioStream(track, sample_rate=RATE, num_channels=1):
                if ws.closed:
                    break
                await ws.send_bytes(bytes(ev.frame.data))

        spawn(pump())
        spawn(send_json({"type": "status", "text": "Maya is on the line", "answered": True}))

    @room.on("participant_disconnected")
    def _on_left(participant: rtc.RemoteParticipant) -> None:
        if participant.identity.startswith("agent"):
            async def bye() -> None:
                await send_json({"type": "status", "text": "Maya ended the call"})
                await ws.close()  # the page resets; the room is closed in finally

            spawn(bye())

    def on_text(reader: rtc.TextStreamReader, _sender: str) -> None:
        async def read() -> None:
            text = await reader.read_all()
            attrs = reader.info.attributes or {}
            if not text.strip():
                return
            you = attrs.get("lk.transcribed_track_id") == mic_sid.get("sid")
            await send_json({
                "type": "text",
                "who": "you" if you else "maya",
                "seg": attrs.get("lk.segment_id", ""),
                "text": text,
            })

        spawn(read())

    room.register_text_stream_handler("lk.transcription", on_text)

    try:
        await room.connect(os.environ["LIVEKIT_URL"], token(room_name, account_id))
        source = rtc.AudioSource(RATE, 1)
        pub = await room.local_participant.publish_track(
            rtc.LocalAudioTrack.create_audio_track("mic", source),
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
        )
        mic_sid["sid"] = pub.sid
        log.info("call %s for %s", room_name, account_id)
        await send_json({"type": "status", "text": f"connected ({room_name}), calling Maya..."})

        buf = bytearray()
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                buf += msg.data
                while len(buf) >= FRAME * 2:
                    chunk = np.frombuffer(bytes(buf[: FRAME * 2]), np.int16)
                    del buf[: FRAME * 2]
                    await source.capture_frame(rtc.AudioFrame(chunk.tobytes(), RATE, 1, FRAME))
            elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                break
    except Exception as e:  # report to the page, keep the server up
        log.exception("call failed")
        await send_json({"type": "status", "text": f"error: {e}"})
    finally:
        for t in list(tasks):
            t.cancel()
        await room.disconnect()
        if not ws.closed:
            await ws.close()
        log.info("call %s closed", room_name)
    return ws


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Maya - web phone</title>
<style>
 body { font-family: system-ui, sans-serif; background: #fff; color: #222; max-width: 760px;
        margin: 2em auto; padding: 0 1em; }
 select, button { font-size: 1em; padding: .4em .8em; margin-right: .5em; }
 #status { margin: 1em 0; color: #555; }
 #log div { margin: .4em 0; padding: .5em .7em; border-radius: 8px; }
 .maya { background: #eef4ff; } .you { background: #f2f2f2; text-align: right; }
 .note { color: #777; font-size: .9em; }
 #clock, #now { font-variant-numeric: tabular-nums; font-weight: 600; margin-left: .5em; }
 #now { color: #555; font-weight: 400; }
 .t { color: #888; font-size: .85em; font-variant-numeric: tabular-nums; margin-right: .6em; }
</style></head>
<body>
<h2>Maya - web phone</h2>
<p class="note">Demo only: made-up lender and borrowers. Practice calls (no calling-hours block,
no contact history). Use headphones.</p>
<p><select id="acc">{options}</select>
<button id="call">Call</button><button id="hang" disabled>Hang up</button><span id="now"></span><span id="clock"></span></p>
<p class="note" id="help"></p>
<div id="status">Ready.</div>
<div id="log"></div>
<script>
const RATE = 24000;
const HELP = {help};
const showHelp = () => { document.getElementById('help').textContent = HELP[document.getElementById('acc').value] || ''; };
const WORKLET = `
class Cap extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Int16Array(480); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0]; if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.buf[this.n++] = s < 0 ? s * 32768 : s * 32767;
      if (this.n === 480) { this.port.postMessage(this.buf.buffer.slice(0)); this.n = 0; }
    }
    return true;
  }
}
class Play extends AudioWorkletProcessor {
  constructor() { super(); this.q = []; this.cur = null; this.pos = 0;
    this.port.onmessage = e => this.q.push(new Int16Array(e.data)); }
  process(_, outputs) {
    const out = outputs[0][0];
    for (let i = 0; i < out.length; i++) {
      if (!this.cur || this.pos >= this.cur.length) { this.cur = this.q.shift() || null; this.pos = 0; }
      out[i] = this.cur ? this.cur[this.pos++] / 32768 : 0;
    }
    return true;
  }
}
registerProcessor('cap', Cap); registerProcessor('play', Play);`;

let ws = null, ctx = null, stream = null;
const $ = id => document.getElementById(id);
const status = t => { $('status').textContent = t; };
const segs = {};
let t0 = null, tick = null;
const secs = () => (performance.now() - t0) / 1000;
const TZ = Intl.DateTimeFormat().resolvedOptions().timeZone;
const hms = () => new Date().toLocaleTimeString('en-GB', { hour12: false });
const drawNow = () => { $('now').textContent = 'Now: ' + hms() + ' (' + TZ + ')'; };
drawNow(); setInterval(drawNow, 250);
function startClock() {
  if (t0 !== null) return;
  t0 = performance.now();
  const draw = () => { $('clock').textContent = 'Call time: ' + Math.floor(secs()) + ' s'; };
  draw(); tick = setInterval(draw, 250);
}
function stopClock() {
  if (tick) { clearInterval(tick); tick = null; }
  if (t0 !== null) $('clock').textContent = 'Call length: ' + Math.round(secs()) + ' s';
  t0 = null;
}

function show(m) {
  const key = m.who + ':' + (m.seg || Math.random());
  let div = segs[key];
  if (!div) {
    startClock();
    div = document.createElement('div'); div.className = m.who; segs[key] = div;
    const t = document.createElement('span'); t.className = 't';
    t.title = 'clock time when this turn finished, and seconds since Maya picked up';
    div.appendChild(t); div.appendChild(document.createElement('span'));
    $('log').appendChild(div);
  }
  // a line arrives when its speech segment is complete, so this is the turn's finish time
  div.firstChild.textContent = hms() + ' · ' + secs().toFixed(1) + ' s';
  div.lastChild.textContent = (m.who === 'maya' ? 'Maya: ' : 'You: ') + m.text;
  window.scrollTo(0, document.body.scrollHeight);
}

async function call() {
  $('call').disabled = true; $('hang').disabled = false; $('log').innerHTML = '';
  t0 = null; $('clock').textContent = '';
  for (const k in segs) delete segs[k];
  try {
    ctx = new AudioContext({ sampleRate: RATE });
    await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: 'application/javascript' })));
    stream = await navigator.mediaDevices.getUserMedia({ audio: {
      echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
    const mic = ctx.createMediaStreamSource(stream);
    const cap = new AudioWorkletNode(ctx, 'cap');
    const play = new AudioWorkletNode(ctx, 'play');
    const mute = ctx.createGain(); mute.gain.value = 0;
    mic.connect(cap); cap.connect(mute); mute.connect(ctx.destination);
    play.connect(ctx.destination);
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws?account=${$('acc').value}`);
    ws.binaryType = 'arraybuffer';
    cap.port.onmessage = e => { if (ws && ws.readyState === 1) ws.send(e.data); };
    ws.onmessage = e => {
      if (typeof e.data === 'string') {
        const m = JSON.parse(e.data);
        if (m.type === 'status') { status(m.text); if (m.answered) startClock(); } else if (m.type === 'text') show(m);
      } else { play.port.postMessage(e.data, [e.data]); }
    };
    ws.onclose = () => hang(null);
    status('Connecting...');
  } catch (err) { hang('Error: ' + err); }
}

function hang(msg) {
  if (ws) { const w = ws; ws = null; try { w.close(); } catch (e) {} }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (ctx) { ctx.close(); ctx = null; }
  stopClock();
  $('call').disabled = false; $('hang').disabled = true;
  if (msg) status(msg);
}
$('call').onclick = call;
$('acc').onchange = showHelp; showHelp();
$('hang').onclick = () => hang('You hung up.');
</script>
</body></html>
"""


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", phone)
    web.run_app(app, host="127.0.0.1", port=int(os.getenv("WEB_PHONE_PORT", "8090")), print=None)


if __name__ == "__main__":
    main()
