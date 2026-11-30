import asyncio
import json
import urllib.request
import websockets
import subprocess
import tempfile
import os
import time

CDP_PORT = 9225
FRONTEND_URL = "http://localhost:5173"
BACKEND_URL = "http://localhost:8000"

temp_dir = os.path.join(tempfile.gettempdir(), 'chrome_cdp_bot_run')
os.makedirs(temp_dir, exist_ok=True)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

proc = subprocess.Popen([
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    '--headless=new',
    f'--remote-debugging-port={CDP_PORT}',
    f'--user-data-dir={temp_dir}',
    '--window-size=1280,950',
    f'--user-agent={USER_AGENT}',
    '--no-first-run',
    '--no-default-browser-check',
    FRONTEND_URL
])

async def run_bot_simulation():
    print("1. Initializing Chrome for Bot Simulation...")
    await asyncio.sleep(2.5)

    targets = json.loads(urllib.request.urlopen(f'http://localhost:{CDP_PORT}/json').read().decode())
    page_target = next(t for t in targets if t['type'] == 'page')
    ws_url = page_target['webSocketDebuggerUrl']
    print(f"2. Connecting to page CDP: {ws_url}")

    async with websockets.connect(ws_url, max_size=10_000_000) as ws:
        msg_id = 0
        captured_session_id = None

        async def send(method, params=None):
            nonlocal msg_id
            msg_id += 1
            await ws.send(json.dumps({'id': msg_id, 'method': method, 'params': params or {}}))
            return msg_id

        pending_responses = {}
        async def call(method, params=None):
            req_id = await send(method, params)
            loop = asyncio.get_running_loop()
            fut = loop.create_future()
            pending_responses[req_id] = fut
            return await fut

        async def listener():
            nonlocal captured_session_id
            try:
                while True:
                    raw = await ws.recv()
                    msg = json.loads(raw)
                    if 'id' in msg and msg['id'] in pending_responses:
                        fut = pending_responses.pop(msg['id'])
                        fut.set_result(msg.get('result'))
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        listen_task = asyncio.create_task(listener())

        await call('Runtime.enable')
        await call('Page.enable')

        # Wait for page render
        print("3. Waiting for LearnSphere landing page render...")
        for _ in range(20):
            res = await call('Runtime.evaluate', {
                'expression': 'document.body ? document.body.innerText.includes("Run Synthetic Bot Simulation") : false',
                'returnByValue': True
            })
            if res and res.get('result', {}).get('value') is True:
                break
            await asyncio.sleep(0.5)

        # Helper to smoothly scroll an element into view and get its bounding box
        async def get_element_rect(query_fn_str):
            expr = f"""
                (() => {{
                    const el = ({query_fn_str})();
                    if (!el) return null;
                    el.scrollIntoView({{ behavior: 'instant', block: 'center' }});
                    const r = el.getBoundingClientRect();
                    return {{
                        x: r.left + r.width / 2,
                        y: r.top + r.height / 2,
                        width: r.width,
                        height: r.height,
                        text: el.innerText ? el.innerText.substring(0, 30) : ''
                    }};
                }})()
            """
            res = await call('Runtime.evaluate', {'expression': expr, 'returnByValue': True})
            return res.get('result', {}).get('value')

        async def click_at(x, y):
            await call('Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': x, 'y': y})
            await asyncio.sleep(0.06)
            await call('Input.dispatchMouseEvent', {'type': 'mousePressed', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1})
            await asyncio.sleep(0.08)
            await call('Input.dispatchMouseEvent', {'type': 'mouseReleased', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1})
            await asyncio.sleep(0.1)

        # 4. Locate and click 'Run Synthetic Bot Simulation'
        print("4. Locating 'Run Synthetic Bot Simulation' button...")
        bot_btn_rect = await get_element_rect("""() => Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Run Synthetic Bot Simulation'))""")
        if not bot_btn_rect:
            raise RuntimeError("Run Synthetic Bot Simulation button not found on LearnSphere landing page!")
        print(f"Button located at: {bot_btn_rect}")

        # Click the button to trigger handleRunSyntheticBotSimulation
        print("Clicking 'Run Synthetic Bot Simulation'...")
        await click_at(bot_btn_rect['x'], bot_btn_rect['y'])

        # Wait for simulation execution (creates session, injects telemetry, calls domain APIs, flushes, evaluates risk)
        print("5. Waiting for bot simulation execution and analysis modal (5 seconds)...")
        await asyncio.sleep(6.0)

        # 6. Extract evaluated Session ID from analysis modal or backend stats
        sess_eval = await call('Runtime.evaluate', {
            'expression': """
                (() => {
                    const text = document.body ? document.body.innerText : '';
                    const match = text.match(/sess_[a-zA-Z0-9_-]+/);
                    return {
                        has_modal: text.includes('Session Behavioral Analysis') || text.includes('AUTOMATED') || text.includes('Simulation'),
                        session_id: match ? match[0] : null,
                        snippet: text.substring(0, 400)
                    };
                })()
            """,
            'returnByValue': True
        })
        modal_info = sess_eval.get('result', {}).get('value', {})
        print(f"Simulation UI state: {modal_info}")

        # Query backend stats to confirm active / latest session ID
        stats_raw = json.loads(urllib.request.urlopen(f'{BACKEND_URL}/api/dashboard/stats').read().decode())
        bot_session_id = stats_raw['recent_flagged_sessions'][0]['session_id']
        print(f"6. Bot Session ID verified from backend: {bot_session_id}")

        # 7. Switch to System Matrix tab (Analyst Dashboard)
        print("7. Navigating to System Matrix (Analyst Dashboard) tab...")
        tab_rect = await get_element_rect("""() => Array.from(document.querySelectorAll('button, nav button, nav a')).find(b => b.innerText.includes('System Matrix') || b.innerText.includes('Overview'))""")
        if tab_rect:
            await click_at(tab_rect['x'], tab_rect['y'])
            await asyncio.sleep(3.0)

        listen_task.cancel()
        return bot_session_id

try:
    session_id = asyncio.run(run_bot_simulation())
    print("\n================ BOT SIMULATION COMPLETE ================")
    print(f"Evaluated Bot Session ID: {session_id}")
finally:
    proc.terminate()
