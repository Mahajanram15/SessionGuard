import asyncio
import json
import urllib.request
import websockets
import subprocess
import tempfile
import os
import time
import math

CDP_PORT = 9225
FRONTEND_URL = "http://localhost:5173"
BACKEND_URL = "http://localhost:8000"

temp_dir = os.path.join(tempfile.gettempdir(), 'chrome_cdp_live_run2')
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

async def run_journey():
    print("1. Initializing Chrome...")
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

        # Message receiver loop dispatcher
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
                    elif msg.get('method') == 'Network.responseReceived':
                        url = msg.get('params', {}).get('response', {}).get('url', '')
                        if '/session/start' in url:
                            req_id = msg['params']['requestId']
                            # We can inspect or query session start
                            print(f"[CDP Network] Detected /session/start network response")
            except asyncio.CancelledError:
                pass
            except Exception as e:
                pass

        listen_task = asyncio.create_task(listener())

        await call('Runtime.enable')
        await call('Page.enable')
        await call('Network.enable')

        # Wait for page to render
        print("3. Waiting for LearnSphere landing page...")
        for _ in range(20):
            res = await call('Runtime.evaluate', {
                'expression': 'document.body ? document.body.innerText.includes("Start Manual Session") : false',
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

        # Smooth curved mouse movements
        async def dispatch_curved_mouse(start_x, start_y, end_x, end_y, steps=16, duration_ms=400):
            step_time = (duration_ms / steps) / 1000.0
            for i in range(steps + 1):
                t = i / steps
                arch = math.sin(t * math.pi) * 20.0
                curr_x = start_x + (end_x - start_x) * t + arch * 0.2
                curr_y = start_y + (end_y - start_y) * t - arch
                await call('Input.dispatchMouseEvent', {
                    'type': 'mouseMoved',
                    'x': round(curr_x, 1),
                    'y': round(curr_y, 1)
                })
                await asyncio.sleep(step_time)

        # 4. Start Manual Session
        print("4. Starting fresh manual session via frontend button...")
        start_rect = await get_element_rect("""() => Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Start Manual Session'))""")
        if not start_rect:
            raise RuntimeError("Start Manual Session button not found!")
        print(f"Start button located at: {start_rect}")
        await click_at(start_rect['x'], start_rect['y'])
        await asyncio.sleep(2.0)

        # Extract session ID from the UI notice or SDK
        sess_eval = await call('Runtime.evaluate', {
            'expression': """
                (() => {
                    const notice = document.querySelector('.bg-purple-50 span, div[class*="bg-purple-50"]');
                    const text = notice ? notice.innerText : document.body.innerText;
                    return text;
                })()
            """,
            'returnByValue': True
        })
        notice_text = sess_eval.get('result', {}).get('value', '')
        print(f"Notice text: {notice_text}")

        # Query backend for latest active session
        stats_raw = json.loads(urllib.request.urlopen(f'{BACKEND_URL}/api/dashboard/stats').read().decode())
        active_session_id = stats_raw['recent_flagged_sessions'][0]['session_id']
        print(f"5. Live Session ID verified: {active_session_id}")

        # 6. Natural Mouse movements & Browsing
        print("6. Performing natural human mouse movements...")
        await dispatch_curved_mouse(start_rect['x'], start_rect['y'], 500, 300, steps=18, duration_ms=450)
        await asyncio.sleep(0.2)
        await dispatch_curved_mouse(500, 300, 470, 110, steps=15, duration_ms=380)
        await asyncio.sleep(0.2)

        # 7. Search Interaction
        print("7. Interacting with Search Bar...")
        search_rect = await get_element_rect("""() => document.querySelector('input[placeholder*="Search"]')""")
        if not search_rect:
            raise RuntimeError("Search input not found!")
        print(f"Search input located at: {search_rect}")
        await click_at(search_rect['x'], search_rect['y'])
        await asyncio.sleep(0.2)

        # Type 'Python'
        search_query = "Python"
        for ch in search_query:
            await call('Input.dispatchKeyEvent', {'type': 'keyDown', 'text': ch, 'unmodifiedText': ch})
            await asyncio.sleep(0.08)
            await call('Input.dispatchKeyEvent', {'type': 'keyUp'})
            await asyncio.sleep(0.12)

        # Press Enter
        print("Submitting search with Enter key...")
        await call('Input.dispatchKeyEvent', {'type': 'rawKeyDown', 'windowsVirtualKeyCode': 13, 'unmodifiedText': '\r', 'text': '\r'})
        await call('Input.dispatchKeyEvent', {'type': 'keyUp', 'windowsVirtualKeyCode': 13})
        await asyncio.sleep(2.0)

        # 8. Open Course Detail Page
        print("8. Opening Course Detail Modal...")
        course_rect = await get_element_rect("""() => {
            const cards = Array.from(document.querySelectorAll('div[class*="group relative bg-white"], div[class*="rounded-2xl border"]'));
            return cards.find(c => c.innerText.includes('Explore') || c.innerText.includes('Course') || c.innerText.includes('Python') || c.innerText.includes('Beginner')) || cards[0];
        }""")
        if not course_rect:
            raise RuntimeError("Course card not found!")
        print(f"Course card located at: {course_rect}")
        await click_at(course_rect['x'], course_rect['y'])
        await asyncio.sleep(2.5)

        # 9. Scroll inside Course Detail Modal
        print("9. Scrolling inside Course Detail modal...")
        modal_rect = await get_element_rect("""() => document.querySelector('div[class*="bg-white rounded-[28px]"], div[class*="overflow-y-auto"]')""")
        mx = modal_rect['x'] if modal_rect else 640
        my = modal_rect['y'] if modal_rect else 450
        for _ in range(4):
            await call('Input.dispatchMouseEvent', {'type': 'mouseWheel', 'x': mx, 'y': my, 'deltaX': 0, 'deltaY': 140})
            await asyncio.sleep(0.15)
        await asyncio.sleep(0.5)

        # 10. Click 'Start Learning' to navigate to Player View
        print("10. Navigating to Player View via 'Start Learning'...")
        start_learn_rect = await get_element_rect("""() => Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Start Learning') || b.innerText.includes('Resume Learning'))""")
        if start_learn_rect:
            print(f"Start Learning button located at: {start_learn_rect}")
            await click_at(start_learn_rect['x'], start_learn_rect['y'])
            await asyncio.sleep(2.5)

            # In Player View, scroll
            print("Interacting inside Lesson Player View...")
            for _ in range(3):
                await call('Input.dispatchMouseEvent', {'type': 'mouseWheel', 'x': 500, 'y': 400, 'deltaX': 0, 'deltaY': 100})
                await asyncio.sleep(0.15)
            await asyncio.sleep(0.5)

            # Navigate back to Catalog
            print("Navigating back to Course Catalog...")
            back_rect = await get_element_rect("""() => Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Back') || b.innerText.includes('Catalog') || b.innerText.includes('Courses'))""")
            if back_rect:
                print(f"Back button located at: {back_rect}")
                await click_at(back_rect['x'], back_rect['y'])
                await asyncio.sleep(2.0)
        else:
            print("Start Learning button not found in modal, closing modal with close button...")
            close_btn_rect = await get_element_rect("""() => document.querySelector('button[aria-label="Close"], div[class*="bg-white rounded-[28px]"] button')""")
            if close_btn_rect:
                await click_at(close_btn_rect['x'], close_btn_rect['y'])
                await asyncio.sleep(1.0)

        # 11. Scroll through Catalog
        print("11. Scrolling through Course Catalog...")
        for _ in range(5):
            await call('Input.dispatchMouseEvent', {'type': 'mouseWheel', 'x': 600, 'y': 400, 'deltaX': 0, 'deltaY': 160})
            await asyncio.sleep(0.15)
        await asyncio.sleep(0.5)

        # 12. Flush telemetry buffer & Wait
        print("12. Forcing telemetry buffer flush...")
        flush_rect = await get_element_rect("""() => document.querySelector('button[title="Force Flush Buffer"]')""")
        if flush_rect:
            await click_at(flush_rect['x'], flush_rect['y'])
        await asyncio.sleep(2.5)

        # 13. End Session & Analyze
        print("13. Ending session via 'End Session & Analyze' button...")
        end_rect = await get_element_rect("""() => Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('End Session') || b.innerText.includes('Analyze'))""")
        if not end_rect:
            raise RuntimeError("End Session & Analyze button not found!")
        print(f"End Session button located at: {end_rect}")
        await click_at(end_rect['x'], end_rect['y'])
        await asyncio.sleep(4.0)

        # 14. Switch to System Matrix tab (Analyst Dashboard)
        print("14. Navigating to System Matrix (Analyst Dashboard) tab...")
        tab_rect = await get_element_rect("""() => Array.from(document.querySelectorAll('button, nav button, nav a')).find(b => b.innerText.includes('System Matrix') || b.innerText.includes('Overview'))""")
        if tab_rect:
            print(f"System Matrix tab located at: {tab_rect}")
            await click_at(tab_rect['x'], tab_rect['y'])
            await asyncio.sleep(3.0)

        listen_task.cancel()
        return active_session_id

try:
    session_id = asyncio.run(run_journey())
    print("\n================ JOURNEY COMPLETE ================")
    print(f"Evaluated Session ID: {session_id}")
finally:
    proc.terminate()
