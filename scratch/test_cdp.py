import asyncio
import json
import urllib.request
import websockets
import subprocess
import tempfile
import os
import time

temp_dir = os.path.join(tempfile.gettempdir(), 'chrome_cdp_test2')
os.makedirs(temp_dir, exist_ok=True)

proc = subprocess.Popen([
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    '--headless=new',
    '--remote-debugging-port=9225',
    f'--user-data-dir={temp_dir}',
    '--window-size=1280,900',
    '--no-first-run',
    '--no-default-browser-check',
    'http://localhost:5173'
])

async def test_page_elements():
    await asyncio.sleep(2)
    targets = json.loads(urllib.request.urlopen('http://localhost:9225/json').read().decode())
    page_target = next(t for t in targets if t['type'] == 'page')
    ws_url = page_target['webSocketDebuggerUrl']
    print(f"Connecting to CDP: {ws_url}")
    
    async with websockets.connect(ws_url) as ws:
        msg_id = 0
        async def call(method, params=None):
            nonlocal msg_id
            msg_id += 1
            await ws.send(json.dumps({'id': msg_id, 'method': method, 'params': params or {}}))
            while True:
                resp = json.loads(await ws.recv())
                if resp.get('id') == msg_id:
                    return resp.get('result')

        # Wait for React to render
        for _ in range(20):
            res = await call('Runtime.evaluate', {
                'expression': 'document.body ? document.body.innerText.includes("Start Manual Session") : false',
                'returnByValue': True
            })
            if res and res.get('result', {}).get('value') is True:
                print('Found Start Manual Session button on page!')
                break
            await asyncio.sleep(0.5)

        # Get element coordinates
        res_box = await call('Runtime.evaluate', {
            'expression': """
                (() => {
                    const btns = Array.from(document.querySelectorAll('button'));
                    const startBtn = btns.find(b => b.innerText.includes('Start Manual Session'));
                    if (!startBtn) return null;
                    const r = startBtn.getBoundingClientRect();
                    return { x: r.left + r.width / 2, y: r.top + r.height / 2, width: r.width, height: r.height, text: startBtn.innerText };
                })()
            """,
            'returnByValue': True
        })
        print('Start button box:', res_box.get('result', {}).get('value'))

try:
    asyncio.run(test_page_elements())
finally:
    proc.terminate()
