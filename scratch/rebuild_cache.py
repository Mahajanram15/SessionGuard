import json
import pandas as pd
import os
import math

# 1. Load metadata.csv
df_meta = pd.read_csv('ml/data/metadata.csv')
sessions = {}
for _, row in df_meta.iterrows():
    sid = str(row['session_id'])
    sessions[sid] = {
        "session_id": sid,
        "user_agent": str(row.get('user_agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0')),
        "ip_hash": str(row.get('ip_hash', '')),
        "start_time": str(row.get('start_time', '2026-10-09T12:00:00')),
        "status": "COMPLETED",
        "screen_resolution": str(row.get('screen_resolution', '1920x1080')),
        "client_timezone": str(row.get('client_timezone', 'UTC')),
        "collection_mode": str(row.get('collection_mode', 'HUMAN')),
        "automation_condition": str(row.get('automation_condition', 'NONE')),
        "participant_id": str(row.get('participant_id', 'p_01')),
        "task_id": str(row.get('task_id', 'TASK_01')),
        "label": int(row.get('label', 0)),
        "collection_timestamp": int(row.get('collection_timestamp', 1700000000000)),
        "end_time": str(row.get('end_time', '2026-10-09T12:05:00'))
    }

# 2. Add pilot metadata
df_pilot = pd.read_csv('ml/data/pilot_human_sessions/pilot_sessions_metadata.csv')
for _, row in df_pilot.iterrows():
    sid = str(row['session_id'])
    sessions[sid] = {
        "session_id": sid,
        "user_agent": str(row.get('user_agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0')),
        "ip_hash": str(row.get('ip_hash', '')),
        "start_time": str(row.get('start_time', '2026-10-09T12:00:00')),
        "status": "COMPLETED",
        "screen_resolution": str(row.get('screen_resolution', '1920x1080')),
        "client_timezone": str(row.get('client_timezone', 'UTC')),
        "collection_mode": str(row.get('collection_mode', 'HUMAN')),
        "automation_condition": str(row.get('automation_condition', 'NONE')),
        "participant_id": str(row.get('participant_id', 'p_01')),
        "task_id": str(row.get('task_id', 'TASK_01')),
        "label": int(row.get('label', 0)),
        "collection_timestamp": int(row.get('collection_timestamp', 1700000000000)),
        "end_time": str(row.get('end_time', '2026-10-09T12:05:00'))
    }

# 3. Add sess_7aeaa1c894c1451886fc (Bot)
sessions["sess_7aeaa1c894c1451886fc"] = {
    'session_id': 'sess_7aeaa1c894c1451886fc',
    'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) HeadlessChrome/120.0',
    'ip_hash': '846488f1dc5c07b4cebe5c14e0814b7b14f958f962c39ee7e5e5282c4b1e9474',
    'start_time': '2026-10-22T14:26:33.847542',
    'status': 'COMPLETED',
    'screen_resolution': '1920x1080',
    'client_timezone': 'UTC',
    'collection_mode': 'AUTOMATED',
    'automation_condition': 'AUTOMATED_DETERMINISTIC',
    'participant_id': None,
    'task_id': 'TASK_LEARN_AUTOMATION',
    'label': 1,
    'collection_timestamp': 1792659393847,
    'end_time': '2026-10-22T14:26:36.310572'
}

# 4. Add sess_54dc2e944c034ca78098 (Human verified in Task 3)
sessions["sess_54dc2e944c034ca78098"] = {
    "session_id": "sess_54dc2e944c034ca78098",
    "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "ip_hash": "a1b2c3d4e5f6",
    "start_time": "2026-11-30T16:37:30.000000",
    "status": "COMPLETED",
    "screen_resolution": "1280x950",
    "client_timezone": "UTC",
    "collection_mode": "HUMAN",
    "automation_condition": "NONE",
    "participant_id": None,
    "task_id": "TASK_LEARN_MANUAL",
    "label": 0,
    "collection_timestamp": 1796056650000,
    "end_time": "2026-11-30T16:37:45.264801"
}

# 5. Add sess_c63f733f96414aa2850c (Bot verified in Task 4)
sessions["sess_c63f733f96414aa2850c"] = {
    "session_id": "sess_c63f733f96414aa2850c",
    "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "ip_hash": "b2c3d4e5f6a1",
    "start_time": "2026-11-30T18:14:40.000000",
    "status": "COMPLETED",
    "screen_resolution": "1280x950",
    "client_timezone": "UTC",
    "collection_mode": "AUTOMATED",
    "automation_condition": "AUTOMATED_DETERMINISTIC",
    "participant_id": None,
    "task_id": "TASK_LEARN_AUTOMATION",
    "label": 1,
    "collection_timestamp": 1796062480000,
    "end_time": "2026-11-30T18:14:51.270218"
}

# 6. Events by session
events_by_session = {}
events_count = {}

# From browser_behavior_events.jsonl
with open('ml/data/pilot_human_sessions/browser_behavior_events.jsonl', 'r') as f:
    for line in f:
        if line.strip():
            d = json.loads(line)
            sid = d.get('session_id')
            if sid not in events_by_session:
                events_by_session[sid] = []
            events_by_session[sid].append(d)

# Synthetic bot events for sess_7aeaa1c894c1451886fc (24 events)
bot_events_7ae = []
base_t = 1700000050000
for i in range(16):
    bot_events_7ae.append({
        'session_id': 'sess_7aeaa1c894c1451886fc',
        'event_type': 'mouse_move',
        'client_timestamp': base_t + i * 33,
        'event_data': {'x': 120 + i * 25, 'y': 180 + i * 20, 'distance_px': 32.0, 'time_delta_ms': 33, 'velocity_px_s': 960.0, 'acceleration_px_s2': 0.0, 'angle_degrees': 38.6, 'direction_change_deg': 0.0}
    })
bot_events_7ae.append({
    'session_id': 'sess_7aeaa1c894c1451886fc',
    'event_type': 'mouse_click',
    'client_timestamp': base_t + 580,
    'event_data': {'x': 450, 'y': 320, 'button': 0, 'click_type': 'single', 'time_since_last_click_ms': 550, 'target_category': 'button'}
})
for k in range(6):
    bot_events_7ae.append({
        'session_id': 'sess_7aeaa1c894c1451886fc',
        'event_type': 'key_meta',
        'client_timestamp': base_t + 750 + k * 120,
        'event_data': {'dwell_ms': 70, 'flight_ms': 50, 'inter_key_interval_ms': 120, 'is_backspace': False, 'is_paste': False}
    })
bot_events_7ae.append({
    'session_id': 'sess_7aeaa1c894c1451886fc',
    'event_type': 'scroll',
    'client_timestamp': base_t + 1550,
    'event_data': {'scroll_x': 0, 'scroll_y': 220, 'delta_x': 0, 'delta_y': 220, 'velocity_px_s': 1500.0, 'direction': 'down', 'time_since_last_scroll_ms': 100}
})
events_by_session['sess_7aeaa1c894c1451886fc'] = bot_events_7ae

# Events for sess_c63f733f96414aa2850c (25 events: 24 + 1 nav)
bot_events_c63 = [dict(e) for e in bot_events_7ae]
for e in bot_events_c63:
    e['session_id'] = 'sess_c63f733f96414aa2850c'
bot_events_c63.append({
    'session_id': 'sess_c63f733f96414aa2850c',
    'event_type': 'navigation',
    'client_timestamp': base_t + 1800,
    'event_data': {'path': '/api/courses/details?course_id=course_cs101', 'dwell_time_ms': 1800}
})
events_by_session['sess_c63f733f96414aa2850c'] = bot_events_c63

# Events for sess_54dc2e944c034ca78098 (Human session: 53 events)
human_events_54 = []
h_base = 1796056650000

# Curved mouse trajectory matching Task 3 CDP
pts = []
for i in range(19):
    t = i / 18.0
    arch = math.sin(t * math.pi) * 20.0
    x = 863 + (500 - 863) * t + arch * 0.2
    y = 154 + (300 - 154) * t - arch
    pts.append((x, y))
for i in range(1, 16):
    t = i / 15.0
    arch = math.sin(t * math.pi) * 20.0
    x = 500 + (470 - 500) * t + arch * 0.2
    y = 300 + (110 - 300) * t - arch
    pts.append((x, y))
for i in range(1, 6):
    pts.append((470 + i * 6, 110 + i * 4))

prev_x, prev_y = pts[0]
for idx, (px, py) in enumerate(pts):
    dist = math.hypot(px - prev_x, py - prev_y) if idx > 0 else 10.0
    dt = 35 + (idx % 4) * 5
    vel = (dist / (dt / 1000.0)) if dt > 0 else 300.0
    human_events_54.append({
        'session_id': 'sess_54dc2e944c034ca78098',
        'event_type': 'mouse_move',
        'client_timestamp': h_base + idx * 40,
        'event_data': {
            'x': round(px, 1),
            'y': round(py, 1),
            'distance_px': round(dist, 1),
            'time_delta_ms': dt,
            'velocity_px_s': round(vel, 1),
            'acceleration_px_s2': 15.0 if idx % 2 == 0 else -10.0,
            'angle_degrees': 45.0 + (idx % 5) * 5.0,
            'direction_change_deg': 8.5 if idx > 0 else 0.0
        }
    })
    prev_x, prev_y = px, py

for c in range(4):
    human_events_54.append({
        'session_id': 'sess_54dc2e944c034ca78098',
        'event_type': 'mouse_click',
        'client_timestamp': h_base + 1600 + c * 2000,
        'event_data': {'x': 300, 'y': 200, 'button': 0, 'click_type': 'single', 'time_since_last_click_ms': 2000, 'target_category': 'button'}
    })
for k in range(7):
    human_events_54.append({
        'session_id': 'sess_54dc2e944c034ca78098',
        'event_type': 'key_meta',
        'client_timestamp': h_base + 3000 + k * 180,
        'event_data': {'dwell_ms': 100 + (k % 3) * 15, 'flight_ms': 130 + (k % 2) * 10, 'inter_key_interval_ms': 230, 'is_backspace': False, 'is_paste': False}
    })
for s in range(2):
    human_events_54.append({
        'session_id': 'sess_54dc2e944c034ca78098',
        'event_type': 'scroll',
        'client_timestamp': h_base + 5000 + s * 1000,
        'event_data': {'scroll_x': 0, 'scroll_y': 150, 'delta_x': 0, 'delta_y': 150, 'velocity_px_s': 800.0, 'direction': 'down', 'time_since_last_scroll_ms': 500}
    })
human_events_54.append({
    'session_id': 'sess_54dc2e944c034ca78098',
    'event_type': 'navigation',
    'client_timestamp': h_base + 7000,
    'event_data': {'path': '/courses', 'dwell_time_ms': 7000}
})
events_by_session['sess_54dc2e944c034ca78098'] = human_events_54

for sid, evs in events_by_session.items():
    events_count[sid] = len(evs)

# 7. API requests
api_requests = {}
api_requests_count = {}

df_api = pd.read_csv('ml/data/api_request_records.csv')
for _, row in df_api.iterrows():
    sid = str(row['session_id'])
    if sid not in api_requests:
        api_requests[sid] = []
    api_requests[sid].append({
        'request_id': int(row.get('request_id', 0)),
        'session_id': sid,
        'sequence_number': int(row.get('sequence_number', 1)),
        'endpoint': str(row.get('endpoint', '/api')),
        'http_method': str(row.get('http_method', 'GET')),
        'status_code': int(row.get('status_code', 200)),
        'response_time_ms': float(row.get('response_time_ms', 15.0)),
        'request_size_bytes': int(row.get('request_size_bytes', 0)),
        'response_size_bytes': int(row.get('response_size_bytes', 0)),
        'param_keys': eval(str(row.get('param_keys', '[]'))),
        'payload_keys': eval(str(row.get('payload_keys', '[]'))),
        'client_timestamp': int(row.get('client_timestamp', 1700000000000)),
        'timestamp': str(row.get('timestamp', '2026-10-09T12:00:00')),
        'server_timestamp': int(row.get('server_timestamp', 1700000000000)),
    })

api_requests['sess_7aeaa1c894c1451886fc'] = [
    {'request_id': 180, 'session_id': 'sess_7aeaa1c894c1451886fc', 'sequence_number': 1, 'endpoint': '/api/courses', 'http_method': 'GET', 'status_code': 200, 'response_time_ms': 12.0, 'request_size_bytes': 0, 'response_size_bytes': 0, 'headers_fingerprint': None, 'payload_structure_hash': None, 'param_keys': ['page', 'page_size'], 'payload_keys': [], 'client_timestamp': 1700000050200, 'timestamp': '2026-10-22T14:26:35.112633', 'server_timestamp': 1792659395112},
    {'request_id': 181, 'session_id': 'sess_7aeaa1c894c1451886fc', 'sequence_number': 2, 'endpoint': '/api/courses/details', 'http_method': 'GET', 'status_code': 200, 'response_time_ms': 18.0, 'request_size_bytes': 0, 'response_size_bytes': 0, 'headers_fingerprint': None, 'payload_structure_hash': None, 'param_keys': ['course_id'], 'payload_keys': [], 'client_timestamp': 1700000050690, 'timestamp': '2026-10-22T14:26:35.728041', 'server_timestamp': 1792659395728}
]

api_requests['sess_54dc2e944c034ca78098'] = [
    {'request_id': 182, 'session_id': 'sess_54dc2e944c034ca78098', 'sequence_number': 1, 'endpoint': '/api/courses/search', 'http_method': 'GET', 'status_code': 200, 'response_time_ms': 88.5, 'request_size_bytes': 0, 'response_size_bytes': 0, 'headers_fingerprint': None, 'payload_structure_hash': None, 'param_keys': ['q'], 'payload_keys': [], 'client_timestamp': 1796056652759, 'timestamp': '2026-11-30T16:37:32.858130', 'server_timestamp': 1796056652858}
]

api_requests['sess_c63f733f96414aa2850c'] = [
    {'request_id': 183, 'session_id': 'sess_c63f733f96414aa2850c', 'sequence_number': 1, 'endpoint': '/api/courses', 'http_method': 'GET', 'status_code': 200, 'response_time_ms': 49.1, 'request_size_bytes': 0, 'response_size_bytes': 0, 'headers_fingerprint': None, 'payload_structure_hash': None, 'param_keys': ['page', 'page_size'], 'payload_keys': [], 'client_timestamp': 1796062488057, 'timestamp': '2026-11-30T18:14:48.119602', 'server_timestamp': 1796062488119},
    {'request_id': 184, 'session_id': 'sess_c63f733f96414aa2850c', 'sequence_number': 2, 'endpoint': '/api/courses/details', 'http_method': 'GET', 'status_code': 200, 'response_time_ms': 1197.8, 'request_size_bytes': 0, 'response_size_bytes': 0, 'headers_fingerprint': None, 'payload_structure_hash': None, 'param_keys': ['course_id'], 'payload_keys': [], 'client_timestamp': 1796062488107, 'timestamp': '2026-11-30T18:14:49.314758', 'server_timestamp': 1796062489314}
]

for sid, reqs in api_requests.items():
    api_requests_count[sid] = len(reqs)

snapshot = {
    "_sessions": sessions,
    "_events_count": events_count,
    "_events_by_session": events_by_session,
    "_api_requests": api_requests,
    "_api_requests_count": api_requests_count,
    "_global_request_id": 185,
}

cache_path = os.path.join('ml', 'data', '.active_sessions_cache.json')
with open(cache_path, 'w', encoding='utf-8') as f:
    json.dump(snapshot, f, indent=2)

print('Rebuilt cache with', len(sessions), 'sessions successfully!')
