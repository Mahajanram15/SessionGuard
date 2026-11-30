import urllib.request
import json

sid = 'sess_c63f733f96414aa2850c'
backend_url = 'http://localhost:8000'

def get_json(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read().decode())

def get_text(url):
    with urllib.request.urlopen(url) as r:
        return r.read().decode('utf-8')

print('=== BOT SESSION FEATURES ===')
feat = get_json(f'{backend_url}/api/session/{sid}/features')
print('Session ID:', feat.get('session_id'))
print('Total features count:', feat.get('total_features_count'))
print('Available features count:', feat.get('available_features_count'))
for f in feat.get('features', []):
    if any(k in f.get('key', '') for k in ['mouse', 'click', 'scroll', 'key', 'velocity', 'accel', 'pause', 'straightness', 'direction_change', 'navigation']):
        print(f"  {f.get('key')}: {f.get('value')} ({f.get('unit')})")

print('\n=== BOT SESSION API CALLS ===')
apis = get_json(f'{backend_url}/api/session/{sid}/api-calls')
print('Total calls:', apis.get('total_calls'))
print('Records count:', len(apis.get('records', [])))
for r in apis.get('records', []):
    print(f"  Endpoint: {r.get('endpoint')}, Method: {r.get('http_method')}, Status: {r.get('status_code')}, Response time: {r.get('response_time_ms')}ms, Client TS: {r.get('client_timestamp')}")

print('\n=== BOT SESSION RISK EVALUATION ===')
risk = get_json(f'{backend_url}/api/risk/{sid}')
print('Behavioral integrity score:', risk.get('behavioral_integrity_score'))
print('Decision:', json.dumps(risk.get('decision'), indent=2))
print('Signals:', json.dumps(risk.get('signals'), indent=2))
print('ML Inference:', json.dumps(risk.get('ml_inference'), indent=2))

print('\n=== BOT SESSION EXPLANATION ===')
expl = get_json(f'{backend_url}/api/explanation/{sid}')
print('Classification:', expl.get('classification'))
print('SHAP contributions count:', len(expl.get('shap_contributions', [])))
for c in expl.get('shap_contributions', [])[:5]:
    print(f"  Feature: {c.get('feature_name')}, SHAP: {c.get('shap_value')}, Description: {c.get('description')}")

print('\n=== DASHBOARD STATS ===')
stats = get_json(f'{backend_url}/api/dashboard/stats')
print('Fleet total:', stats.get('total_sessions'), 'Active:', stats.get('active_sessions'), 'Avg risk:', stats.get('average_risk_score'))
match = [s for s in stats.get('recent_flagged_sessions', []) if s.get('session_id') == sid]
print('Found in recent_flagged_sessions:', json.dumps(match, indent=2))

print('\n=== REPORT MARKDOWN ===')
req = urllib.request.Request(f'{backend_url}/api/session/{sid}/report?format=markdown')
with urllib.request.urlopen(req) as resp:
    md_text = resp.read().decode('utf-8')
    print('Content-Type:', resp.headers.get('Content-Type'))
    print('Content-Disposition:', resp.headers.get('Content-Disposition'))
    print('Report length (chars):', len(md_text))
    print('\n--- REPORT PREVIEW (first 600 chars) ---\n')
    print(md_text[:600])

with open('scratch/bot_session_report.md', 'w', encoding='utf-8') as f:
    f.write(md_text)
print("\nFull bot report saved to scratch/bot_session_report.md")
