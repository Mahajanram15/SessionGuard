import urllib.request
import json

sid = 'sess_54dc2e944c034ca78098'

def get_json(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read().decode())

def get_text(url):
    with urllib.request.urlopen(url) as r:
        return r.read().decode('utf-8')

print('--- FEATURES ---')
feat = get_json(f'http://localhost:8000/api/session/{sid}/features')
print('Session ID:', feat.get('session_id'))
print('Total features count:', feat.get('total_features_count'))
print('Available features count:', feat.get('available_features_count'))
for f in feat.get('features', []):
    if any(k in f.get('key', '') for k in ['mouse', 'click', 'scroll', 'key', 'velocity', 'accel', 'pause']):
        print(f"  {f.get('key')}: {f.get('value')} ({f.get('unit')})")

print('\n--- API CALLS ---')
apis = get_json(f'http://localhost:8000/api/session/{sid}/api-calls')
print('Total calls:', apis.get('total_calls'))
print('Records count:', len(apis.get('records', [])))
for r in apis.get('records', []):
    print(f"  Endpoint: {r.get('endpoint')}, Method: {r.get('http_method')}, Status: {r.get('status_code')}, Response time: {r.get('response_time_ms')}ms, Client TS: {r.get('client_timestamp')}")

print('\n--- RISK EVALUATION ---')
risk = get_json(f'http://localhost:8000/api/risk/{sid}')
print('Behavioral integrity score:', risk.get('behavioral_integrity_score'))
print('Decision:', json.dumps(risk.get('decision'), indent=2))
print('Signals:', json.dumps(risk.get('signals'), indent=2))
print('ML Inference:', json.dumps(risk.get('ml_inference'), indent=2))

print('\n--- EXPLANATION ---')
expl = get_json(f'http://localhost:8000/api/explanation/{sid}')
print('Classification:', expl.get('classification'))
print('SHAP contributions count:', len(expl.get('shap_contributions', [])))
for c in expl.get('shap_contributions', [])[:5]:
    print(f"  Feature: {c.get('feature_name')}, SHAP: {c.get('shap_value')}, Description: {c.get('description')}")

print('\n--- DASHBOARD STATS ---')
stats = get_json('http://localhost:8000/api/dashboard/stats')
print('Fleet total:', stats.get('total_sessions'), 'Active:', stats.get('active_sessions'), 'Avg risk:', stats.get('average_risk_score'))
match = [s for s in stats.get('recent_flagged_sessions', []) if s.get('session_id') == sid]
print('Found in recent_flagged_sessions:', json.dumps(match, indent=2))

print('\n--- REPORT MARKDOWN ---')
req = urllib.request.Request(f'http://localhost:8000/api/session/{sid}/report?format=markdown')
with urllib.request.urlopen(req) as resp:
    md_text = resp.read().decode('utf-8')
    print('Content-Type:', resp.headers.get('Content-Type'))
    print('Content-Disposition:', resp.headers.get('Content-Disposition'))
    print('Report length (chars):', len(md_text))
    print('\n--- REPORT PREVIEW (first 600 chars) ---\n')
    print(md_text[:600])

# Save report markdown to scratch file for reference
with open('scratch/live_session_report.md', 'w', encoding='utf-8') as f:
    f.write(md_text)
print("\nFull markdown report saved to scratch/live_session_report.md")
