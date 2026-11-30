import urllib.request
import json

def get_json(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read().decode())

print('=== 1. DASHBOARD STATS ===')
dash = get_json('http://localhost:8000/api/dashboard/stats')
print('Total sessions:', dash['total_sessions'], 'Active:', dash['active_sessions'], 'Avg risk:', dash['average_risk_score'])
print('Decision distribution:', dash['decision_distribution'])
print('Recent flagged sessions count:', len(dash['recent_flagged_sessions']))
for s in dash['recent_flagged_sessions'][:5]:
    print(f"  {s['session_id']}: score={s['risk_score']}, dec={s['decision']}, reason={s['primary_reason'][:60]}")

print('\n=== 2. HUMAN SESSION RISK & DASHBOARD MATCH ===')
h_risk = get_json('http://localhost:8000/api/risk/sess_54dc2e944c034ca78098')
print('Human risk score:', h_risk['behavioral_integrity_score'])
print('Human decision:', h_risk['decision'])

print('\n=== 3. BOT SESSION RISK & DASHBOARD MATCH ===')
b_risk = get_json('http://localhost:8000/api/risk/sess_c63f733f96414aa2850c')
print('Bot risk score:', b_risk['behavioral_integrity_score'])
print('Bot decision:', b_risk['decision'])

print('\n=== 4. BOT EXPLANATION SUSPICIOUS OBSERVATIONS ===')
b_expl = get_json('http://localhost:8000/api/explanation/sess_c63f733f96414aa2850c')
for obs in b_expl.get('suspicious_observations', []):
    print('  Observation:', obs)

print('\n=== 5. BOT REPORT MARKDOWN PREVIEW ===')
req = urllib.request.Request('http://localhost:8000/api/session/sess_c63f733f96414aa2850c/report?format=markdown')
with urllib.request.urlopen(req) as resp:
    md_text = resp.read().decode('utf-8')
    for line in md_text.split('\n')[:15]:
        print(line)
