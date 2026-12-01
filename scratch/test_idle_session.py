import asyncio
from datetime import datetime, timezone
from backend.app.services.session_service import session_service
from backend.app.schemas.session import SessionStartRequest
from backend.app.schemas.behavior import BehaviorBatchRequest, BehaviorEventItem
from backend.app.services.behavior_evidence_service import behavior_evidence_service
from backend.app.services.risk_service import risk_service

async def run_scenario(name: str, event_count: int, is_bot: bool = False):
    print(f"\n--- Testing Scenario: {name} (Events: {event_count}, is_bot: {is_bot}) ---")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    req = SessionStartRequest(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        client_timestamp=now_ms,
        collection_mode="AUTOMATED" if is_bot else "HUMAN",
        task_id="TASK_LEARN_AUTOMATION" if is_bot else "TASK_LEARN_MANUAL",
    )
    sess_res = await session_service.create_session(req, "127.0.0.1")
    sid = sess_res.session_id

    # Record events if any
    events = []
    for i in range(event_count):
        if is_bot:
            # Robotic movement
            events.append(BehaviorEventItem(
                event_type="mouse_move",
                client_timestamp=now_ms + i * 33,
                event_data={
                    "x": 100 + i * 20,
                    "y": 100 + i * 15,
                    "distance_px": 25.0,
                    "time_delta_ms": 33,
                    "velocity_px_s": 757.0,
                    "acceleration_px_s2": 0.0,
                    "angle_degrees": 36.8,
                    "direction_change_deg": 0.0,
                }
            ))
        else:
            # Natural movement
            events.append(BehaviorEventItem(
                event_type="mouse_move",
                client_timestamp=now_ms + i * (30 + (i % 7) * 5),
                event_data={
                    "x": 100 + i * 12 + (i % 3) * 4,
                    "y": 100 + i * 8 + (i % 5) * 3,
                    "distance_px": 15.0 + (i % 4) * 2,
                    "time_delta_ms": 30 + (i % 7) * 5,
                    "velocity_px_s": 400.0 + (i % 5) * 50,
                    "acceleration_px_s2": 10.0,
                    "angle_degrees": 30.0 + (i % 6) * 5,
                    "direction_change_deg": (i % 4) * 3.0,
                }
            ))
    
    if events:
        batch = BehaviorBatchRequest(session_id=sid, events=events)
        await session_service.record_events(batch)

    # End session
    await session_service.end_session(sid, "COMPLETED")

    eval_res = behavior_evidence_service.evaluate_multi_signal_classification(sid)
    risk_res = await risk_service.get_risk_score(sid)

    print(f"Session ID: {sid}")
    print(f"Classification: {eval_res.get('classification')}")
    print(f"Decision: {eval_res.get('decision')}")
    print(f"Decision Reason: {eval_res.get('decision_reason')}")
    print(f"Integrity Score: {eval_res.get('behavioral_integrity_score')}")
    if risk_res.ml_inference:
        print(f"ML status: {risk_res.ml_inference.status}")
        print(f"ML predicted_class: {risk_res.ml_inference.predicted_class}")
        print(f"ML prob_auto: {risk_res.ml_inference.probability_automated}")

async def main():
    await run_scenario("Manual Idle (0 events)", 0)
    await run_scenario("Manual Short/Barely moved (8 events)", 8)
    await run_scenario("Manual Normal Browsing (45 events)", 45)
    await run_scenario("Synthetic Bot (20 events)", 20, is_bot=True)

if __name__ == "__main__":
    asyncio.run(main())
