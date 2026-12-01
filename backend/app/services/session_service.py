import hashlib
import uuid
import os
import json
import threading
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from backend.app.schemas.session import SessionStartRequest, SessionStartResponse, SessionEndResponse
from backend.app.schemas.behavior import BehaviorBatchRequest, BehaviorBatchResponse
from backend.app.schemas.api_log import ApiRequestCreate, ApiRequestResponse

class SessionService:
    """
    Session Service handling session lifecycle, event ingestion, and labeled dataset collection.
    Supports asynchronous PostgreSQL persistence with transparent in-memory fallback.
    """
    def __init__(self):
        self._lock = threading.Lock()
        # In-memory registry for sessions, events, and API telemetry
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._events_count: Dict[str, int] = {}
        self._events_by_session: Dict[str, List[Dict[str, Any]]] = {}
        self._api_requests: Dict[str, List[Dict[str, Any]]] = {}
        self._api_requests_count: Dict[str, int] = {}
        self._features_by_session: Dict[str, Dict[str, float]] = {}
        self._predictions_by_session: Dict[str, Dict[str, Any]] = {}
        self._global_request_id: int = 0
        self._load_cache()

    def _get_cache_path(self) -> str:
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        return os.path.join(root_dir, "ml", "data", ".active_sessions_cache.json")

    def _load_cache(self) -> None:
        cache_path = self._get_cache_path()
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._sessions = data.get("_sessions", {})
                    self._events_count = data.get("_events_count", {})
                    self._events_by_session = data.get("_events_by_session", {})
                    self._api_requests = data.get("_api_requests", {})
                    self._api_requests_count = data.get("_api_requests_count", {})
                    self._global_request_id = data.get("_global_request_id", 0)
                    if not self._global_request_id and self._api_requests:
                        max_id = 0
                        for reqs in self._api_requests.values():
                            for r in reqs:
                                max_id = max(max_id, r.get("request_id", 0))
                        self._global_request_id = max_id
                    for s in self._sessions.values():
                        if isinstance(s.get("start_time"), str):
                            try:
                                s["start_time"] = datetime.fromisoformat(s["start_time"])
                            except Exception:
                                pass
                        if isinstance(s.get("end_time"), str):
                            try:
                                s["end_time"] = datetime.fromisoformat(s["end_time"])
                            except Exception:
                                pass
            except Exception as e:
                print(f"[SessionService Cache Warning] Failed to load sessions cache: {e}")

    def _save_cache(self) -> None:
        cache_path = self._get_cache_path()
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            serializable_sessions = {}
            for s_id, s in self._sessions.items():
                s_copy = dict(s)
                if isinstance(s_copy.get("start_time"), datetime):
                    s_copy["start_time"] = s_copy["start_time"].isoformat()
                if isinstance(s_copy.get("end_time"), datetime):
                    s_copy["end_time"] = s_copy["end_time"].isoformat()
                serializable_sessions[s_id] = s_copy

            snapshot = {
                "_sessions": serializable_sessions,
                "_events_count": self._events_count,
                "_events_by_session": self._events_by_session,
                "_api_requests": self._api_requests,
                "_api_requests_count": self._api_requests_count,
                "_global_request_id": self._global_request_id,
            }
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2)
        except Exception as e:
            print(f"[SessionService Cache Warning] Failed to save sessions cache: {e}")

    def generate_session_id(self) -> str:
        return f"sess_{uuid.uuid4().hex[:20]}"

    def hash_ip(self, ip: str) -> str:
        return hashlib.sha256(ip.encode("utf-8")).hexdigest()

    async def create_session(
        self,
        req: SessionStartRequest,
        client_ip: str,
        db: Optional[Any] = None
    ) -> SessionStartResponse:
        session_id = self.generate_session_id()
        now = datetime.now(timezone.utc)
        ip_hash_val = self.hash_ip(client_ip)

        collection_mode = req.collection_mode or "UNSPECIFIED"
        if req.execution_scenario and req.execution_scenario.strip():
            execution_scenario = req.execution_scenario.strip()
        elif collection_mode == "HUMAN":
            execution_scenario = "Manual Session"
        elif collection_mode == "AUTOMATED":
            execution_scenario = "Synthetic Bot"
        else:
            execution_scenario = "Unknown"

        task_id = req.task_id or "TASK_01"
        auto_cond = req.automation_condition or ("AUTOMATED_DETERMINISTIC" if collection_mode == "AUTOMATED" else "NONE")
        participant_id = req.participant_id

        # Explicit label assignment based on authoritative collection mode
        label = req.label
        if label is None:
            if collection_mode == "HUMAN":
                label = 0
            elif collection_mode == "AUTOMATED":
                label = 1

        # In-memory record
        self._sessions[session_id] = {
            "session_id": session_id,
            "user_agent": req.user_agent,
            "ip_hash": ip_hash_val,
            "start_time": now,
            "status": "ACTIVE",
            "screen_resolution": req.screen_resolution,
            "client_timezone": req.client_timezone,
            "collection_mode": collection_mode,
            "execution_scenario": execution_scenario,
            "automation_condition": auto_cond,
            "participant_id": participant_id,
            "task_id": task_id,
            "label": label,
            "collection_timestamp": int(now.timestamp() * 1000),
        }
        self._events_count[session_id] = 0
        self._events_by_session[session_id] = []
        self._api_requests[session_id] = []
        self._api_requests_count[session_id] = 0
        self._save_cache()

        # PostgreSQL persistence if DB session is active
        if db is not None:
            try:
                from backend.app.models.session import SessionModel
                db_session = SessionModel(
                    session_id=session_id,
                    user_agent=req.user_agent,
                    ip_hash=ip_hash_val,
                    start_time=now,
                    status="ACTIVE",
                    created_at=now,
                    updated_at=now,
                )
                db.add(db_session)
                await db.commit()
            except Exception as e:
                await db.rollback()
                print(f"[SessionService DB Warning] Could not persist session to PostgreSQL: {e}")

        return SessionStartResponse(
            session_id=session_id,
            status="ACTIVE",
            start_time=now,
        )

    async def record_events(
        self,
        req: BehaviorBatchRequest,
        db: Optional[Any] = None
    ) -> BehaviorBatchResponse:
        session_id = req.session_id
        now = datetime.now(timezone.utc)

        if session_id not in self._sessions:
            return BehaviorBatchResponse(
                session_id=session_id,
                processed_events=0,
                status="DISCARDED_UNKNOWN_SESSION",
            )

        session = self._sessions[session_id]
        if session.get("status") != "ACTIVE":
            return BehaviorBatchResponse(
                session_id=session_id,
                processed_events=0,
                status="DISCARDED_SESSION_COMPLETED",
            )

        # ----------------------------------------------------------------------
        # Strict Telemetry Privacy & Keystroke Validation Boundary
        # Validates BEFORE in-memory buffer append or database persistence.
        # ----------------------------------------------------------------------
        from ml.data.privacy_validator import validate_event_privacy
        raw_events = [ev.model_dump() if hasattr(ev, "model_dump") else ev.dict() for ev in req.events]
        for idx, ev_dict in enumerate(raw_events):
            validate_event_privacy(ev_dict, event_index=idx)

        self._events_by_session[session_id].extend(raw_events)

        count = len(req.events)
        self._events_count[session_id] = self._events_count.get(session_id, 0) + count
        self._save_cache()

        # PostgreSQL batch insert if DB is active
        if db is not None:
            try:
                from backend.app.models.behavior import BehaviorEventModel
                event_records = [
                    BehaviorEventModel(
                        session_id=session_id,
                        event_type=ev.event_type,
                        client_timestamp=ev.client_timestamp,
                        server_timestamp=now,
                        event_data=ev.event_data,
                    )
                    for ev in req.events
                ]
                db.add_all(event_records)
                await db.commit()
            except Exception as e:
                await db.rollback()
                print(f"[SessionService DB Warning] Could not persist events to PostgreSQL: {e}")

        return BehaviorBatchResponse(
            session_id=session_id,
            processed_events=count,
            status="INGESTED",
        )

    async def record_api_request(
        self,
        req: ApiRequestCreate,
        db: Optional[Any] = None
    ) -> ApiRequestResponse:
        session_id = req.session_id
        now = datetime.now(timezone.utc)

        with self._lock:
            if session_id not in self._sessions:
                return ApiRequestResponse(
                    request_id=0,
                    session_id=session_id,
                    status="DISCARDED_UNKNOWN_SESSION",
                    sequence_number=0,
                )

            session = self._sessions[session_id]
            if session.get("status") != "ACTIVE":
                return ApiRequestResponse(
                    request_id=0,
                    session_id=session_id,
                    status="DISCARDED_SESSION_COMPLETED",
                    sequence_number=0,
                )

            self._global_request_id += 1
            request_id = self._global_request_id
            current_seq = self._api_requests_count.get(session_id, 0) + 1
            self._api_requests_count[session_id] = current_seq

            client_ts = req.client_timestamp
            server_ts = int(now.timestamp() * 1000)

            record = {
                "request_id": request_id,
                "session_id": session_id,
                "sequence_number": current_seq,
                "endpoint": req.endpoint,
                "http_method": req.http_method,
                "status_code": req.status_code,
                "response_time_ms": req.response_time_ms,
                "request_size_bytes": req.request_size_bytes or 0,
                "response_size_bytes": req.response_size_bytes or 0,
                "headers_fingerprint": req.headers_fingerprint,
                "payload_structure_hash": req.payload_structure_hash,
                "param_keys": req.param_keys or [],
                "payload_keys": req.payload_keys or [],
                "client_timestamp": client_ts,
                "timestamp": now.isoformat(),
                "server_timestamp": server_ts,
            }

            if session_id not in self._api_requests:
                self._api_requests[session_id] = []
            self._api_requests[session_id].append(record)
            self._save_cache()

        # PostgreSQL persistence if DB session is active
        if db is not None:
            try:
                from backend.app.models.api_log import ApiRequestModel
                db_record = ApiRequestModel(
                    session_id=session_id,
                    sequence_number=current_seq,
                    endpoint=req.endpoint,
                    http_method=req.http_method,
                    status_code=req.status_code,
                    response_time_ms=req.response_time_ms,
                    request_size_bytes=req.request_size_bytes or 0,
                    response_size_bytes=req.response_size_bytes or 0,
                    headers_fingerprint=req.headers_fingerprint,
                    payload_structure_hash=req.payload_structure_hash,
                    param_keys=req.param_keys or [],
                    payload_keys=req.payload_keys or [],
                    client_timestamp=client_ts,
                    timestamp=now,
                )
                db.add(db_record)
                await db.commit()
                await db.refresh(db_record)
                request_id = db_record.request_id
            except Exception as e:
                await db.rollback()
                print(f"[SessionService DB Warning] Could not persist API request to PostgreSQL: {e}")

        return ApiRequestResponse(
            request_id=request_id,
            session_id=session_id,
            status="RECORDED",
            sequence_number=current_seq,
        )

    async def end_session(
        self,
        session_id: str,
        end_reason: str = "USER_EXIT",
        collection_mode: Optional[str] = None,
        execution_scenario: Optional[str] = None,
        automation_condition: Optional[str] = None,
        participant_id: Optional[str] = None,
        task_id: Optional[str] = None,
        label: Optional[int] = None,
        db: Optional[Any] = None
    ) -> SessionEndResponse:
        session = self._sessions.get(session_id)
        now = datetime.now(timezone.utc)

        if session:
            start_time = session.get("start_time", now)
            if isinstance(start_time, datetime) and start_time.tzinfo is None:
                start_time = start_time.replace(tzinfo=timezone.utc)
            duration = max(0.0, (now - start_time).total_seconds())
            session["status"] = "COMPLETED"
            session["end_time"] = now

            if collection_mode:
                session["collection_mode"] = collection_mode
            if execution_scenario and execution_scenario.strip():
                session["execution_scenario"] = execution_scenario.strip()
            elif collection_mode == "HUMAN" and not session.get("execution_scenario"):
                session["execution_scenario"] = "Manual Session"
            elif collection_mode == "AUTOMATED" and not session.get("execution_scenario"):
                session["execution_scenario"] = "Synthetic Bot"
            if automation_condition:
                session["automation_condition"] = automation_condition
            if participant_id:
                session["participant_id"] = participant_id
            if task_id:
                session["task_id"] = task_id
            if label is not None:
                session["label"] = label
            elif session.get("collection_mode") == "HUMAN":
                session["label"] = 0
            elif session.get("collection_mode") == "AUTOMATED":
                session["label"] = 1

            events_count = self._events_count.get(session_id, 0)
            self._save_cache()
        else:
            duration = 0.0
            events_count = 0

        # Trigger feature extraction and persistence
        events = self._events_by_session.get(session_id, [])
        feature_vector: Optional[Dict[str, float]] = None
        ml_inference_detail = None
        integrity_score = 0.15

        if events:
            try:
                from backend.app.services.feature_engineering import feature_engineering_service
                feature_vector = await feature_engineering_service.compute_and_save_features(session_id, events, db=db)
                if feature_vector:
                    self._features_by_session[session_id] = feature_vector
            except Exception as e:
                print(f"[SessionService Feature Warning] Extraction error: {e}")

        # Trigger genuine ML model inference if features are available and session has events
        if feature_vector and len(events) >= 5:
            try:
                from backend.app.services.ml_inference_service import ml_inference_service
                from backend.app.schemas.risk import ModelInferenceDetail

                pred_res = ml_inference_service.predict_from_feature_dict(feature_vector)
                if pred_res.get("status") == "success":
                    self._predictions_by_session[session_id] = pred_res
                    session = self._sessions.get(session_id)
                    if session:
                        session["ml_prediction"] = pred_res
                    ml_inference_detail = ModelInferenceDetail(
                        status="available",
                        active_model=pred_res.get("active_model", "experiment_a"),
                        score_label=pred_res.get("score_label", "Uncalibrated Model Score"),
                        model_version=pred_res.get("model_version"),
                        model_type=pred_res.get("model_type"),
                        predicted_class=pred_res.get("predicted_class"),
                        predicted_label=pred_res.get("predicted_label"),
                        probability_automated=pred_res.get("probability_automated"),
                        probability_human=pred_res.get("probability_human"),
                        decision_threshold=pred_res.get("decision_threshold", 0.50),
                        explanation_note=pred_res.get("demonstration_note"),
                    )
            except Exception as e:
                print(f"[SessionService ML Warning] Inference error: {e}")

        # Compute authoritative multi-signal integrity score and decision
        try:
            from backend.app.services.behavior_evidence_service import behavior_evidence_service
            eval_data = behavior_evidence_service.evaluate_multi_signal_classification(session_id)
            integrity_score = eval_data.get("behavioral_integrity_score", 0.15)
            session = self._sessions.get(session_id)
            if session:
                session["integrity_score"] = integrity_score
                session["classification"] = eval_data.get("classification")
                session["decision"] = eval_data.get("decision")
                session["decision_reason"] = eval_data.get("decision_reason")
        except Exception as e:
            print(f"[SessionService MultiSignal Warning] Multi-signal evaluation error: {e}")

        if db is not None:
            try:
                from sqlalchemy import select
                from backend.app.models.session import SessionModel
                stmt = select(SessionModel).where(SessionModel.session_id == session_id)
                res = await db.execute(stmt)
                db_sess = res.scalar_one_or_none()
                if db_sess:
                    db_sess.status = "COMPLETED"
                    db_sess.end_time = now
                    db_sess.updated_at = now
                    await db.commit()
            except Exception as e:
                await db.rollback()
                print(f"[SessionService DB Warning] Could not update session in PostgreSQL: {e}")

        return SessionEndResponse(
            session_id=session_id,
            status="COMPLETED",
            duration_seconds=round(duration, 2),
            total_events_captured=events_count,
            final_integrity_score=integrity_score,
            ml_inference=ml_inference_detail,
        )

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        return self._sessions.get(session_id)

    def get_session_features(self, session_id: str) -> Optional[Dict[str, float]]:
        """Returns cached features or computes on-the-fly from recorded events."""
        if session_id in self._features_by_session:
            return self._features_by_session[session_id]
        events = self._events_by_session.get(session_id, [])
        if events:
            try:
                from backend.app.services.feature_engineering import feature_engineering_service
                feat = feature_engineering_service.extract_features(events)
                if feat:
                    self._features_by_session[session_id] = feat
                    return feat
            except Exception as e:
                print(f"[SessionService Feature Warning] Dynamic extraction error: {e}")
        return None

    def get_session_prediction(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Returns cached ML prediction or triggers on-demand inference if features exist."""
        if session_id in self._predictions_by_session:
            return self._predictions_by_session[session_id]
        session = self._sessions.get(session_id)
        if session and "ml_prediction" in session:
            return session["ml_prediction"]

        features = self.get_session_features(session_id)
        events = self._events_by_session.get(session_id, [])
        if features and len(events) >= 5:
            try:
                from backend.app.services.ml_inference_service import ml_inference_service
                if ml_inference_service.is_ready:
                    pred = ml_inference_service.predict_from_feature_dict(features)
                    if pred.get("status") == "success":
                        self._predictions_by_session[session_id] = pred
                        if session:
                            session["ml_prediction"] = pred
                        return pred
            except Exception as e:
                print(f"[SessionService ML Warning] Dynamic inference error: {e}")
        return None

    def get_all_sessions(self) -> Dict[str, Dict[str, Any]]:
        return self._sessions

    def get_session_events(self, session_id: str) -> List[Dict[str, Any]]:
        return self._events_by_session.get(session_id, [])

    def get_all_session_events(self) -> Dict[str, List[Dict[str, Any]]]:
        return self._events_by_session

    def get_session_api_requests(self, session_id: str) -> List[Dict[str, Any]]:
        return self._api_requests.get(session_id, [])

    def get_all_api_requests(self) -> Dict[str, List[Dict[str, Any]]]:
        return self._api_requests

    def get_api_requests_count(self, session_id: Optional[str] = None) -> int:
        if session_id:
            return self._api_requests_count.get(session_id, 0)
        return sum(self._api_requests_count.values())

    def get_dataset_summary(self) -> Dict[str, Any]:
        """
        Summarizes current in-memory collection statistics (human vs automated, tasks, conditions).
        """
        human_count = 0
        auto_count = 0
        task_dist: Dict[str, int] = {}
        cond_dist: Dict[str, int] = {}
        participants = set()

        for s in self._sessions.values():
            mode = s.get("collection_mode", "UNSPECIFIED")
            task = s.get("task_id", "TASK_01")
            cond = s.get("automation_condition", "NONE")
            p_id = s.get("participant_id")
            if p_id:
                participants.add(p_id)

            task_dist[task] = task_dist.get(task, 0) + 1
            cond_dist[cond] = cond_dist.get(cond, 0) + 1

            if mode == "HUMAN" or s.get("label") == 0:
                human_count += 1
            elif mode == "AUTOMATED" or s.get("label") == 1:
                auto_count += 1

        return {
            "total_sessions": len(self._sessions),
            "human_sessions": human_count,
            "automated_sessions": auto_count,
            "sessions_by_task": task_dist,
            "sessions_by_condition": cond_dist,
            "unique_participants": len(participants),
            "is_balanced": abs(human_count - auto_count) <= max(2, int(0.2 * max(human_count, auto_count, 1)))
        }

    def export_api_requests(self, output_dir: str = "ml/data") -> str:
        """
        Exports in-memory collected API telemetry records to output_dir/api_request_records.csv.
        """
        import pandas as pd
        os.makedirs(output_dir, exist_ok=True)
        export_path = os.path.join(output_dir, "api_request_records.csv")

        columns = [
            "session_id",
            "task_id",
            "sequence_number",
            "http_method",
            "endpoint",
            "status_code",
            "response_time_ms",
            "request_size_bytes",
            "response_size_bytes",
            "param_keys",
            "payload_keys",
            "headers_fingerprint",
            "payload_structure_hash",
            "client_timestamp",
            "server_timestamp",
        ]

        rows = []
        with self._lock:
            for s_id, reqs in self._api_requests.items():
                session_meta = self._sessions.get(s_id, {})
                task_id = session_meta.get("task_id", "")
                for r in reqs:
                    param_keys_val = r.get("param_keys")
                    if isinstance(param_keys_val, (list, tuple, dict)):
                        param_keys_val = json.dumps(param_keys_val)
                    elif param_keys_val is not None:
                        param_keys_val = str(param_keys_val)
                    else:
                        param_keys_val = "[]"

                    payload_keys_val = r.get("payload_keys")
                    if isinstance(payload_keys_val, (list, tuple, dict)):
                        payload_keys_val = json.dumps(payload_keys_val)
                    elif payload_keys_val is not None:
                        payload_keys_val = str(payload_keys_val)
                    else:
                        payload_keys_val = "[]"

                    row = {
                        "session_id": s_id,
                        "task_id": task_id,
                        "sequence_number": r.get("sequence_number", 0),
                        "http_method": r.get("http_method", ""),
                        "endpoint": r.get("endpoint", ""),
                        "status_code": r.get("status_code", 0),
                        "response_time_ms": float(r.get("response_time_ms", 0.0)),
                        "request_size_bytes": int(r.get("request_size_bytes", 0) or 0),
                        "response_size_bytes": int(r.get("response_size_bytes", 0) or 0),
                        "param_keys": param_keys_val,
                        "payload_keys": payload_keys_val,
                        "headers_fingerprint": r.get("headers_fingerprint") or "",
                        "payload_structure_hash": r.get("payload_structure_hash") or "",
                        "client_timestamp": int(r.get("client_timestamp", 0) or 0),
                        "server_timestamp": int(r.get("server_timestamp", 0) or 0),
                    }
                    rows.append(row)

        if rows:
            rows.sort(key=lambda x: (x["session_id"], x["sequence_number"]))
            df = pd.DataFrame(rows, columns=columns)
        else:
            df = pd.DataFrame(columns=columns)

        df.to_csv(export_path, index=False)
        return export_path

    def export_dataset(self, output_dir: str = "ml/data") -> Dict[str, Any]:
        """
        Exports in-memory collected sessions to ml/data/features.csv, ml/data/metadata.csv,
        and ml/data/api_request_records.csv.
        """
        from ml.features.pipeline import DatasetPipeline
        pipeline = DatasetPipeline()
        sessions_events = self.get_all_session_events()
        metadata = {
            s_id: {
                "session_id": s_id,
                "collection_mode": s.get("collection_mode", "UNSPECIFIED"),
                "automation_condition": s.get("automation_condition", "AUTOMATED_DETERMINISTIC" if s.get("collection_mode") == "AUTOMATED" else "NONE"),
                "participant_id": s.get("participant_id"),
                "task_id": s.get("task_id", "TASK_01"),
                "collection_timestamp": s.get("collection_timestamp", 0),
                "label": s.get("label"),
                "status": s.get("status"),
            }
            for s_id, s in self._sessions.items()
        }

        features_df, metadata_df, report = pipeline.process_sessions(sessions_events, metadata)
        paths = pipeline.export_dataset(features_df, metadata_df, output_dir=output_dir)

        api_records_path = self.export_api_requests(output_dir=output_dir)
        paths["api_request_records_csv"] = api_records_path

        return {
            "paths": paths,
            "report": report,
            "usable_sessions": len(features_df),
            "total_api_requests_exported": self.get_api_requests_count(),
        }

    def export_phase2_development_dataset(
        self,
        output_dir: str = os.path.join("ml", "data", "phase2_development")
    ) -> Dict[str, Any]:
        """
        Exports Phase 2 development sessions exclusively into ml/data/phase2_development/,
        guaranteeing strict isolation from the Phase 1 protected baseline datasets in ml/data/.
        Uses canonical path resolution to strictly reject relative traversals, symlinks,
        or any target outside the authorized Phase 2 development directory.
        """
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        authorized_dir = os.path.realpath(os.path.abspath(os.path.join(root_dir, "ml", "data", "phase2_development")))
        protected_baseline_dir = os.path.realpath(os.path.abspath(os.path.join(root_dir, "ml", "data")))

        # Canonical path resolution
        target = output_dir if os.path.isabs(output_dir) else os.path.join(root_dir, output_dir)
        resolved_dir = os.path.realpath(os.path.abspath(target))

        # 1. Reject any path that resolves directly to the protected baseline directory
        if os.path.normcase(resolved_dir) == os.path.normcase(protected_baseline_dir):
            raise ValueError(
                f"Security violation: Phase 2 development export resolves to protected baseline directory '{resolved_dir}'!"
            )

        # 2. Reject any path outside the authorized Phase 2 development directory
        try:
            common = os.path.commonpath([resolved_dir, authorized_dir])
            if os.path.normcase(common) != os.path.normcase(authorized_dir):
                raise ValueError(
                    f"Security violation: Phase 2 development export must be contained strictly within '{authorized_dir}', got '{resolved_dir}'!"
                )
        except ValueError as e:
            raise ValueError(
                f"Security violation: Invalid path or path outside authorized directory: {e}"
            )

        return self.export_dataset(output_dir=resolved_dir)

session_service = SessionService()
