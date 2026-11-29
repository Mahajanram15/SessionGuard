"""
Automated functional audit script for CrossTrace session evidence, API telemetry, and report fidelity.
"""

import unittest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.services.session_service import session_service

class TestAuditVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_audit_human_and_bot_reports(self):
        human_sid = "sess_fabbd10f3c1c40338f16"
        bot_sid = "sess_7aeaa1c894c1451886fc"

        for sid, expected_mode in [(human_sid, "HUMAN"), (bot_sid, "AUTOMATED")]:
            with self.subTest(session_id=sid):
                # 1. Fetch JSON report
                r_json = self.client.get(f"/api/session/{sid}/report?format=json")
                self.assertEqual(r_json.status_code, 200)
                rep = r_json.json()

                # 2. Fetch API endpoint
                r_api = self.client.get(f"/api/session/{sid}/api-calls")
                self.assertEqual(r_api.status_code, 200)
                api_calls_data = r_api.json()

                # 3. Fetch Features endpoint
                r_feat = self.client.get(f"/api/session/{sid}/features")
                self.assertEqual(r_feat.status_code, 200)
                features_data = r_feat.json()

                # Session Isolation
                self.assertEqual(rep["session_id"], sid)
                for rec in rep["api_calls"]["records"]:
                    self.assertEqual(rec["session_id"], sid)

                # 76 features representation
                self.assertEqual(len(rep["features"]), 76)
                self.assertEqual(features_data["total_features_count"], 76)

                # Unavailable features check
                unavail_rep = [f["key"] for f in rep["features"] if not f["is_available"]]
                unavail_direct = [f["key"] for f in features_data["features"] if not f["is_available"]]
                self.assertEqual(unavail_rep, unavail_direct)
                for f in rep["features"]:
                    if not f["is_available"]:
                        self.assertIsNone(f["value"], f"Feature {f['key']} marked unavailable but has value {f['value']}")

                # API records match API endpoint
                self.assertEqual(rep["api_calls"]["total_calls"], api_calls_data["total_calls"])
                self.assertEqual(len(rep["api_calls"]["records"]), len(api_calls_data["records"]))
                for i in range(len(rep["api_calls"]["records"])):
                    self.assertEqual(rep["api_calls"]["records"][i]["endpoint"], api_calls_data["records"][i]["endpoint"])
                    self.assertEqual(rep["api_calls"]["records"][i]["status_code"], api_calls_data["records"][i]["status_code"])
                    self.assertEqual(rep["api_calls"]["records"][i]["response_time_ms"], api_calls_data["records"][i]["response_time_ms"])

                # Raw stored data match
                stored_reqs = session_service.get_session_api_requests(sid)
                self.assertEqual(len(stored_reqs), rep["api_calls"]["total_calls"])

                # Markdown report checks
                r_md = self.client.get(f"/api/session/{sid}/report?format=markdown")
                self.assertEqual(r_md.status_code, 200)
                md_text = r_md.text
                self.assertIn(sid, md_text)
                self.assertIn(f"crosstrace-report-{sid}.md", r_md.headers["content-disposition"])
                self.assertIn("Zero-Payload", md_text)
                self.assertIn("Complete Behavioral Feature Vector", md_text)

if __name__ == "__main__":
    unittest.main()
