"""
End-to-end verification of behavioral evidence and downloadable reports on real historical sessions.
"""

import unittest
from fastapi.testclient import TestClient
from backend.app.main import app

class TestLiveSessionsEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_real_human_session_evidence(self):
        sid = "sess_fabbd10f3c1c40338f16"
        # 1. Features
        r_feat = self.client.get(f"/api/session/{sid}/features")
        self.assertEqual(r_feat.status_code, 200)
        feat_data = r_feat.json()
        self.assertEqual(feat_data["session_id"], sid)
        self.assertEqual(feat_data["total_features_count"], 76)
        self.assertGreater(feat_data["available_features_count"], 0)

        # 2. API calls
        r_api = self.client.get(f"/api/session/{sid}/api-calls")
        self.assertEqual(r_api.status_code, 200)
        api_data = r_api.json()
        self.assertEqual(api_data["session_id"], sid)
        self.assertGreater(api_data["total_calls"], 0)
        self.assertGreater(len(api_data["records"]), 0)
        self.assertEqual(api_data["records"][0]["session_id"], sid)

        # 3. Report JSON
        r_rep = self.client.get(f"/api/session/{sid}/report?format=json")
        self.assertEqual(r_rep.status_code, 200)
        rep_data = r_rep.json()
        self.assertEqual(rep_data["session_id"], sid)
        self.assertIn("generated_at", rep_data)
        self.assertIn("classification", rep_data)
        self.assertIn("behavioral_integrity_score", rep_data)
        self.assertIn("behavioral_evidence", rep_data)
        self.assertIn("multi_signal_scores", rep_data)
        self.assertIn("api_calls", rep_data)
        self.assertIn("features", rep_data)

        # 4. Report Markdown
        r_md = self.client.get(f"/api/session/{sid}/report?format=markdown")
        self.assertEqual(r_md.status_code, 200)
        self.assertIn("text/markdown", r_md.headers["content-type"])
        self.assertIn(f"crosstrace-report-{sid}.md", r_md.headers["content-disposition"])
        self.assertIn("# CrossTrace Behavioral Integrity & Classification Audit Report", r_md.text)

    def test_real_bot_session_evidence(self):
        sid = "sess_7aeaa1c894c1451886fc"
        # 1. Features
        r_feat = self.client.get(f"/api/session/{sid}/features")
        self.assertEqual(r_feat.status_code, 200)
        feat_data = r_feat.json()
        self.assertEqual(feat_data["session_id"], sid)
        self.assertEqual(feat_data["total_features_count"], 76)

        # 2. API calls
        r_api = self.client.get(f"/api/session/{sid}/api-calls")
        self.assertEqual(r_api.status_code, 200)
        api_data = r_api.json()
        self.assertEqual(api_data["session_id"], sid)
        self.assertGreater(api_data["total_calls"], 0)
        self.assertGreater(len(api_data["records"]), 0)

        # 3. Report JSON
        r_rep = self.client.get(f"/api/session/{sid}/report?format=json")
        self.assertEqual(r_rep.status_code, 200)
        rep_data = r_rep.json()
        self.assertEqual(rep_data["session_id"], sid)
        self.assertIn("classification", rep_data)
        self.assertIn("suspicious_observations", rep_data)

        # 4. Report Markdown
        r_md = self.client.get(f"/api/session/{sid}/report?format=markdown")
        self.assertEqual(r_md.status_code, 200)
        self.assertIn("text/markdown", r_md.headers["content-type"])
        self.assertIn(f"crosstrace-report-{sid}.md", r_md.headers["content-disposition"])

if __name__ == "__main__":
    unittest.main()
