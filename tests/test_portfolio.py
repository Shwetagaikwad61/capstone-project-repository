import unittest

from fastapi.testclient import TestClient

from app.main import app


class PortfolioTests(unittest.TestCase):
    def test_profiles(self):
        client = TestClient(app)
        for profile, ids in enumerate(
            [[71, 58, 56, 46, 6], [42, 68, 10, 8, 59], [1, 11, 12, 13, 14]], 1
        ):
            self.assertEqual(client.get(f"/recommendations/{profile}").json(), ids)
        self.assertEqual(client.get("/recommendations/4").status_code, 404)

    def test_aggregates(self):
        data = TestClient(app).get("/insights").json()
        self.assertEqual(len(data["city"]), 5)
        self.assertEqual(data["weather"]["heavy_rain"], 65.65)
        self.assertEqual(data["monthly"]["2026-01"], 6.39)
