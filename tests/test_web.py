from fastapi.testclient import TestClient

from src.web.app import create_app


def test_web_dashboard_routes():
    app = create_app(auto_start=False)
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "MOEX Paper Scalper" in resp.text

        snap = client.get("/api/snapshot").json()
        assert snap["paper_only"] is True
        assert "stats" in snap

        res_strat = client.post("/api/strategy", json={"strategy": "impulse_vwap"})
        assert res_strat.status_code == 200
        assert res_strat.json()["strategy"] == "impulse_vwap"

        res_reset = client.post("/api/reset")
        assert res_reset.status_code == 200

        res_exec = client.post("/api/execution-mode", json={"mode": "market"})
        assert res_exec.status_code == 200
        assert res_exec.json()["execution_mode"] == "market"

        res_bt = client.post("/api/backtest", json={"ticker": "SBER", "strategy": "mean_reversion", "hours": 12})
        assert res_bt.status_code == 200
        bt_data = res_bt.json()
        assert bt_data["strategy"] == "mean_reversion"
        assert bt_data["candles_processed"] > 0
        assert "stats" in bt_data

        res_cmp = client.post("/api/backtest/compare", json={"ticker": "GAZP", "hours": 12})
        assert res_cmp.status_code == 200
        assert len(res_cmp.json()["comparison"]) == 8

        res_risk = client.post("/api/risk", json={"stop_loss_pct": 0.35, "take_profit_pct": 0.75})
        assert res_risk.status_code == 200
        assert res_risk.json()["risk_config"]["stop_loss_pct"] == 0.35

        res_bad_risk = client.post("/api/risk", json={"stop_loss_pct": 0.0})
        assert res_bad_risk.status_code == 422

        res_feed = client.post("/api/feed", json={"mode": "mock"})
        assert res_feed.status_code == 200

        res_csv = client.get("/api/export/trades.csv")
        assert res_csv.status_code == 200
        assert "opened_at,closed_at" in res_csv.text

        res_json = client.get("/api/export/trades.json")
        assert res_json.status_code == 200
        assert isinstance(res_json.json(), list)

        # CSRF & strict origin check
        res_evil = client.post("/api/reset", headers={"Origin": "http://localhost.evil.com"})
        assert res_evil.status_code == 403
        res_ok_origin = client.post("/api/reset", headers={"Origin": "http://127.0.0.1:8000"})
        assert res_ok_origin.status_code == 200


def test_is_allowed_origin_strict_hostname():
    from src.web.app import _is_allowed_origin

    assert _is_allowed_origin("http://127.0.0.1:8000") is True
    assert _is_allowed_origin("http://localhost:3000") is True
    assert _is_allowed_origin("http://localhost.evil.com") is False
    assert _is_allowed_origin("https://evil.example.com") is False
    assert _is_allowed_origin("ftp://127.0.0.1") is False
