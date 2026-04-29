import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.utils.data_generator import (
    generate_traffic_dataframe,
    generate_conversation_logs,
    generate_user_sessions,
)


def test_traffic_dataframe():
    df = generate_traffic_dataframe(n_days=30)
    assert len(df) == 30
    assert list(df.columns) == ["ds", "y"]
    assert df["y"].min() >= 0


def test_conversation_logs():
    logs = generate_conversation_logs(n=20)
    assert len(logs) == 20
    assert all(l.conversation_id for l in logs)


def test_user_sessions():
    users = generate_user_sessions(n=10)
    assert len(users) == 10
    assert all(0.0 <= u.feature_usage_score <= 1.0 for u in users)


if __name__ == "__main__":
    test_traffic_dataframe()
    test_conversation_logs()
    test_user_sessions()
    print("All data generator tests passed.")
