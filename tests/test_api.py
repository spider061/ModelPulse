import pytest
from api.main import (
    CustomerFeatures,
    BatchPredictionRequest,
    health_check,
    predict_single,
    predict_batch,
    client_portal,
)


def test_api_health():
    res = health_check()
    assert res.status == "HEALTHY"
    assert "CustomerChurnChampion" in res.active_champion
    assert res.model_version == "v1.0.0"


def test_api_predict_single():
    customer = CustomerFeatures(
        age=35.0,
        credit_score=650.0,
        balance=50000.0,
        tenure=4,
        is_active=1
    )
    result = predict_single(customer)
    assert result.churn_prediction in {0, 1}
    assert 0.0 <= result.churn_probability <= 1.0
    assert result.risk_level in {"LOW", "MEDIUM", "HIGH"}
    assert len(result.retention_recommendation) > 0


def test_api_predict_batch():
    batch = BatchPredictionRequest(
        customers=[
            CustomerFeatures(age=25.0, credit_score=580.0, balance=30000.0, tenure=1, is_active=0),
            CustomerFeatures(age=50.0, credit_score=750.0, balance=90000.0, tenure=8, is_active=1)
        ]
    )
    res = predict_batch(batch)
    assert res.total_customers == 2
    assert len(res.predictions) == 2
    assert res.predicted_churners in {0, 1, 2}


def test_portal_html_endpoint():
    res = client_portal()
    assert res.status_code == 200
    assert "Customer Retention" in res.body.decode("utf-8")
