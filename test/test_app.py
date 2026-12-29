

import sys
from pathlib import Path

from fastapi.testclient import TestClient

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Import FastAPI application
from main import app

# Create test client
client = TestClient(app)


# Test 1: Home page
def test_home_page():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


# Test 2: Iris Setosa prediction
def test_iris_setosa_prediction():
    response = client.post(
        "/predict",
        data={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }
    )

    assert response.status_code == 200
    assert "Iris Setosa" in response.text


# Test 3: Iris Versicolor prediction
def test_iris_versicolor_prediction():
    response = client.post(
        "/predict",
        data={
            "sepal_length": 6.0,
            "sepal_width": 2.9,
            "petal_length": 4.5,
            "petal_width": 1.5
        }
    )

    assert response.status_code == 200
    assert "Iris Versicolor" in response.text


# Test 4: Iris Virginica prediction
def test_iris_virginica_prediction():
    response = client.post(
        "/predict",
        data={
            "sepal_length": 6.5,
            "sepal_width": 3.0,
            "petal_length": 5.5,
            "petal_width": 2.0
        }
    )

    assert response.status_code == 200
    assert "Iris Virginica" in response.text


# Test 5: Prediction with missing input
def test_missing_input():
    response = client.post(
        "/predict",
        data={
            "sepal_length": 5.1,
            "sepal_width": 3.5
        }
    )

    assert response.status_code == 422
