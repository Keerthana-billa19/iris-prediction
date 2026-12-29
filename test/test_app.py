
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_home_page():
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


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
