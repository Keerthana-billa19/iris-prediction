
import joblib
import numpy as np

from pathlib import Path
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

app = FastAPI()

# Base directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained ML model
model = joblib.load(BASE_DIR / "iris.pipeline.pkl")

# Configure templates
templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)

# Configure static files
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)

# Flower names
flower_names = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}


# Home page
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": None,
            "error": None
        }
    )


# Prediction endpoint
@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):
    try:
        # Prepare input features
        features = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        # Predict flower class
        result = model.predict(features)[0]

        # Convert prediction into flower name
        prediction = flower_names.get(
            int(result), str(result)
        )

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "prediction": prediction,
                "error": None
            }
        )

    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "prediction": None,
                "error": f"Prediction error: {str(e)}"
            }
        )
