from pathlib import Path
import pickle

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, ValidationError


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
TEMPLATES = Jinja2Templates(directory=str(BASE_DIR / "templates"))

with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)

app = FastAPI(title="Heart Disease Predictor")
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)


class HeartInputs(BaseModel):
    age: int = Field(gt=0, le=120)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=0, le=3)
    trestbps: int = Field(gt=0)
    chol: int = Field(gt=0)
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    thalach: int = Field(gt=0)
    exang: int = Field(ge=0, le=1)
    oldpeak: float = Field(allow_inf_nan=False)
    slope: int = Field(ge=0, le=2)
    ca: int = Field(ge=0, le=4)
    thal: int = Field(ge=0, le=2)

    def as_model_input(self) -> np.ndarray:
        return np.array(
            [[
                self.age,
                self.sex,
                self.cp,
                self.trestbps,
                self.chol,
                self.fbs,
                self.restecg,
                self.thalach,
                self.exang,
                self.oldpeak,
                self.slope,
                self.ca,
                self.thal,
            ]],
            dtype=float,
        )


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(
        request=request,
        name="test.html",
        context={},
    )


def predict_class(inputs: HeartInputs) -> int:
    return int(model.predict(inputs.as_model_input())[0])


@app.post("/predict", response_class=HTMLResponse)
async def predict_form(request: Request) -> HTMLResponse:
    form_data = await request.form()
    try:
        inputs = HeartInputs.model_validate(dict(form_data))
    except ValidationError:
        return TEMPLATES.TemplateResponse(
            request=request,
            name="test.html",
            context={"error": "Please complete every field with a valid value."},
            status_code=422,
        )

    return TEMPLATES.TemplateResponse(
        request=request,
        name="result.html",
        context={"prediction": predict_class(inputs)},
    )


@app.post("/api/predict")
async def predict_api(inputs: HeartInputs) -> dict[str, int]:
    return {"prediction": predict_class(inputs)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
