from fastapi import FastAPI
from dotenv import load_dotenv
from fastapi.openapi.utils import get_openapi
from routes.analyse import analyses_router, router as analyse_router

load_dotenv() # load environment variables from .env file

app = FastAPI(
    title="Netra Vision API",
    description="AI-powered crop disease detection using Gemini Vision. Upload plant photos, get disease diagnosis and treatment plants",
    version="1.0.0"
)

@app.get("/")
async def root():
    return{
        "app": "netra-vision",
        "version": "1.0.0",
        "endpoints": {
            "POST /analyse": "Upload an image for disease detection",
            "POST /analyse/batch": "Upload multiple images for batch disease detection",
            "GET /analyse": "Retrieve a list of all analyses performed",
            "GET /analyses/{analysis_id}": "Retrieve details of a specific analysis by ID "
        }
    }
app.include_router(analyse_router)
app.include_router(analyses_router)


def _use_swagger_binary_uploads(schema: dict) -> None:
    def mark_binary(value: object) -> None:
        if isinstance(value, dict):
            if value.get("contentMediaType") == "application/octet-stream":
                value.pop("contentMediaType")
                value["format"] = "binary"
            for nested_value in value.values():
                mark_binary(nested_value)
        elif isinstance(value, list):
            for nested_value in value:
                mark_binary(nested_value)

    for path_item in schema.get("paths", {}).values():
        for operation in path_item.values():
            if not isinstance(operation, dict):
                continue
            multipart = (
                operation.get("requestBody", {})
                .get("content", {})
                .get("multipart/form-data", {})
                .get("schema", {})
            )
            reference = multipart.get("$ref")
            if reference and reference.startswith("#/components/schemas/"):
                component_name = reference.rsplit("/", 1)[-1]
                mark_binary(
                    schema.get("components", {})
                    .get("schemas", {})
                    .get(component_name, {})
                )
            else:
                mark_binary(multipart)


def custom_openapi() -> dict:
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    schema["openapi"] = "3.0.3"
    _use_swagger_binary_uploads(schema)
    app.openapi_schema = schema
    return schema


app.openapi = custom_openapi
