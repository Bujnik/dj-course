import os
import mlflow
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# 1) Point MLflow somewhere (local folder or MLflow server)
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Gemini")

# 2) Enable Gemini autologging (do this BEFORE first Gemini call)
mlflow.gemini.autolog()  # logs traces automatically :contentReference[oaicite:1]{index=1}

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

resp = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Write a short poem about MLflow in Polish.",
    config=types.GenerateContentConfig(temperature=0.7),
)

print(resp.text)
