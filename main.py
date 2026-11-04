#Step1: Read data and extract text
#Step2: Get Data->Cleaning->Chunk+metadata->Store in Vector DB
#Step3: Build an api system(to interact with chunk):Save result (memory sharing)
#Step4: Evaluation perform
#Step5: Optimize


import sys
import subprocess
import uvicorn
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def run_script(script_name):
    script_path = PROJECT_DIR / script_name

    print(f"\nRunning: {script_name}", flush=True)

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(PROJECT_DIR)
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{script_name} failed with exit code "
            f"{result.returncode}"
        )


def run_pipeline():
    run_script("preprocessing.py")
    run_script("vector_ingest.py")


if __name__ == "__main__":
    #Uncomment to preprocess the data
    #run_pipeline()

    uvicorn.run(
        "Backend.cooking_api:app",
        host="127.0.0.1",
        port=8080,
        reload=False
    )
