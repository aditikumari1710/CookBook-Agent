
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from Backend.graph import calling_graph


app = FastAPI(title="Cooking Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


class UserInput(BaseModel):
    user_id: str
    query: str
    session_id: Optional[str] = None


@app.post("/chat")
def get_recipe(user_input: UserInput):
    try:
        result = calling_graph(
            user_input.query,
            user_input.user_id,
            #user_input.session_id
        )

        return {"result": result}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


'''
if __name__ == "__main__":
    

    uvicorn.run("main:app", host="127.0.0.1", port=8080, reload=True)'''
