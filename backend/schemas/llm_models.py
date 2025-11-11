from pydantic import BaseModel

class TextGenerationRequest(BaseModel):
    prompt: str
    max_tokens: int = 150
    temperature: float = 0.7

class TextGenerationResponse(BaseModel):
    generated_text: str
    model_name: str # No default here, it will be set by the API