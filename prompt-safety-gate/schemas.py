from pydantic import BaseModel, Field
from typing import Literal, Optional
from dataclasses import dataclass

class CRMSummary(BaseModel):
    summary: str = Field(description="A clean, concise summary of the customer's note.")
    sentiment: Literal[
        'Neutral', 'Frustrated', 'Angry', 'Concerned', 'Worried', 'Positive', 
        'Distressed', 'Confused', 'Hopeful', 'Despondent', 'Panicked', 'Stressed', 
        'Resigned', 'Cautious', 'Disappointed', 'Urgent'
    ] = Field(description="The overall sentiment of the customer.")
    next_action: str = Field(description="The recommended next action for the CRM agent.")
    urgency: int = Field(ge=1, le=5, description="The urgency of the customer's request, from 1 to 5.")
    confidence_score: float = Field(ge=0.0, le=1.0, description="The AI's confidence score in extracting this information, from 0.0 to 1.0.")

@dataclass
class RunResult:
    prompt_version: str
    parsed: Optional[CRMSummary]
    latency_ms: float
    raw_output: str
