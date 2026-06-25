from pydantic import BaseModel, Field

class JudgeScore(BaseModel):
    summary_relevance: int = Field(ge=1, le=5, description="Score 1-5 evaluating the relevance of the summary to the original note.")
    next_action_usefulness: int = Field(ge=1, le=5, description="Score 1-5 evaluating the usefulness of the recommended next action.")
    reasoning: str = Field(description="The judge's reasoning for the assigned scores.")
