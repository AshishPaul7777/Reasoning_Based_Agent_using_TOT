from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class AdvisorRequest(BaseModel):
    query: str = Field(..., description="Business question to analyze")
    context: Optional[str] = Field(default="", description="Additional business context")
    use_tree_of_thought: bool = Field(default=True)


class ThoughtBranch(BaseModel):
    branch_id: int
    reasoning: str
    score: float
    selected: bool


class ReActStep(BaseModel):
    step: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[str] = None
    observation: Optional[str] = None


class AdvisorResponse(BaseModel):
    query: str
    final_answer: str
    confidence: float
    thought_branches: Optional[List[ThoughtBranch]] = None
    react_trace: Optional[List[ReActStep]] = None
    data_insights: Optional[Dict[str, Any]] = None
    recommended_actions: List[str]
