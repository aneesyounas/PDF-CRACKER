from typing import TypedDict, List
class AgentState(TypedDict):
    question: str
    generation: str
    documents: List[object]