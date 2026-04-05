from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, START, END
import logging

logger = logging.getLogger(__name__)

# Import the existing components
from src.components.access import run_extraction
from src.components.intelligence import score_all_candidates, export_ranked_csv
from src.components.engagement import send_initial_outreach, InboxPoller
from src.components.anticheat import AntiCheatEngine
from src.components.learning import run_if_needed
from src.database.db import upsert_candidate, init_db

class AgentState(TypedDict):
    job_id: str
    candidates: List[Dict[str, Any]]
    scored_candidates: List[Dict[str, Any]]
    action_log: List[str]

def ingest_node(state: AgentState):
    logger.info("Agent: Running Extraction")
    candidates = run_extraction(None, None, state['job_id'])
    for a in candidates:
        upsert_candidate(a)
    return {"candidates": candidates, "action_log": ["Ingested applicants"]}

def score_node(state: AgentState):
    logger.info("Agent: Scoring Candidates")
    scored = score_all_candidates(state['candidates'])
    export_ranked_csv(scored)
    return {"scored_candidates": scored, "action_log": ["Scored candidates"]}

def outreach_node(state: AgentState):
    logger.info("Agent: Initial Outreach")
    send_initial_outreach(state['scored_candidates'], tiers=["Fast-Track", "Standard"])
    return {"action_log": ["Sent initial outreach"]}

def setup_hiring_graph():
    init_db()
    workflow = StateGraph(AgentState)
    
    workflow.add_node("ingest", ingest_node)
    workflow.add_node("score", score_node)
    workflow.add_node("outreach", outreach_node)
    
    workflow.add_edge(START, "ingest")
    workflow.add_edge("ingest", "score")
    workflow.add_edge("score", "outreach")
    workflow.add_edge("outreach", END)
    
    return workflow.compile()

if __name__ == '__main__':
    graph = setup_hiring_graph()
    # graph.invoke({"job_id": "YOUR_JOB_ID"})
