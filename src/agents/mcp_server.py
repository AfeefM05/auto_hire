from mcp.server.fastmcp import FastMCP
import json
import logging

logger = logging.getLogger(__name__)

mcp = FastMCP("HiringAgent")

@mcp.tool()
def get_candidate_profile(candidate_id: str) -> str:
    """Fetch the full profile of a single candidate by ID."""
    from src.components.integration import get_candidate_profile
    from src.database.db import init_db
    init_db()
    profile = get_candidate_profile(candidate_id)
    return json.dumps(profile, indent=2, default=str)

@mcp.tool()
def run_ingestion_phase(job_id: str) -> str:
    """Run the ingestion, scoring, and initial outreach LangGraph pipeline for a target job_id."""
    from src.agents.agent_graph import setup_hiring_graph
    graph = setup_hiring_graph()
    result = graph.invoke({"job_id": job_id, "candidates": [], "scored_candidates": [], "action_log": []})
    return f"Ingestion complete. Log: {result['action_log']}"

@mcp.tool()
def query_knowledge_base(query: str) -> str:
    """Query the learning engine's knowledge base."""
    from src.components.learning import query_knowledge_base
    return query_knowledge_base(query)

@mcp.tool()
def get_dashboard_stats() -> str:
    """Get the current hiring dashboard stats."""
    from src.components.integration import get_dashboard_stats
    from src.database.db import init_db
    init_db()
    return json.dumps(get_dashboard_stats(), indent=2, default=str)

@mcp.tool()
def run_anticheat_check() -> str:
    """Run a cross-candidate plagiarism and AI text detection check."""
    from src.components.anticheat import AntiCheatEngine
    from src.database.db import init_db
    init_db()
    engine = AntiCheatEngine()
    rings = engine.run_cross_candidate_check()
    return f"Anti-Cheat check complete. Found {rings} suspected copy rings."

if __name__ == "__main__":
    mcp.run()
