"""Reusable evaluation framework for RAG apps.

Shared pieces (dataset, app adapter, generate step) live here; each tool
(LangSmith, DeepEval, Ragas) is a separate plug-in that scores the same saved outputs.
"""
