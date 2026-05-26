# RAG Books MCP Server v2
"""MCP Server v2 que expone herramientas RAG sobre ESL e ISLP.

Diferencia clave con v1: la base vectorial ChromaDB no se empaqueta junto al
código. Se publica como dataset en HF Hub (`gusdelact/rag-esl-islp-chromadb`
por default) y este server hace `snapshot_download` la primera vez que se
necesita. Ver `tools.py` para los detalles.
"""

__version__ = "2.0.0"
