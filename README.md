# 🧠 Intelligent RAG Data Analyst

An AI-powered Retrieval Augmented Generation (RAG) system that performs deep intelligent analysis on any dataset using local LLMs via Ollama.

## Tech Stack
- Python (Pandas, NumPy, Matplotlib, Seaborn)
- Ollama (Gemma4 + Gemma3:1b + nomic-embed-text)
- LangChain + ChromaDB (Vector Store)
- Scikit-learn (Isolation Forest — Anomaly Detection)
- NetworkX (Knowledge Graph)

## Architecture
CSV Dataset Input
↓
nomic-embed-text → ChromaDB Vector Store
↓
gemma3:1b → Domain Detection Agent
↓
Isolation Forest → Anomaly Detection
↓
gemma4 → Deep RAG Analysis (5 dimensions)
↓
NetworkX → Knowledge Graph
↓
Executive Report Output + Conversational Q&A

## Key Features
- Auto domain detection from column names
- Anomaly detection with LLM explanation
- 5-dimension deep RAG analysis
- Knowledge graph of variable relationships
- Conversational Q&A with your data
- Executive report generation
- Works 100% locally — no API costs

## Models Used
| Model | Purpose |
|---|---|
| gemma4:latest (9.6GB) | Main analysis LLM |
| gemma3:1b (815MB) | Fast domain detection |
| nomic-embed-text (274MB) | RAG embeddings |

## Files
- intelligent_rag_analyst.ipynb — Main notebook
- knowledge_graph.png — Variable relationship graph
- rag_analysis_report.txt — Sample analysis report
