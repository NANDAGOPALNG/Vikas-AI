# Vikas-AI: Agentic Economic Analysis System

Vikas-AI is an advanced Retrieval-Augmented Generation (RAG) system built with LangGraph and Google's Gemini 3.1 models. It is specifically designed to provide intelligent, cited analysis of the Indian Economic Survey 2025-26.

## Overview

Vikas-AI moves beyond standard RAG implementations by using an agentic framework. Built on LangGraph, the system manages a stateful conversation where the LLM can autonomously decide to use retrieval tools to gather information before formulating a response. This ensures that the assistant provides accurate, grounded, and cited information from complex financial documents.

## Features

- Agentic Orchestration: Utilizes LangGraph to manage stateful, multi-turn conversations and tool-calling logic.
- Advanced Model Integration: Powered by gemini-3.1-flash-lite-preview for optimized reasoning and gemini-embedding-001 for high-dimensional semantic search.
- Persistent Knowledge Base: Implements ChromaDB for local vector storage, ensuring fast and reliable document retrieval across sessions.
- Document Intelligence: Specifically tuned to handle the Indian Economic Survey 2025-26, extracting data points such as GDP projections, inflation trends, and sectoral growth.
- Interactive CLI: Includes a robust command-line interface for real-time, interactive querying.

## Technical Stack

- Framework: LangChain and LangGraph
- LLM: Google Gemini 3.1
- Embedding Model: Google Gemini Embedding 001
- Vector Database: ChromaDB
- Language: Python 3.10+
- Document Loading: PyPDF

## Installation

1. Clone the repository:
   git clone https://github.com/NANDAGOPALNG/vikas-ai.git
   cd vikas-ai

2. Create a virtual environment:
   python -m venv .venv

3. Activate the virtual environment:
   # On Windows:
   .venv\Scripts\activate
   # On Linux/Mac:
   source .venv/bin/activate

4. Install the required dependencies:
   pip install -r requirements.txt

## Configuration

Create a .env file in the root directory of the project and add your Google API Key:

GOOGLE_API_KEY=your_actual_api_key_here

Note: Ensure your Economic_Survey_2025-26.pdf file is located in the root directory.

## Usage

To start the agent, run the following command:

python Vikas_AI.py

### Sample Queries

Once the agent is active, you can ask specific questions such as:
- What is the projected GDP growth for FY27?
- Describe the disinflationary trend observed in 2025.
- What were the record levels reached by India's total exports in FY25?

## Project Structure

- Vikas_AI.py: The main application script containing the LangGraph state machine and RAG logic.
- Economic_Survey_2025-26.pdf: The primary source document containing official Indian economic data.
- requirements.txt: Contains all necessary Python packages and dependencies.
- .env: Local environment file for API credentials (ignored by version control).
- /indian_stock_market: Directory used by ChromaDB for persistent vector storage.

## License

This project is licensed under the MIT License.
