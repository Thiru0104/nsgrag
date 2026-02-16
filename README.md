# NSG RAG Knowledge Base

A local RAG (Retrieval-Augmented Generation) knowledge base for Azure Network Security Group rules with semantic search and graph visualization.

## Features

- **Semantic Search**: Query NSG rules using natural language
- **RAG-Powered Answers**: AI-generated answers based on retrieved context
- **Graph Visualization**: Interactive visualization of NSG relationships
- **No Docker Required**: Runs entirely locally with Python

## Project Structure

```
nsg_rag/
├── requirements.txt      # Python dependencies
├── .env.example         # Environment variables template
├── .env                 # Your Azure OpenAI credentials (create from .env.example)
├── ingest_nsg.py        # Load and normalize NSG data
├── build_index.py       # Build FAISS index with embeddings
├── graph_model.py       # In-memory graph representation
├── rag_engine.py        # RAG retrieval and answer generation
├── app.py               # Streamlit web interface
└── data/                # Generated artifacts (created automatically)
    ├── nsg_embeddings.npy
    ├── nsg_chunks.json
    └── nsg_faiss.index
```

## Setup

### 1. Create Virtual Environment

```bash
cd "C:\NSG dump\nsg_rag"
python -m venv venv
.\venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Azure OpenAI (Optional but Recommended)

Copy `.env.example` to `.env` and fill in your Azure OpenAI credentials:

```
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT=gpt-4
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

Without Azure OpenAI, the app will still work for search but won't generate AI answers.

### 4. Run the Application

```bash
streamlit run app.py
```

## Usage

1. **Build Index**: Click "(Re)build Index" in the sidebar to process NSG exports
2. **Search**: Enter a natural language question about NSG rules
3. **View Results**: See the AI answer and table of matching rules
4. **Explore Graph**: View the relationship graph of retrieved rules

## Data Format

The app expects NSG exports in CSV format under `C:\NSG dump\nsg-exports\` with subfolders per subscription:

```
nsg-exports/
├── subscription-1/
│   ├── nsg-name-1.csv
│   └── nsg-name-2.csv
└── subscription-2/
    └── nsg-name-3.csv
```

Expected CSV columns:
- Subscription ID, Subscription Name
- Resource Group, VNet Name, Subnet Name
- NSG Name, Rule Name
- Direction, Priority, Access, Protocol
- Source Port, Destination Port
- Source Address, Destination Address
- Description

## Example Queries

- "Show me all rules that allow SSH from the internet"
- "What deny rules exist for port 3389?"
- "List all inbound rules with priority below 200"
- "Find NSG rules related to database ports"
- "Which rules allow traffic from 10.0.0.0/8?"

## Technical Details

- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Vector Search**: FAISS with IndexFlatIP (cosine similarity)
- **Graph**: networkx for in-memory graph operations
- **Visualization**: pyvis for interactive graph rendering
- **UI**: Streamlit web framework
