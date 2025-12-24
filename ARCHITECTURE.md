# Healthcare Hybrid RAG - Architecture Documentation

This document provides a comprehensive technical overview of the Healthcare Hybrid RAG system, including architecture diagrams, data flows, and detailed code walkthroughs.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Data Flow Diagrams](#2-data-flow-diagrams)
3. [Component Deep Dives](#3-component-deep-dives)
4. [Key Algorithms Explained](#4-key-algorithms-explained)
5. [Example Walkthroughs](#5-example-walkthroughs)

---

## 1. System Overview

### 1.1 High-Level Architecture

The system implements a **Hybrid RAG** (Retrieval-Augmented Generation) architecture that combines two fundamentally different data pipelines:

```mermaid
flowchart TB
    subgraph Client [Client Layer]
        API[REST API Request]
    end
    
    subgraph Orchestration [Orchestration Layer]
        Router[Query Router]
        Synthesizer[Health Plan Synthesizer]
    end
    
    subgraph Unstructured [Unstructured RAG - Research Papers]
        direction TB
        PDFParse[PDF Parser]
        Chunker[Parent-Child Chunker]
        VectorDB[(ChromaDB)]
        ParentDB[(SQLite Parent Store)]
        HybridSearch[Hybrid Search]
        Reranker[Cross-Encoder Reranker]
    end
    
    subgraph Structured [Structured RAG - Biobank Data]
        direction TB
        SchemaIdx[Schema Index]
        SQLGen[Text-to-SQL Generator]
        DuckDB[(DuckDB)]
        Validator[SQL Validator]
    end
    
    subgraph Guardrails [Safety Guardrails]
        Citations[Citation Enforcer]
        Privacy[Privacy Filter]
        Confidence[Confidence Scorer]
    end
    
    API --> Router
    Router -->|Paper Query| HybridSearch
    Router -->|Biobank Query| SQLGen
    
    HybridSearch --> VectorDB
    HybridSearch --> Reranker
    Reranker --> ParentDB
    
    SchemaIdx --> SQLGen
    SQLGen --> Validator
    Validator --> DuckDB
    
    ParentDB --> Synthesizer
    DuckDB --> Synthesizer
    Synthesizer --> Citations
    Citations --> Privacy
    Privacy --> Confidence
    Confidence --> API
```

### 1.2 Component Summary

| Component | Location | Purpose |
|-----------|----------|---------|
| **PDF Parser** | `src/ingestion/pdf_parser.py` | Extract text, sections, and metadata from medical PDFs |
| **Chunker** | `src/ingestion/chunker.py` | Create parent-child chunk pairs for retrieval |
| **Vector Store** | `src/database/vector_store.py` | ChromaDB wrapper for semantic search |
| **Parent Store** | `src/database/parent_store.py` | SQLite storage for full-context parent documents |
| **SQL Store** | `src/database/sql_store.py` | DuckDB wrapper for biobank data |
| **Hybrid Search** | `src/retrieval/hybrid_search.py` | Combine BM25 + Dense retrieval |
| **Reranker** | `src/retrieval/reranker.py` | Cross-encoder for result ranking |
| **Paper RAG** | `src/retrieval/paper_rag.py` | Complete paper retrieval pipeline |
| **Biobank RAG** | `src/retrieval/biobank_rag.py` | Text-to-SQL query pipeline |
| **Query Router** | `src/agents/router.py` | Route queries to appropriate pipeline |
| **Synthesizer** | `src/agents/synthesizer.py` | Generate health plans with citations |
| **Guardrails** | `src/guardrails/` | Citations, privacy, confidence scoring |

### 1.3 Technology Stack

```
┌─────────────────────────────────────────────────────────────┐
│                      API Layer                               │
│                      FastAPI                                 │
├─────────────────────────────────────────────────────────────┤
│                   Orchestration                              │
│                   LlamaIndex                                 │
├──────────────────────┬──────────────────────────────────────┤
│   Unstructured RAG   │         Structured RAG               │
│   ----------------   │         --------------               │
│   ChromaDB (vectors) │         DuckDB (SQL)                 │
│   SQLite (parents)   │         Schema Index                 │
│   BM25 + Dense       │         Text-to-SQL                  │
│   BGE Reranker       │                                      │
├──────────────────────┴──────────────────────────────────────┤
│                      LLM Layer                               │
│                   OpenAI GPT-4o                              │
│              text-embedding-3-large                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Data Flow Diagrams

### 2.1 Paper Ingestion Flow

When a PDF is ingested, it goes through parsing, chunking, embedding, and storage:

```mermaid
flowchart LR
    subgraph Input
        PDF[PDF File]
    end
    
    subgraph Parsing
        Parse[PDFParser.parse]
        Sections[Extracted Sections]
        Meta[Metadata: DOI, Title]
    end
    
    subgraph Chunking
        Parent[Parent Chunks<br/>2000 tokens]
        Child[Child Chunks<br/>200 tokens]
    end
    
    subgraph Embedding
        Embed[OpenAI Embeddings]
        Vectors[Vector Representations]
    end
    
    subgraph Storage
        ChromaDB[(ChromaDB<br/>Child Chunks)]
        SQLite[(SQLite<br/>Parent Chunks)]
    end
    
    PDF --> Parse
    Parse --> Sections
    Parse --> Meta
    Sections --> Parent
    Parent --> Child
    Child --> Embed
    Embed --> Vectors
    Vectors --> ChromaDB
    Parent --> SQLite
    Child -.->|parent_id link| SQLite
```

**Code Flow:**

```python
# 1. Parse PDF
pdf_parser = PDFParser()
parsed_doc = pdf_parser.parse(pdf_path)
# Output: ParsedDocument with sections, DOI, abstract

# 2. Create parent-child chunks  
chunker = ParentChildChunker(child_chunk_size=200, parent_chunk_size=2000)
chunk_pairs = chunker.chunk_document(parsed_doc)
# Output: List[ChunkPair] with parent + children

# 3. Generate embeddings
embeddings = embedding_model.get_text_embedding_batch(child_texts)
# Output: List[List[float]] - 1536-dim vectors

# 4. Store
parent_store.add_many(parents)      # Full sections to SQLite
vector_store.add_nodes(children)    # Small chunks to ChromaDB
```

### 2.2 Biobank Ingestion Flow

Biobank CSV data is loaded into DuckDB with schema indexing for column discovery:

```mermaid
flowchart LR
    subgraph Input
        CSV[CSV File<br/>15k rows × 300 cols]
    end
    
    subgraph Loading
        DuckDB[(DuckDB)]
    end
    
    subgraph SchemaIndexing [Schema Indexing]
        Desc[Column Descriptions]
        Nodes[TextNodes per Column]
        Index[Vector Index]
    end
    
    CSV --> DuckDB
    DuckDB --> Desc
    Desc --> Nodes
    Nodes --> Index
```

**Code Flow:**

```python
# 1. Load CSV into DuckDB
sql_store = BiobankSQLStore()
row_count = sql_store.load_csv(csv_path)
# Creates table: biobank_data

# 2. Build schema index for column discovery
column_descriptions = {
    "systolic_bp": {
        "description": "Systolic blood pressure",
        "unit": "mmHg",
        "aliases": ["BP", "blood pressure"]
    },
    # ... 300 more columns
}

# 3. Create searchable nodes for each column
nodes = [TextNode(text=col.to_text(), id_=col_name) for col in columns]
schema_index = VectorStoreIndex(nodes)
```

### 2.3 Query Processing Flow

When a query arrives, the router decides which pipeline(s) to use:

```mermaid
flowchart TB
    Query[User Query]
    
    subgraph Routing [Query Router]
        Analyze[Analyze Intent]
        Decision{Data Source?}
    end
    
    subgraph PaperPath [Paper RAG Path]
        Embed1[Embed Query]
        Hybrid[Hybrid Search<br/>BM25 + Dense]
        Rerank[Rerank Results]
        FetchParent[Fetch Parent Docs]
    end
    
    subgraph BiobankPath [Biobank RAG Path]
        FindCols[Find Relevant Columns]
        GenSQL[Generate SQL]
        Validate[Validate SQL]
        Execute[Execute Query]
    end
    
    subgraph Synthesis
        Combine[Combine Results]
        Generate[Generate Health Plan]
        AddCitations[Add Citations]
    end
    
    Query --> Analyze
    Analyze --> Decision
    
    Decision -->|PAPERS| Embed1
    Decision -->|BIOBANK| FindCols
    Decision -->|BOTH| Embed1
    Decision -->|BOTH| FindCols
    
    Embed1 --> Hybrid
    Hybrid --> Rerank
    Rerank --> FetchParent
    
    FindCols --> GenSQL
    GenSQL --> Validate
    Validate --> Execute
    
    FetchParent --> Combine
    Execute --> Combine
    Combine --> Generate
    Generate --> AddCitations
```

### 2.4 Health Plan Generation Flow (Complete Request Lifecycle)

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Router as QueryRouter
    participant PaperRAG
    participant BiobankRAG
    participant Synthesizer
    participant Guardrails
    
    Client->>API: POST /health-plan/generate
    API->>Router: route(query)
    Router->>Router: Analyze intent with LLM
    Router-->>API: RoutedQuery(sources=[BOTH])
    
    par Parallel Retrieval
        API->>PaperRAG: retrieve(paper_query)
        PaperRAG->>PaperRAG: Hybrid search + rerank
        PaperRAG-->>API: RetrievalResults
    and
        API->>BiobankRAG: query(biobank_query)
        BiobankRAG->>BiobankRAG: Generate & execute SQL
        BiobankRAG-->>API: SQLQueryResult
    end
    
    API->>Synthesizer: generate_health_plan()
    Synthesizer->>Synthesizer: Combine contexts
    Synthesizer->>Synthesizer: LLM synthesis
    Synthesizer-->>API: HealthPlanResponse
    
    API->>Guardrails: verify_citations()
    API->>Guardrails: filter_privacy()
    API->>Guardrails: score_confidence()
    Guardrails-->>API: GuardedResponse
    
    API-->>Client: HealthPlanResponse + Citations
```

---

## 3. Component Deep Dives

### 3.1 Ingestion Module (`src/ingestion/`)

#### PDFParser (`pdf_parser.py`)

**Purpose:** Extract structured content from medical PDFs, handling multi-column layouts and detecting section boundaries.

```python
class PDFParser:
    """Layout-aware PDF parser for medical documents."""
    
    # Section headers to detect
    SECTION_PATTERNS = [
        r"^(?:ABSTRACT|Abstract)",
        r"^(?:INTRODUCTION|Introduction|1\.\s*Introduction)",
        r"^(?:METHODS?|Methods?|2\.\s*Methods?)",
        r"^(?:RESULTS?|Results?|3\.\s*Results?)",
        r"^(?:DISCUSSION|Discussion)",
        r"^(?:REFERENCES?|References?)",
        # ...
    ]
    
    def parse(self, pdf_path: Path) -> ParsedDocument:
        """Parse PDF into structured sections."""
        doc = fitz.open(str(pdf_path))
        
        # Extract per-page text
        pages_text = [(page_num, page.get_text()) for page_num, page in enumerate(doc)]
        
        # Detect DOI
        doi = self._extract_doi(full_text)
        
        # Split into sections based on headers
        sections = self._split_into_sections(pages_text)
        
        return ParsedDocument(
            title=title,
            sections=sections,
            doi=doi,
            source_file=str(pdf_path)
        )
```

**Output Structure:**

```python
ParsedDocument(
    title="Effects of Vitamin D on Hypertension",
    source_file="/data/papers/vitd_study.pdf",
    doi="10.1234/example.2023",
    sections=[
        ParsedSection(title="Abstract", content="...", page_numbers=[1]),
        ParsedSection(title="Methods", content="...", page_numbers=[2,3]),
        ParsedSection(title="Results", content="...", page_numbers=[4,5,6]),
    ]
)
```

#### ParentChildChunker (`chunker.py`)

**Purpose:** Implement the Parent-Document Retrieval strategy - small chunks for precise search, large chunks for context.

```python
class ParentChildChunker:
    """Creates parent-child chunk pairs for retrieval."""
    
    def __init__(
        self,
        child_chunk_size: int = 200,   # Small for precise retrieval
        parent_chunk_size: int = 2000,  # Large for context
        chunk_overlap: int = 50,
    ):
        self._child_splitter = SentenceSplitter(chunk_size=child_chunk_size)
        self._parent_splitter = SentenceSplitter(chunk_size=parent_chunk_size)
    
    def chunk_document(self, document: ParsedDocument) -> list[ChunkPair]:
        """Create parent-child pairs from a document."""
        chunk_pairs = []
        
        for section in document.sections:
            # 1. Create large parent chunks
            parent_texts = self._split_into_parents(section.content)
            
            for idx, parent_text in enumerate(parent_texts):
                parent_id = self._generate_id(document.source_file, section.title, idx)
                
                # 2. Create parent document
                parent = ParentDocument(
                    id=parent_id,
                    content=parent_text,
                    doi=document.doi,
                    paper_title=document.title,
                )
                
                # 3. Create small children linked to parent
                children = self._create_children(parent_text, parent_id)
                # Each child has metadata: {"parent_id": parent_id, ...}
                
                chunk_pairs.append(ChunkPair(parent=parent, children=children))
        
        return chunk_pairs
```

**Relationship Diagram:**

```
┌─────────────────────────────────────────────────────────────┐
│                    Parent Document                          │
│                    (2000 tokens)                            │
│  ID: parent_abc123                                          │
│  "In this study, we examined 500 patients with             │
│   hypertension over a 12-month period. Participants        │
│   were randomized to receive either 2000 IU Vitamin D      │
│   daily or placebo. Primary outcomes included..."          │
└─────────────────────────────────────────────────────────────┘
                              │
            ┌─────────────────┼─────────────────┐
            │                 │                 │
            ▼                 ▼                 ▼
     ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
     │ Child 1     │   │ Child 2     │   │ Child 3     │
     │ (200 tok)   │   │ (200 tok)   │   │ (200 tok)   │
     │ parent_id:  │   │ parent_id:  │   │ parent_id:  │
     │ parent_abc  │   │ parent_abc  │   │ parent_abc  │
     └─────────────┘   └─────────────┘   └─────────────┘
     
     Stored in          Stored in          Stored in
     ChromaDB           ChromaDB           ChromaDB
```

### 3.2 Database Module (`src/database/`)

#### ChromaVectorStore (`vector_store.py`)

**Purpose:** Wrapper around ChromaDB for storing and searching embedded child chunks.

```python
class ChromaVectorStore:
    """ChromaDB vector store with hybrid search support."""
    
    def __init__(self, collection_name: str = "medical_papers"):
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # Cosine similarity
        )
    
    def add_nodes(self, nodes: list[TextNode], embeddings: list[list[float]]):
        """Add nodes with embeddings to the store."""
        self._collection.add(
            ids=[n.node_id for n in nodes],
            documents=[n.get_content() for n in nodes],
            embeddings=embeddings,
            metadatas=[n.metadata for n in nodes],  # Includes parent_id
        )
    
    def query(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: dict = None,  # Metadata filters
    ) -> list[NodeWithScore]:
        """Query by vector similarity."""
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,  # e.g., {"disease_area": "diabetes"}
        )
        return self._to_nodes_with_scores(results)
```

#### ParentDocumentStore (`parent_store.py`)

**Purpose:** SQLite-based store for full-context parent documents.

```python
class ParentDocumentStore:
    """SQLite store for parent documents."""
    
    def get_many(self, doc_ids: list[str]) -> list[ParentDocument]:
        """Fetch multiple parents by their IDs."""
        # Called after retrieval to get full context
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT id, content, source_file, section_title, 
                       doi, paper_title, page_numbers
                FROM parent_documents 
                WHERE id IN ({placeholders})
            """, doc_ids)
            return [ParentDocument.from_row(row) for row in cursor.fetchall()]
```

#### BiobankSQLStore (`sql_store.py`)

**Purpose:** DuckDB wrapper for analytical queries on biobank data.

```python
class BiobankSQLStore:
    """DuckDB store for structured biobank data."""
    
    def execute_safe_query(self, query: str) -> pd.DataFrame:
        """Execute SQL with safety checks (read-only)."""
        # Block dangerous operations
        dangerous_keywords = ["DROP", "DELETE", "INSERT", "UPDATE", "ALTER"]
        for keyword in dangerous_keywords:
            if keyword in query.upper():
                raise ValueError(f"Unsafe operation: {keyword}")
        
        return self._conn.execute(query).fetchdf()
    
    def calculate_percentile(self, column: str, value: float) -> float:
        """Calculate where a value falls in the population."""
        result = self._conn.execute(f"""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN {column} <= ? THEN 1 ELSE 0 END) as below
            FROM biobank_data
        """, [value]).fetchone()
        
        return (result[1] / result[0]) * 100  # Percentile
```

### 3.3 Retrieval Module (`src/retrieval/`)

#### HybridSearch (`hybrid_search.py`)

**Purpose:** Combine keyword (BM25) and semantic (dense) search using Reciprocal Rank Fusion.

```python
class HybridSearch:
    """Combines BM25 + Dense retrieval with RRF fusion."""
    
    def __init__(self, vector_store: ChromaVectorStore, alpha: float = 0.5):
        self.vector_store = vector_store
        self.alpha = alpha  # Weight: 0=sparse only, 1=dense only
        self._bm25 = None  # Built lazily
    
    def search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 20,
    ) -> list[HybridResult]:
        """Perform hybrid search."""
        # 1. Dense search (semantic)
        dense_results = self.vector_store.query(query_embedding, top_k=top_k*2)
        
        # 2. Sparse search (keyword/BM25)
        sparse_results = self._bm25_search(query, top_k=top_k*2)
        
        # 3. Combine with Reciprocal Rank Fusion
        return self._reciprocal_rank_fusion(dense_results, sparse_results, top_k)
```

**Why Hybrid?**
- **Dense (semantic)**: Finds "hypertension" when query says "high blood pressure"
- **Sparse (BM25)**: Exact match for drug names like "BRCA1" or "Lisinopril"
- **Together**: Best of both worlds

#### CrossEncoderReranker (`reranker.py`)

**Purpose:** Use a cross-encoder model for more accurate relevance scoring.

```python
class CrossEncoderReranker:
    """Rerank results using cross-encoder model."""
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self._model = CrossEncoder(model_name)
    
    def rerank(
        self,
        query: str,
        results: list[NodeWithScore],
        top_k: int = 5,
    ) -> list[NodeWithScore]:
        """Rerank using cross-encoder scoring."""
        # Create query-document pairs
        pairs = [[query, r.node.get_content()] for r in results]
        
        # Score with cross-encoder (more accurate than bi-encoder)
        scores = self._model.predict(pairs)
        
        # Sort by new scores
        scored = [NodeWithScore(node=r.node, score=s) for r, s in zip(results, scores)]
        scored.sort(key=lambda x: x.score, reverse=True)
        
        return scored[:top_k]
```

**Why Rerank?**
- Initial retrieval (bi-encoder) is fast but approximate
- Cross-encoder is slower but much more accurate
- Strategy: Retrieve 20-50 candidates fast, rerank to get top 5

#### PaperRAG (`paper_rag.py`)

**Purpose:** Complete retrieval pipeline for research papers.

```python
class PaperRAG:
    """Complete paper retrieval pipeline."""
    
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Retrieve relevant documents for a query."""
        # 1. Generate query embedding
        query_embedding = self.embedding_model.get_text_embedding(query)
        
        # 2. Hybrid search (BM25 + Dense)
        hybrid_results = self.hybrid_search.search(
            query=query,
            query_embedding=query_embedding,
            top_k=20,  # Retrieve more for reranking
        )
        
        # 3. Rerank with cross-encoder
        reranked = self.reranker.rerank(query, hybrid_results, top_k=top_k)
        
        # 4. Fetch parent documents (full context)
        results = []
        for node_score in reranked:
            parent_id = node_score.node.metadata["parent_id"]
            parent = self.parent_store.get(parent_id)  # Get full section
            
            results.append(RetrievalResult(
                parent_content=parent.content,  # 2000 tokens of context
                child_content=node_score.node.get_content(),  # What matched
                paper_title=parent.paper_title,
                doi=parent.doi,
                relevance_score=node_score.score,
            ))
        
        return results
```

#### BiobankRAG (`biobank_rag.py`)

**Purpose:** Convert natural language to SQL and execute against biobank.

```python
class BiobankRAG:
    """Text-to-SQL pipeline for biobank queries."""
    
    def query(self, question: str) -> SQLQueryResult:
        """Execute natural language query."""
        # 1. Find relevant columns using schema index
        relevant_cols = self._find_relevant_columns(question)
        # "blood sugar" -> finds glucose, hba1c columns
        
        # 2. Generate SQL using LLM
        sql = self.generate_sql(question)
        # "Average glucose for patients over 50"
        # -> "SELECT AVG(glucose) FROM biobank_data WHERE age > 50"
        
        # 3. Validate SQL (block dangerous operations)
        is_valid, error = self.validate_sql(sql)
        if not is_valid:
            return SQLQueryResult(success=False, error=error)
        
        # 4. Execute and return results
        data = self.sql_store.execute_safe_query(sql)
        
        # 5. Generate natural language summary
        summary = self._generate_summary(question, sql, data)
        
        return SQLQueryResult(
            query=question,
            sql=sql,
            data=data,
            summary=summary,
            success=True,
        )
```

### 3.4 Agents Module (`src/agents/`)

#### QueryRouter (`router.py`)

**Purpose:** Analyze query intent and route to appropriate data source(s).

```python
class QueryRouter:
    """Routes queries to appropriate RAG pipeline."""
    
    ROUTING_PROMPT = """
    Analyze the query and determine which data sources are needed:
    - PAPERS: For research evidence, clinical studies
    - BIOBANK: For patient data, statistics, population comparisons
    - BOTH: For personalized recommendations combining both
    
    User Query: {query}
    
    Respond in JSON: {"data_sources": [...], "paper_query": "...", "biobank_query": "..."}
    """
    
    def route(self, query: str) -> RoutedQuery:
        """Route query to appropriate pipeline(s)."""
        response = self.llm.complete(self.ROUTING_PROMPT.format(query=query))
        result = json.loads(response.text)
        
        return RoutedQuery(
            original_query=query,
            paper_query=result.get("paper_query"),
            biobank_query=result.get("biobank_query"),
            data_sources=result["data_sources"],  # ["PAPERS"], ["BIOBANK"], or ["BOTH"]
        )
```

**Routing Examples:**

| Query | Routed To |
|-------|-----------|
| "What does research say about Vitamin D?" | PAPERS |
| "What is my cholesterol percentile?" | BIOBANK |
| "Based on my BP, what treatments are recommended?" | BOTH |

#### HealthPlanSynthesizer (`synthesizer.py`)

**Purpose:** Generate personalized health plans from combined data sources.

```python
class HealthPlanSynthesizer:
    """Synthesizes health plans from multiple data sources."""
    
    async def generate_health_plan(
        self,
        query: str,
        patient_id: str = None,
    ) -> HealthPlanResponse:
        """Generate personalized health plan."""
        # 1. Route query
        routed = self.router.route(query)
        
        # 2. Gather context (parallel retrieval)
        patient_context = await self._get_patient_context(routed)
        research_context, citations = await self._get_research_context(routed)
        
        # 3. Synthesize with LLM
        health_plan = await self._synthesize_plan(
            query=query,
            patient_context=patient_context,
            research_context=research_context,
        )
        
        # 4. Calculate confidence
        confidence = await self._calculate_confidence(...)
        
        return HealthPlanResponse(
            health_plan=health_plan,
            citations=citations,
            confidence_score=confidence,
            warnings=self._generate_warnings(...),
        )
```

### 3.5 Guardrails Module (`src/guardrails/`)

#### CitationEnforcer (`citations.py`)

**Purpose:** Ensure every medical claim has a verifiable source.

```python
class CitationEnforcer:
    """Enforce verifiable citations for medical claims."""
    
    def verify_citations(
        self,
        response_text: str,
        sources: list[dict],
    ) -> CitationReport:
        """Verify all claims are properly cited."""
        # 1. Extract claims using LLM
        claims = self._extract_claims(response_text)
        
        # 2. Check each claim for [Source X] reference
        verified = []
        for claim in claims:
            source_ref = claim.get("source_ref")
            if source_ref and source_ref in sources:
                verified.append(VerifiedClaim(claim=claim, is_verified=True))
            else:
                verified.append(VerifiedClaim(claim=claim, is_verified=False))
        
        return CitationReport(
            total_claims=len(claims),
            verified_claims=sum(1 for c in verified if c.is_verified),
            claims=verified,
        )
```

#### PrivacyFilter (`privacy.py`)

**Purpose:** Remove PII before sending data to LLMs.

```python
class PrivacyFilter:
    """Filter PII from data."""
    
    PII_PATTERNS = {
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
        # ...
    }
    
    def filter_text(self, text: str) -> tuple[str, PrivacyReport]:
        """Remove PII from text."""
        filtered = text
        for pii_type, pattern in self.PII_PATTERNS.items():
            filtered = re.sub(pattern, f"[{pii_type.upper()}_REDACTED]", filtered)
        return filtered, report
```

#### ConfidenceScorer (`confidence.py`)

**Purpose:** Score how confident we should be in the response.

```python
class ConfidenceScorer:
    """Score confidence in AI-generated responses."""
    
    def score(
        self,
        response_text: str,
        num_sources: int,
        citation_coverage: float,
    ) -> ConfidenceAssessment:
        """Calculate confidence score."""
        # Evidence score (more sources = higher)
        evidence_score = min(1.0, num_sources / 5)
        
        # Citation score (from citation enforcer)
        citation_score = citation_coverage
        
        # Check for red flags
        flags = self._check_red_flags(response_text)
        # e.g., "Strong claim 'cures' without citation"
        
        # Overall score
        overall = (evidence_score * 0.3 + citation_score * 0.35 + ...)
        
        return ConfidenceAssessment(
            overall_score=overall,
            recommendation="high_confidence" if overall > 0.7 else "review_recommended",
            flags=flags,
        )
```

---

## 4. Key Algorithms Explained

### 4.1 Parent-Document Retrieval

**Problem:** Small chunks are good for precise search but lose context. Large chunks are good for context but dilute search accuracy.

**Solution:** Use both!

```
Search Phase (Child Chunks = 200 tokens)
─────────────────────────────────────────
Query: "Vitamin D dosage for hypertension"
                    │
                    ▼
         ┌─────────────────────┐
         │    ChromaDB         │
         │    Vector Search    │
         └─────────────────────┘
                    │
         Match: "2000 IU Vitamin D daily showed
                10% reduction in systolic BP"
                    │
                    │ parent_id: parent_abc123
                    ▼
         
Context Phase (Parent Chunks = 2000 tokens)
─────────────────────────────────────────
         ┌─────────────────────┐
         │    SQLite           │
         │    Fetch Parent     │
         └─────────────────────┘
                    │
         Return: Full methodology, patient demographics,
                 study design, dosing schedule, outcomes,
                 confidence intervals, side effects...
```

### 4.2 Reciprocal Rank Fusion (RRF)

**Problem:** How to combine rankings from different search methods?

**Solution:** RRF gives higher scores to items that rank well in multiple lists.

```python
def reciprocal_rank_fusion(dense_results, sparse_results, k=60):
    """
    RRF Score = Σ 1/(k + rank)
    
    If a document is rank 1 in dense and rank 2 in sparse:
    Score = 1/(60+1) + 1/(60+2) = 0.0164 + 0.0161 = 0.0325
    
    If a document is rank 1 in dense only:
    Score = 1/(60+1) + 0 = 0.0164
    """
    scores = {}
    
    for rank, doc in enumerate(dense_results):
        scores[doc.id] = scores.get(doc.id, 0) + 1/(k + rank + 1)
    
    for rank, doc in enumerate(sparse_results):
        scores[doc.id] = scores.get(doc.id, 0) + 1/(k + rank + 1)
    
    # Documents appearing in BOTH lists score highest
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

### 4.3 Text-to-SQL Pipeline

**Problem:** Users ask questions in natural language, data is in SQL tables.

**Solution:** LLM-based SQL generation with schema awareness.

```
User: "What's the average cholesterol for diabetic patients over 60?"
                    │
                    ▼
┌────────────────────────────────────────┐
│  1. Schema Index Search                │
│  Find relevant columns:                │
│  - total_cholesterol (mg/dL)           │
│  - hba1c (diabetes indicator)          │
│  - age (years)                         │
└────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│  2. SQL Generation (LLM)               │
│  SELECT AVG(total_cholesterol)         │
│  FROM biobank_data                     │
│  WHERE hba1c > 6.5 AND age > 60        │
└────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│  3. Validation                         │
│  ✓ SELECT only (no DROP/DELETE)        │
│  ✓ Valid column names                  │
│  ✓ No SQL injection patterns           │
└────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────┐
│  4. Execute & Summarize                │
│  Result: 245.3 mg/dL                   │
│  Summary: "The average cholesterol     │
│  for diabetic patients over 60 is      │
│  245.3 mg/dL, which is above the       │
│  recommended <200 mg/dL threshold."    │
└────────────────────────────────────────┘
```

---

## 5. Example Walkthroughs

### 5.1 Complete Health Plan Request

**User Query:** 
> "I'm patient P001 with high blood pressure (marker_12 = 145). What does research say about Vitamin D supplementation for my condition?"

**Step 1: API Request**
```http
POST /health-plan/generate
{
    "query": "I'm patient P001 with high blood pressure...",
    "patient_id": "P001"
}
```

**Step 2: Query Routing**
```python
routed = router.route(query)
# Result:
RoutedQuery(
    data_sources=[DataSource.BOTH],
    paper_query="Vitamin D supplementation for hypertension treatment efficacy",
    biobank_query="Get patient P001 blood pressure data and percentile",
    patient_id="P001",
)
```

**Step 3: Parallel Retrieval**

*Paper RAG:*
```python
results = paper_rag.retrieve("Vitamin D supplementation for hypertension")
# Returns 5 relevant sections from research papers:
# [1] "Meta-analysis of 15 RCTs showed Vitamin D (2000-4000 IU) reduced SBP by 2-6 mmHg..."
# [2] "Patients with Vitamin D deficiency showed greater BP reduction..."
# ...
```

*Biobank RAG:*
```python
patient_data = biobank_rag.get_patient_summary("P001")
# {
#     "patient_id": "P001",
#     "markers": {
#         "systolic_bp": {"value": 145, "percentile": 85.2},
#         "vitamin_d": {"value": 18, "percentile": 15.3},
#     }
# }

comparison = biobank_rag.compare_to_population("P001", ["systolic_bp", "vitamin_d"])
# "Patient is in the 85th percentile for BP (elevated) and 15th for Vitamin D (deficient)"
```

**Step 4: Synthesis**
```python
health_plan = synthesizer._synthesize_plan(
    query=query,
    patient_context=patient_data,
    research_context=research_results,
)
```

**Step 5: Output**
```json
{
    "health_plan": "### Summary\nBased on your markers, you have elevated blood pressure (85th percentile) and low Vitamin D levels (15th percentile)...\n\n### Evidence-Based Insights\nResearch suggests Vitamin D supplementation may help reduce blood pressure [Source 1]. A meta-analysis of 15 RCTs showed...\n\n### Personalized Recommendations\n1. Consider Vitamin D supplementation (2000-4000 IU daily) [Source 1, 2]\n2. Monitor blood pressure regularly...",
    
    "citations": [
        {
            "source_number": 1,
            "paper_title": "Vitamin D and Hypertension: A Meta-Analysis",
            "doi": "10.1234/vitd.2023",
            "pages": [5, 6, 7]
        }
    ],
    
    "confidence": {
        "overall_score": 0.82,
        "evidence_score": 0.9,
        "citation_score": 0.85,
        "recommendation": "high_confidence"
    },
    
    "patient_context": {
        "systolic_bp": {"value": 145, "percentile": 85.2},
        "vitamin_d": {"value": 18, "percentile": 15.3}
    },
    
    "warnings": [
        "Always consult a healthcare professional before starting supplementation."
    ]
}
```

---

## Summary

The Healthcare Hybrid RAG system achieves its goals through:

1. **Smart Data Separation**: Papers in vector DB, biobank in SQL DB
2. **Parent-Child Chunking**: Precise search + full context
3. **Hybrid Search**: Semantic + keyword matching
4. **Cross-Encoder Reranking**: High-accuracy final ranking
5. **Text-to-SQL**: Natural language over structured data
6. **Intelligent Routing**: Query goes to the right pipeline
7. **Citation Enforcement**: Every claim is verifiable
8. **Safety Guardrails**: Privacy, confidence, hallucination detection

This architecture ensures personalized, evidence-based health recommendations that are both accurate and trustworthy.

