# Multi-Agent Workflow for Biomedical Literature Review

This project, created for the Sanofi R&D AI Engineering Case Study, implements a multi-agent system to retrieve, summarize, and categorize biomedical literature from the PubMed Central Open Access dataset.

---

## Architecture Diagram

The workflow consists of three sequential agents that process a user's research query.

```mermaid
graph TD
    A[User Query] --> B(Retriever Agent);
    B --> C(Summarizer Agent);
    C --> D{Verifier Agent};
    D --> E[Final Report: Summaries + Themes];
```
* **Retriever Agent**: Converts the user query and article texts into embeddings and finds the most relevant articles using cosine similarity.
* **Summarizer Agent**: Uses a pre-trained T5 model to generate a concise summary for each retrieved article.
* **Verifier Agent**: Classifies each summary into a predefined theme (e.g., 'Deep Learning', 'Clinical Trial') using a zero-shot classification model.

---

## Instructions for Running

Follow these steps to set up the environment and run the notebook.

**1. Prerequisites:**
* Python 3.8+
* Jupyter Notebook or JupyterLab

**2. Setup:**
Clone the repository and create a Python virtual environment:
```bash
git clone <your-repo-link>
cd <your-repo-name>
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

**3. Install Dependencies:**
The necessary libraries are listed in the notebook and can be installed via pip:
```bash
pip install pandas boto3 tqdm sentence-transformers transformers torch
```

**4. Run the Notebook:**
Launch Jupyter and open the `notebook.ipynb` file. Run the cells sequentially from top to bottom to execute the entire workflow.
```bash
jupyter notebook
```

---

## Design Choices & Tradeoffs

Several key decisions were made during the development of this workflow.

* **Model Selection:**
    * **Embeddings**: Chose `sentence-transformers/all-MiniLM-L6-v2`. This is a lightweight but powerful model that runs well on a CPU, avoiding the need for expensive GPU hardware. A larger model might provide slightly more accurate retrievals but at a significant cost to performance.
    * **Summarization**: Used `t5-small`. This model provides a good balance between summary quality and inference speed. A larger model like `t5-base` or `bart-large-cnn` could generate more fluent summaries but would be much slower.
    * **Verification**: Employed `distilbert-base-uncased` for zero-shot classification. This is a fast and effective model that avoids the need for a custom-trained classifier, making the solution more general and easier to maintain.

* **Data Handling**:
    * The system was designed to work with a small subset (<100) of the PubMed articles for this case study. To scale this to millions of articles, the architecture would need to change significantly. Article embeddings would need to be pre-computed and stored in a specialized **vector database** (like Pinecone, Weaviate, or FAISS) for efficient retrieval.

* **Workflow Orchestration**:
    * The agents are orchestrated in a simple, sequential Python script. For a production environment, a more robust workflow management tool like **Airflow** or **Prefect** would be used to handle scheduling, retries, and logging.# RnD_AI_ENG
