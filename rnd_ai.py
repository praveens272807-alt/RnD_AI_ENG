
import pandas as pd
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm
import random

# --- 1. Configuration ---
BUCKET_NAME = 'pmc-oa-opendata'
FILELIST_PATH = 'oa_comm/txt/metadata/csv/oa_comm.filelist.csv'
LOCAL_FILELIST_NAME = 'oa_comm.filelist.csv'
ARTICLE_SUBSET_SIZE = 100

# --- 2. Initialize S3 Client ---
s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))

# --- 3. Load the Local File List ---
# We don't need to download it again if it already exists
try:
    df = pd.read_csv(LOCAL_FILELIST_NAME)
    df.columns = df.columns.str.strip()
    print("File list loaded successfully from local copy.")
    print("Available columns:", df.columns.tolist())

    # --- 4. Select a Random Subset of Articles ---
    if len(df) > ARTICLE_SUBSET_SIZE:
        subset_df = df.sample(n=ARTICLE_SUBSET_SIZE, random_state=42)
    else:
        subset_df = df
    print(f"Selected a random subset of {len(subset_df)} articles to process.")

except Exception as e:
    print(f"An error occurred loading the local file list: {e}")
    subset_df = None

# --- 5. Download Full Text for the Subset ---
articles = []
if subset_df is not None:
    print("\nStarting to download full text for the subset...")

    for index, row in tqdm(subset_df.iterrows(), total=subset_df.shape[0], desc="Downloading Articles"):
        # --- THE FIX: Use 'AccessionID' instead of 'PMCID' ---
        article_path = row['Key']
        accession_id = row['AccessionID']

        try:
            response = s3.get_object(Bucket=BUCKET_NAME, Key=article_path)
            article_text = response['Body'].read().decode('utf-8', errors='ignore')

            articles.append({
                'accession_id': accession_id,
                'path': article_path,
                'text': article_text
            })
        except Exception as e:
            print(f"Could not download or read {article_path}. Error: {e}")

    print(f"\nSuccessfully downloaded and processed {len(articles)} articles.")
    if articles:
        print("\n--- Example of a Downloaded Article ---")
        print(f"Accession ID: {articles[0]['accession_id']}")
        print(f"Text (first 500 chars): \n{articles[0]['text'][:500]}...")
from sentence_transformers import SentenceTransformer, util
import torch

# --- 2. Load the Pre-trained Model (with corrected name) ---
# FIX: Using the correct, standard model name from sentence-transformers
model_name = 'sentence-transformers/all-MiniLM-L6-v2'
model = SentenceTransformer(model_name)
print("SentenceTransformer model loaded successfully.")

# --- 3. Prepare Article Texts for Embedding ---
if 'articles' in locals() and articles:
    corpus_texts = [article['text'] for article in articles]

    # --- 4. Create Embeddings for All Articles ---
    print(f"\nCreating embeddings for {len(corpus_texts)} articles...")
    corpus_embeddings = model.encode(corpus_texts, convert_to_tensor=True, show_progress_bar=True)
    print("Embeddings created successfully.")

    # --- 5. Define the Search Function ---
    def search_articles(query, top_k=5):
        print(f"\nSearching for top {top_k} results for query: '{query}'")
        query_embedding = model.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
        top_results = torch.topk(cos_scores, k=min(top_k, len(corpus_texts)))

        print("--- Search Results ---")
        # Keep track of the retrieved articles to pass to the next agent
        retrieved_articles = []
        for score, idx in zip(top_results[0], top_results[1]):
            article_index = idx.item()
            matched_article = articles[article_index]
            retrieved_articles.append(matched_article) # Save the matched article

            print(f"Accession ID: {matched_article['accession_id']} (Score: {score:.4f})")
            print(f"Text: {matched_article['text'][:500].strip()}...\n")
        return retrieved_articles

    # --- 6. Test the Retriever Agent and Store Results ---
    test_query = "Transformer-based models for protein folding"
    # Store the results from the search to use in the next step
    retrieved_articles_for_summary = search_articles(test_query)

else:
    print("The 'articles' list is not defined or is empty. Please run the Step 1 code first.")
from transformers import pipeline

# --- 2. Load the Summarization Pipeline ---
# We're using 't5-small', a lightweight and effective model for summarization, as suggested.
try:
    summarizer = pipeline("summarization", model="t5-small")
    print("Summarization pipeline loaded successfully.")
except Exception as e:
    print(f"Error loading summarization pipeline: {e}")
    summarizer = None

# --- 3. Define the Summarization Function ---
def summarize_articles(articles_to_summarize):
    """
    Generates and prints a summary for each article in the provided list.
    """
    if not articles_to_summarize:
        print("No articles were provided to summarize.")
        return

    print("\n--- Generating Summaries ---")
    for article in articles_to_summarize:
        # The full text can be very long, so we'll summarize the first ~1000 characters
        # to ensure good performance and meaningful context.
        text_to_summarize = article['text'][:1024]
        accession_id = article['accession_id']

        print(f"\nSummarizing article: {accession_id}...")

        # Generate the summary with length constraints to match the case study's requirements.
        summary = summarizer(
            text_to_summarize,
            max_length=100, # Max length of the summary
            min_length=30,  # Min length of the summary
            do_sample=False,
            truncation=True
        )

        # The output is a list with a dictionary, so we extract the summary text.
        summary_text = summary[0]['summary_text']

        print(f"Accession ID: {accession_id}")
        print(f"Summary: {summary_text}")

# --- 4. Summarize the Retrieved Articles ---
# Use the 'retrieved_articles_for_summary' list that was created in Step 2.
if 'retrieved_articles_for_summary' in locals() and summarizer:
    summarize_articles(retrieved_articles_for_summary)
else:
    print("\nThe 'retrieved_articles_for_summary' list is not available or the summarizer failed to load.")
    print("Please ensure Step 2 ran correctly.")
def summarize_articles_and_return(articles_to_summarize):
    """
    Generates summaries and returns them in a list of dictionaries.
    """
    if not articles_to_summarize:
        print("No articles were provided to summarize.")
        return []

    summaries_data = []
    print("\n--- Generating and Storing Summaries ---")
    for article in articles_to_summarize:
        text_to_summarize = article['text'][:1024]
        accession_id = article['accession_id']

        summary = summarizer(
            text_to_summarize,
            max_length=100,
            min_length=30,
            do_sample=False,
            truncation=True
        )
        summary_text = summary[0]['summary_text']

        summaries_data.append({
            'accession_id': accession_id,
            'summary': summary_text
        })
        print(f"Generated summary for {accession_id}")
    return summaries_data

# Run the revised summarizer function
if 'retrieved_articles_for_summary' in locals() and summarizer:
    generated_summaries = summarize_articles_and_return(retrieved_articles_for_summary)
else:
    generated_summaries = []
    print("\nCould not generate summaries. Please ensure previous steps ran correctly.")

# --- Step 4: Verifier Agent Code ---

# 1. Load the Zero-Shot Classification Pipeline
try:
    # Using the suggested lightweight model
    classifier = pipeline("zero-shot-classification", model="distilbert-base-uncased")
    print("\nZero-shot classification pipeline loaded successfully.")
except Exception as e:
    print(f"Error loading zero-shot pipeline: {e}")
    classifier = None

# 2. Define Candidate Labels
# These are the themes we want to categorize the summaries into.
candidate_labels = ['Deep Learning', 'Clinical Trial', 'Traditional Methods']

# 3. Define the Verification Function
def verify_themes(summaries_to_verify):
    """
    Classifies each summary into one of the candidate labels.
    """
    if not summaries_to_verify:
        print("No summaries were provided to verify.")
        return

    print("\n--- Verifying Themes for Summaries ---")
    for item in summaries_to_verify:
        summary = item['summary']
        accession_id = item['accession_id']

        # The classifier returns scores for each label.
        results = classifier(summary, candidate_labels)

        # The first label in the returned list has the highest score.
        top_theme = results['labels'][0]
        top_score = results['scores'][0]

        print(f"\nAccession ID: {accession_id}")
        print(f"Summary: {summary}")
        print(f"Predicted Theme: {top_theme} (Score: {top_score:.4f})")

# 4. Verify the themes of the summaries we just generated
if generated_summaries and classifier:
    verify_themes(generated_summaries)
def generate_formatted_report(query, top_k=3):
    """
    Orchestrates the full multi-agent workflow and prints a visually
    structured report of the findings.

    Args:
        query (str): The research query to process.
        top_k (int): The number of top articles to retrieve.
    """
    print("=" * 80)
    print(f"🔬 STARTING NEW REPORT FOR QUERY: '{query}'")
    print("=" * 80)

    # --- AGENT 1: RETRIEVER ---
    # Retrieve the top_k most relevant articles based on the query.
    print(f"\n[1/3] Searching for the top {top_k} most relevant articles...")
    retrieved_articles = search_articles(query, top_k=top_k)

    if not retrieved_articles:
        print("\n--> No relevant articles found. Report complete.")
        return

    # --- AGENT 2: SUMMARIZER ---
    # Generate a concise summary for each retrieved article.
    print("\n[2/3] Generating a summary for each article...")
    summaries_data = summarize_articles_and_return(retrieved_articles)

    # --- AGENT 3: VERIFIER ---
    # Classify each summary into a predefined theme.
    print("\n[3/3] Analyzing summaries to determine themes...")
    final_results = []
    for item in summaries_data:
        classification = classifier(item['summary'], candidate_labels)
        item['theme'] = classification['labels'][0]
        item['theme_score'] = classification['scores'][0]
        final_results.append(item)

    print("\n--> Analysis complete. Generating final report...")

    # --- FINAL REPORT ---
    # Print the collected and analyzed data in a structured format.
    print("\n" + "=" * 80)
    print("✅ FINAL REPORT: Top Results & Analysis")
    print("-" * 80)

    for i, result in enumerate(final_results, 1):
        print(f"\n--- RESULT #{i} ---")
        print(f"📄 Accession ID: {result['accession_id']}")
        print(f"\n📝 Summary: \n{result['summary']}")
        print(f"\n🏷️  Predicted Theme: {result['theme']} (Confidence: {result['theme_score']:.2%})")
        print("-" * 80)

# --- Example Usage ---
# You can test the report generation with any of the sample queries.
final_query = "Clinical trial outcomes for monoclonal antibodies in oncology"
generate_formatted_report(final_query)