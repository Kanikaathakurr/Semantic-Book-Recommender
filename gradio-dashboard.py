import pandas as pd
import numpy as np
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

import gradio as gr

load_dotenv()

books = pd.read_csv("books_with_emotions.csv")
books["large_thumbnail"]=books["thumbnail"]+"&fife=w800"
books["large_thumbnail"]=np.where(
    books["large_thumbnail"].isna(),
    "cover-not-found.jpg",
    books["large_thumbnail"],
)

# Load the tagged descriptions text file as a LangChain document
raw_documents = TextLoader("tagged_description.txt").load()

# Split the single large document into individual book descriptions using newline as separator
# chunk_size=1 is the minimum allowed value (tutor used 0 but newer LangChain is stricter)
text_splitter = CharacterTextSplitter(separator="\n", chunk_size=1, chunk_overlap=0)
documents = text_splitter.split_documents(raw_documents)

# Convert each book description into a vector embedding and store in Chroma vector database
# Using HuggingFace's free local model instead of OpenAI (no API key or charges needed)
db_books = Chroma.from_documents(documents, HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))


def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
) -> pd.DataFrame:
    # Search vector DB for top-k most semantically similar books to the query
    recs = db_books.similarity_search_with_score(query, k=initial_top_k)

    # Extract ISBN from each result's page content and convert to int
    books_list = [int(rec[0].page_content.strip('"').split()[0]) for rec in recs]

    # Filter main books dataframe to only recommended ISBNs
    book_recs = books[books["isbn13"].isin(books_list)].head(final_top_k)

    # Filter by category if not "All"
    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category].head(final_top_k)
    else:
        book_recs = book_recs.head(final_top_k)

    # Sort by emotional tone if specified
    if tone == "Happy":
        book_recs.sort_values(by="joy", ascending=False, inplace=True)
    elif tone == "Surprising":
        book_recs.sort_values(by="surprise", ascending=False, inplace=True)
    elif tone == "Angry":
        book_recs.sort_values(by="anger", ascending=False, inplace=True)
    elif tone == "Suspenseful":
        book_recs.sort_values(by="fear", ascending=False, inplace=True)
    elif tone == "Sad":
        book_recs.sort_values(by="sadness", ascending=False, inplace=True)

    return book_recs


def recommend_books(
        query: str,
        category: str,
        tone: str
):
    # Get semantically similar books from vector DB
    recommendations = retrieve_semantic_recommendations(query, category, tone)
    results = []

    for _, row in recommendations.iterrows():
        description = row["description"]
        # Truncate description to first 30 words
        truncated_desc_split = description.split()
        truncated_description = " ".join(truncated_desc_split[:30]) + "..."

        # Format author names nicely
        authors_split = row["authors"].split(";")
        if len(authors_split) == 2:
            authors_str = f"{authors_split[0]} and {authors_split[1]}"
        elif len(authors_split) > 2:
            authors_str = f"{', '.join(authors_split[:-1])}, and {authors_split[-1]}"
        else:
            authors_str = row["authors"]

        # Build caption and append thumbnail + caption to results
        caption = f"{row['title']} by {authors_str}: {truncated_description}"
        results.append((row["large_thumbnail"], caption))

    return results

# Get sorted unique categories with "All" as first option
categories = ["All"] + sorted(books["simple_categories"].unique())


# Define available emotion filters for the UI
tones = ["All"] + ["Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

# Create the main Gradio dashboard
with gr.Blocks(theme=gr.themes.Glass()) as dashboard:

    # Add dashboard title
    gr.Markdown("# Semantic book recommender")

    # Place input components in a single row
    with gr.Row():

        # Text input for user's book description/query
        user_query = gr.Textbox(
            label="Please enter a description of a book:",
            placeholder="e.g., A story about forgiveness"
        )

        # Dropdown for category filtering
        category_dropdown = gr.Dropdown(
            choices=categories,
            label="Select a category:",
            value="All"
        )

        # Dropdown for emotion/tone filtering
        tone_dropdown = gr.Dropdown(
            choices=tones,
            label="Select an emotional tone:",
            value="All"
        )

        # Button to trigger recommendations
        submit_button = gr.Button("Find recommendations")

    # Add recommendations section heading
    gr.Markdown("## Recommendations")

    # Display recommended books as a gallery
    output = gr.Gallery(
        label="Recommended books",
        columns=8,
        rows=2
    )

    # Connect button click to recommendation function
    submit_button.click(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=output
    )

# Launch the Gradio app
if __name__ == "__main__":
    dashboard.launch()