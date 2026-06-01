import os
import shutil
import argparse

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

from get_embedding_function import (
    get_embedding_function
)

DATA_PATH = "data"
CHROMA_PATH = "chroma"

# Loading all documents containing captions
def load_documents():
    docs = []

    # Iterating through folders
    for folder in os.listdir(DATA_PATH):

        folder_path = os.path.join(
            DATA_PATH,
            folder
        )

        if not os.path.isdir(folder_path):
            continue

        # Iterating through files and choosing captions only by naming convention
        for file in os.listdir(folder_path):

            if not file.endswith(".caption.txt"):
                continue

            path = os.path.join(
                folder_path,
                file
            )

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as f:
                caption = f.read().strip()

            image_name = file.replace(
                ".caption.txt",
                ""
            )

            # Building up the document list
            docs.append(
                Document(
                    page_content=caption,
                    metadata={
                        "folder": folder,
                        "image": image_name
                    }
                )
            )

    return docs

# Adding captions to a Chroma database
def add_to_chroma(documents):
    # Initializing the database and the embedding function of choice
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_function()
    )

    ids = []

    # Adding document metadata for quick future use during queries
    for doc in documents:

        ids.append(
            f"{doc.metadata['folder']}/"
            f"{doc.metadata['image']}"
        )

    db.add_documents(
        documents,
        ids=ids
    )

    # Saving the database
    db.persist()

    print(
        f"Added {len(documents)} images"
    )

# Clearing the database in case dataset changes
def clear_db():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)


def main():
    # Argument parser for console arguments as a simple way of having an option to clear database
    # without UI
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    if args.reset:
        clear_db()

    # Loading documents
    docs = load_documents()
    add_to_chroma(docs)


if __name__ == "__main__":
    main()