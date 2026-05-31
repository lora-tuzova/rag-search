import argparse
import os
from collections import defaultdict

import matplotlib.pyplot as plt
from PIL import Image

from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama

from get_embedding_function import get_embedding_function


CHROMA_PATH = "chroma"
DATA_PATH = "data"


PROMPT = """
You are an image retrieval assistant.

Use ONLY the context below:

{context}

Question: {question}
"""


def find_image_path(folder, image_name):
    folder_path = os.path.join(DATA_PATH, folder)

    extensions = [".jpg", ".jpeg", ".png", ".webp"]

    for ext in extensions:
        path = os.path.join(folder_path, image_name + ext)
        if os.path.exists(path):
            return path

    return None



def display_images(results):
    grouped = defaultdict(list)

    for doc, score in results:
        folder = doc.metadata["folder"]
        image = doc.metadata["image"]

        image_path = find_image_path(folder, image)

        if image_path:
            grouped[folder].append((image_path, score))

    for folder, items in grouped.items():

        cols = min(3, len(items))
        rows = (len(items) + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
        fig.suptitle(f"Folder: {folder}", fontsize=16)

        # normalize axes to list
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1:
            axes = list(axes)
        else:
            axes = axes.flatten()

        # turn all off first
        for ax in axes:
            ax.axis("off")

        # fill images
        for ax, (img_path, score) in zip(axes, items):
            img = Image.open(img_path)
            ax.imshow(img)
            ax.set_title(f"score={score:.4f}")
            ax.axis("off")

        plt.tight_layout()
        plt.show()



def query_rag(query_text: str):

    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_function()
    )

    # retrieve images
    results = db.similarity_search_with_score(query_text, k=8)

    # show images grouped by folder
    display_images(results)

    # build text context for LLM
    context = "\n".join(
        [doc.page_content for doc, _ in results]
    )

    prompt = ChatPromptTemplate.from_template(PROMPT).format(
        context=context,
        question=query_text
    )

    llm = Ollama(model="mistral")
    response = llm.invoke(prompt)

    print("\n")
    print("ANSWER:")
    print("\n\n")
    print(response)

    print("\n")
    print("SOURCES:")

    for doc, score in results:
        print(
            f"{doc.metadata['folder']}/"
            f"{doc.metadata['image']} "
            f"(score={score:.4f})"
        )



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    args = parser.parse_args()

    query_rag(args.query)