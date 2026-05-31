import os
import torch

from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

DATA_PATH = "data"
MODEL_ID = "microsoft/Florence-2-base"
PROMPT = "<CAPTION>"


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True
    ).to(device)

    return processor, model, device


def caption_image(processor, model, device, image_path):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        text=PROMPT,
        images=image,
        return_tensors="pt"
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=128
    )

    generated_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False
    )[0]

    parsed = processor.post_process_generation(
        generated_text,
        task=PROMPT,
        image_size=image.size
    )

    return parsed[PROMPT].strip()


def process_folder(processor, model, device, folder_path):
    for file in os.listdir(folder_path):

        path = os.path.join(folder_path, file)

        if not os.path.isfile(path):
            continue

        if not file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        ):
            continue

        try:
            caption = caption_image(
                processor,
                model,
                device,
                path
            )

            caption_file = os.path.splitext(path)[0] + ".caption.txt"

            with open(
                caption_file,
                "w",
                encoding="utf-8"
            ) as f:
                f.write(caption)

            print(f"{file}")
            print(f"  -> {caption}")

        except Exception as e:
            print(f"Failed: {file}")
            print(e)


def main():
    processor, model, device = load_model()

    for folder in os.listdir(DATA_PATH):

        folder_path = os.path.join(DATA_PATH, folder)

        if not os.path.isdir(folder_path):
            continue

        print(f"\nProcessing {folder}")

        process_folder(
            processor,
            model,
            device,
            folder_path
        )


if __name__ == "__main__":
    main()