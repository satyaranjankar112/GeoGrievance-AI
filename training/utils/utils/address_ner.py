from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    pipeline
)


# -----------------------------------------
# Model Name
# -----------------------------------------

MODEL_NAME = (
    "shiprocket-ai/open-indicbert-indian-address-ner"
)


# -----------------------------------------
# Load Tokenizer
# -----------------------------------------

print("Loading Address NER tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# -----------------------------------------
# Load Model
# -----------------------------------------

print("Loading Address NER model...")

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME
)


# -----------------------------------------
# Create NER Pipeline
# -----------------------------------------

ner_pipeline = pipeline(
    "token-classification",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)


print("Address NER model loaded successfully!")


# -----------------------------------------
# Extract Address Entities
# -----------------------------------------

def extract_address(text):

    results = ner_pipeline(text)

    entities = []

    for item in results:

        entity = {

            "text": item["word"],

            "label": item["entity_group"],

            "confidence": round(
                float(item["score"]) * 100,
                2
            )
        }

        entities.append(entity)

    return entities


# -----------------------------------------
# Structure Address
# -----------------------------------------

def structure_address(entities):

    address = {}

    for entity in entities:

        label = entity["label"].upper()

        text = entity["text"]

        if label not in address:

            address[label] = []

        address[label].append(text)

    return address


# -----------------------------------------
# Test
# -----------------------------------------

if __name__ == "__main__":

    text = (
        "There is a huge pothole near ITER Gate, "
        "Jagamara, Bhubaneswar, Odisha 751030"
    )

    entities = extract_address(text)

    print("\nExtracted Entities:\n")

    for entity in entities:

        print(entity)

    address = structure_address(entities)

    print("\nStructured Address:\n")

    print(address)