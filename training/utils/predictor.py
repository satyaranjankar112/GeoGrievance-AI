import joblib
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(__file__))

# -----------------------------------------
# Import Address NER
# -----------------------------------------

from utils.address_ner import (
    extract_address,
    structure_address
)


# -----------------------------------------
# Load Models
# -----------------------------------------

category_model = joblib.load(
    "models/category_model.pkl"
)

priority_model = joblib.load(
    "models/priority_model.pkl"
)


# -----------------------------------------
# Department Mapping
# -----------------------------------------

departments = {

    "Road": "Public Works Department",

    "Water": "Water Supply Department",

    "Sanitation": "Municipal Sanitation Department",

    "Electricity": "Electricity Department",

    "Drainage": "Drainage Department"
}


# -----------------------------------------
# Prediction Function
# -----------------------------------------

def predict_complaint(text):

    # =========================================
    # Category Prediction
    # =========================================

    category = category_model.predict(
        [text]
    )[0]


    # =========================================
    # Category Confidence
    # =========================================

    if hasattr(category_model, "predict_proba"):

        category_probabilities = (
            category_model.predict_proba([text])[0]
        )

        category_confidence = (
            max(category_probabilities) * 100
        )

    else:

        category_confidence = None


    # =========================================
    # Priority Prediction
    # =========================================

    priority = priority_model.predict(
        [text]
    )[0]


    # =========================================
    # Priority Confidence
    # =========================================

    if hasattr(priority_model, "predict_proba"):

        priority_probabilities = (
            priority_model.predict_proba([text])[0]
        )

        priority_confidence = (
            max(priority_probabilities) * 100
        )

    else:

        priority_confidence = None


    # =========================================
    # Department
    # =========================================

    department = departments.get(
        category,
        "Municipal Administration"
    )


    # =========================================
    # Address / Location NER
    # =========================================

    location_entities = extract_address(
        text
    )

    structured_address = structure_address(
        location_entities
    )


    # =========================================
    # Final Result
    # =========================================

    return {

        # ---------------------------------
        # Original Complaint
        # ---------------------------------

        "complaint": text,


        # ---------------------------------
        # Category
        # ---------------------------------

        "category": category,

        "category_confidence": (
            round(category_confidence, 2)
            if category_confidence is not None
            else None
        ),


        # ---------------------------------
        # Priority
        # ---------------------------------

        "priority": priority,

        "priority_confidence": (
            round(priority_confidence, 2)
            if priority_confidence is not None
            else None
        ),


        # ---------------------------------
        # Department
        # ---------------------------------

        "department": department,


        # ---------------------------------
        # Location Entities
        # ---------------------------------

        "location_entities": location_entities,


        # ---------------------------------
        # Structured Address
        # ---------------------------------

        "address": structured_address
    }


# -----------------------------------------
# Test
# -----------------------------------------

if __name__ == "__main__":

    complaint = (
        "There is a huge pothole near ITER Gate, "
        "Jagamara, Bhubaneswar, Odisha 751030"
    )

    result = predict_complaint(
        complaint
    )

    print("\nPrediction Result:\n")

    print(result)