from flask import Flask, request, jsonify

from translator import translate_to_english
from training.utils.predictor import predict_complaint


app = Flask(__name__)


# =========================================================
# Health Check
# =========================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Civic Grievance AI API",
        "status": "running"
    })


# =========================================================
# Complaint Prediction
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # -------------------------------------------------
        # Get JSON data
        # -------------------------------------------------

        data = request.get_json()

        if not data:

            return jsonify({
                "error": "Request body must contain JSON"
            }), 400


        text = data.get("text")

        language = data.get(
            "language",
            "en-IN"
        )


        # -------------------------------------------------
        # Validate complaint text
        # -------------------------------------------------

        if not text:

            return jsonify({
                "error": "Complaint text is required"
            }), 400


        # Remove unnecessary spaces
        text = text.strip()


        # -------------------------------------------------
        # Translation
        # -------------------------------------------------

        if language != "en-IN":

            translation = translate_to_english(
                text,
                language
            )

            print("\nTranslation response:")
            print(translation)


            # ---------------------------------------------
            # Validate Translation Response
            # ---------------------------------------------

            if not translation:

                return jsonify({
                    "error":
                        "Translation service returned an empty response"
                }), 500


            if "translated_text" not in translation:

                return jsonify({

                    "error":
                        "translated_text not found in translation response",

                    "translation_response":
                        translation

                }), 500


            english_text = translation[
                "translated_text"
            ]

        else:

            english_text = text


        # -------------------------------------------------
        # ML Prediction + Address NER
        # -------------------------------------------------

        result = predict_complaint(
            english_text
        )


        print("\nAI Prediction Result:")
        print(result)


        # -------------------------------------------------
        # Validate Result
        # -------------------------------------------------

        if not result:

            return jsonify({

                "error":
                    "AI model returned an empty result"

            }), 500


        # -------------------------------------------------
        # Final Response
        # -------------------------------------------------

        return jsonify({

            # ---------------------------------------------
            # Original Complaint
            # ---------------------------------------------

            "original_text":
                text,


            # ---------------------------------------------
            # Input Language
            # ---------------------------------------------

            "language":
                language,


            # ---------------------------------------------
            # English Translation
            # ---------------------------------------------

            "english_text":
                english_text,


            # ---------------------------------------------
            # Category Prediction
            # ---------------------------------------------

            "category":
                result.get("category"),

            "category_confidence":
                result.get("category_confidence"),


            # ---------------------------------------------
            # Priority Prediction
            # ---------------------------------------------

            "priority":
                result.get("priority"),

            "priority_confidence":
                result.get("priority_confidence"),


            # ---------------------------------------------
            # Department
            # ---------------------------------------------

            "department":
                result.get("department"),


            # ---------------------------------------------
            # Address NER Results
            # ---------------------------------------------

            "location_entities":
                result.get(
                    "location_entities",
                    []
                ),


            # ---------------------------------------------
            # Structured Address
            # ---------------------------------------------

            "address":
                result.get(
                    "address",
                    {}
                )

        }), 200


    # =====================================================
    # Error Handling
    # =====================================================

    except Exception as e:

        print("\nERROR:")
        print(str(e))

        return jsonify({

            "error":
                str(e)

        }), 500


# =========================================================
# Start Flask Server
# =========================================================

if __name__ == "__main__":

    app.run(

        debug=True,

        host="0.0.0.0",

        port=5000

    )