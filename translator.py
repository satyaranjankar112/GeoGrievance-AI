import os
import requests

# pyrefly: ignore [missing-import]
from dotenv import load_dotenv


# =========================================================
# Load API Key
# =========================================================

load_dotenv("api.env")

API_KEY = os.getenv("SARVAM_API_KEY")

URL = "https://api.sarvam.ai/translate"


# =========================================================
# Headers
# =========================================================

headers = {
    "api-subscription-key": API_KEY,
    "Content-Type": "application/json"
}


# =========================================================
# Translation Function
# =========================================================

def translate_to_english(text, source_lang):

    # -----------------------------------------------------
    # Check API key
    # -----------------------------------------------------

    if not API_KEY:

        raise Exception(
            "SARVAM_API_KEY not found. "
            "Check your api.env file."
        )


    # -----------------------------------------------------
    # Convert language code
    # -----------------------------------------------------

    # If Postman sends or-IN,
    # convert it to Sarvam's Odia code.

    if source_lang == "or-IN":
        source_lang = "od-IN"


    # -----------------------------------------------------
    # Request Payload
    # -----------------------------------------------------

    payload = {

        "input": text,

        "source_language_code":
            source_lang,

        "target_language_code":
            "en-IN"
    }


    # -----------------------------------------------------
    # Send Request to Sarvam
    # -----------------------------------------------------

    response = requests.post(

        URL,

        headers=headers,

        json=payload,

        timeout=30
    )


    # -----------------------------------------------------
    # Debug Information
    # -----------------------------------------------------

    print("--------------------------------")
    print("Sarvam Status Code:")
    print(response.status_code)

    print("Sarvam Response:")
    print(response.text)

    print("--------------------------------")


    # -----------------------------------------------------
    # Handle API Errors
    # -----------------------------------------------------

    if response.status_code != 200:

        raise Exception(
            f"Sarvam API Error "
            f"{response.status_code}: "
            f"{response.text}"
        )


    # -----------------------------------------------------
    # Convert Response to JSON
    # -----------------------------------------------------

    result = response.json()


    # -----------------------------------------------------
    # Check translated_text
    # -----------------------------------------------------

    if "translated_text" not in result:

        raise Exception(
            "Sarvam response does not contain "
            "'translated_text'. "
            f"Response: {result}"
        )


    # -----------------------------------------------------
    # Return Response
    # -----------------------------------------------------

    return result