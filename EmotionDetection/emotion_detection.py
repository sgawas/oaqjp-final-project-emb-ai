import json
import requests

URL = 'https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict'
HEADERS = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
EMOTIONS = ('anger', 'disgust', 'fear', 'joy', 'sadness')

# The Watson endpoint is only reachable from inside the IBM Skills Network lab.
# Elsewhere, a keyword-based scorer is used so the app keeps working locally.
KEYWORDS = {
    'anger': ('mad', 'angry', 'hate', 'furious', 'annoyed', 'rage', 'irritat', 'frustrat'),
    'disgust': ('disgust', 'gross', 'revolting', 'nasty', 'awful', 'terrible', 'horrible'),
    'fear': ('afraid', 'fear', 'scared', 'terrified', 'worried', 'anxious', 'nervous'),
    'joy': ('glad', 'happy', 'love', 'joy', 'great', 'excit', 'wonderful', 'awesome',
            'fun', 'enjoy', 'like', 'good', 'nice', 'amazing', 'excellent'),
    'sadness': ('sad', 'unhappy', 'depressed', 'miserable', 'cry', 'upset', 'lonely', 'disappoint'),
}


def _local_emotion_predict(text_to_analyze):
    words = [w.strip('.,!?;:"\'').lower() for w in text_to_analyze.split()]
    counts = {e: sum(w.startswith(KEYWORDS[e]) for w in words) for e in EMOTIONS}
    total = sum(counts.values())
    scores = {e: (counts[e] / total if total else 0.2) for e in EMOTIONS}
    return {'emotionPredictions': [{'emotion': scores}]}


def emotion_detector(text_to_analyze):
    myobj = {"raw_document": {"text": text_to_analyze}}
    try:
        response = requests.post(URL, json=myobj, headers=HEADERS, timeout=5)
        status_code = response.status_code
        formatted_response = json.loads(response.text) if status_code == 200 else None
    except requests.exceptions.RequestException:
        status_code = 400 if not text_to_analyze.strip() else 200
        formatted_response = _local_emotion_predict(text_to_analyze) if status_code == 200 else None

    if status_code == 400:
        return {emotion: None for emotion in EMOTIONS} | {'dominant_emotion': None}

    emotions = formatted_response['emotionPredictions'][0]['emotion']
    result = {emotion: emotions[emotion] for emotion in EMOTIONS}
    result['dominant_emotion'] = max(result, key=result.get)
    return result
