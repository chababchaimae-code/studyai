import os, json
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


app = Flask(__name__)
CORS(app)


client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)


def build_prompt(text: str) -> str:
    return f"""
Réponds UNIQUEMENT avec un JSON valide.

Tu DOIS inclure summary ET quiz.
Tu n'as PAS le droit d'omettre quiz.

Si tu ne sais pas, invente des questions simples.

Format EXACT :
{{
  "summary": ["...", "...", "..."],
  "quiz": [
    {{
      "question": "...",
      "options": ["A. ...","B. ...","C. ...","D. ..."],
      "correct": 0
    }},
    {{
      "question": "...",
      "options": ["A. ...","B. ...","C. ...","D. ..."],
      "correct": 1
    }},
    {{
      "question": "...",
      "options": ["A. ...","B. ...","C. ...","D. ..."],
      "correct": 2
    }}
  ]
}}

AUCUNE EXCEPTION.
TEXTE : {text[:2000]}
""

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    text = data.get('text', '')


    if not text.strip():
        return jsonify({'error': 'Texte vide'}), 400


    try:
        completion = client.chat.completions.create(
            model="mistralai/Mistral-7B-Instruct-v0.2:featherless-ai",
            messages=[{"role": "user", "content": build_prompt(text)}],
            max_tokens=1500,
            temperature=0.3,
        )


        raw = completion.choices[0].message.content


        start = raw.index('{')
        depth = 0
        end = start
        for i, ch in enumerate(raw[start:], start):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break


        result = json.loads(raw[start:end])
        return jsonify(result)


    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)


