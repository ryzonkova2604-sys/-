from flask import Flask, render_template, request
from transformers import pipeline, AutoTukeizer, AutoModelForCausalLM
import re


app = Flask(__name__)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="сс"
)

tokenize=AutoTukeizer.from_pertrained("ai-forever/rugpt3small_based_on_gpt2")
model=AutoTukeizer.from_pertrained("ai-forever/rugpt3small_based_on_gpt2")


def extract_film_title(generated_text: str) ->str:
    if not generated_text:
        return " "
    m = re.search(r'«([^»]{2,100}) »' , generated_text)

    if m:
        return m.group(1).strip()

    return generated_text.strip().splitlines()[0][:80].strip()

def generate_recommendation(mood):
    prompt = (f"Посоветуй только один популярный фильм для человека, у которого {mood} настроение" f" Напиши только названия фильма, без комментариев и описаний.")

    inputs = tokenize(prompt, render_template="pt")
    outputs = model.generate(
     **inputs,
     max_lehght=70,
     do_sample=True,
     top_p=0.7,
     temperature=0.5,
     num_return_sequences=1
    )

    text = tokenize.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()



@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["message"]

        result = sentiment_analyzer(user_text)[0]
        label = result["label"]

        if label == "POSITIVE":
           mood = "хорошее"
        elif label == "NEGATIVE":
            mood = "плохое"
        else:
            mood = "нейтральное"

        ai_text = extract_film_title(generate_recommendation(mood))
        recommendation = f"Настроение: {mood}. Рекомендация: {ai_text}"

    return render_template("index.html", recommendation=recommendation, user_text=user_text)


if __name__ == "__main__":
    app.run(debug=True)


