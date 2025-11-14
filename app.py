from flask import Flask, render_template, request
import pickle
from sentence_transformers import SentenceTransformer, util
import torch
import pandas as pd


app = Flask(__name__)

# -------------------------------------------------
# Loading model, embeddings, and dataset once at start
# -------------------------------------------------
model = SentenceTransformer(r"C:\New folder\bert_sentence_transformer_for_QnA\my_model\my_model")

doc_embeddings = torch.load(r"C:\New folder\bert_sentence_transformer_for_QnA\doc_embeddings.pt", map_location = "cpu")


df = pd.read_csv(r"C:\New folder\bert_sentence_transformer_for_QnA\e-commerce_dataset.csv")


@app.route("/", methods=["GET", "POST"]) # 'GET' is required for  showing the web page and 'POST' is used to enter inputs (like I did for entering input in the form).
#'GET' is used by default as a method in 'methods' parameter without explicitly mentioning it, but here I have mentioned it explicitly because, '/' is treated as a main page in 'Flask'. Since I wanted to display the results in the same main page; that's why I have to use 'GET' explicitly.
def home():
    results = []

    if request.method == "POST":
        query = request.form["user_query"]

        # Encode query
        q_emb = model.encode(query, convert_to_tensor=True)

        # Cosine similarity
        cos_scores = util.cos_sim(q_emb, doc_embeddings)[0]

        # Top 3 results
        top_results = torch.topk(cos_scores, k=3)

        for score, idx in zip(top_results.values, top_results.indices):
            idx = idx.item()

            results.append({
                "question": df.loc[idx, "question"],
                "answer": df.loc[idx, "answer"],
                "score": float(score)
            })

    return render_template("index.html", results=results)


if __name__ == "__main__":
    app.run(debug=True)
