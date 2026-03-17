from flask import Flask, request, jsonify
import joblib
import numpy as np
import re
import random
from sklearn.metrics.pairwise import cosine_similarity

model = joblib.load("dna_logistic_model.pkl")
sim_vectorizer = joblib.load("similarity_vectorizer.pkl")
X_sim = joblib.load("similarity_matrix.pkl")
df_cancer = joblib.load("cancer_database.pkl")

app = Flask(__name__)

def get_kmers(sequence, k=6):
    return " ".join(sequence[i:i+k] for i in range(len(sequence)-k+1))

def extract_mutation_from_description(description):
    genes = ["TP53","KRAS","EGFR","BRCA1","BRCA2","HER2","APC","PTEN"]
    for gene in genes:
        if re.search(rf"\b{gene}\b", description, re.IGNORECASE):
            return gene
    return "Unknown"

def predict_sequence(sequence):

    sequence = sequence.upper()

    if len(sequence) < 50:
        return {"Error":"Minimum 50 base pairs required"}

    if not set(sequence).issubset(set("ACGT")):
        return {"Error":"Invalid DNA characters"}

    kmers = get_kmers(sequence)
    pred = model.predict([kmers])[0]

    if pred == 0:
        return {
            "Status":"Healthy",
            "Type":"Healthy",
            "Mutation":"-",
            "Description":"No pathogenic alteration detected",
            "Risk Level":"Low"
        }

    input_vec = sim_vectorizer.transform([kmers])
    similarities = cosine_similarity(input_vec, X_sim)[0]
    idx = similarities.argmax()

    row = df_cancer.iloc[idx]
    mutation = extract_mutation_from_description(row['description'])

    return {
        "Status":"Cancer",
        "Type":row['cancer_type'],
        "Mutation":mutation,
        "Description":row['description'],
        "Risk Level":row['risk_level']
    }

# API
@app.route("/")
def home():
    return jsonify({"message": "API Running 🚀"})

@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.get_json()

    if not data or "sequence" not in data:
        return jsonify({"error": "DNA sequence required"}), 400

    sequence = data["sequence"]

    result = predict_sequence(sequence)

    return jsonify(result)

app.run(host="0.0.0.0", port=10000)