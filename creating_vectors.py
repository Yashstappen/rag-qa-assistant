import requests 
import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def embed(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={ #using bge-m3 for embedding
        "model":"bge-m3",
        "input":text_list #using input instead of text to input a list of strings
    })
    embedding = r.json()["embeddings"]
    return embedding #returns list of lists of the embeddings for each string in the input list

# a = embed(["Cat sat on a mat", "Dog ran on a log"])
# print(a)

jsons = os.listdir("newjsons")
my_list = [] #stroing all the chunks with embeddings in a list

for json_file in jsons:
    with open(f"newjsons/{json_file}") as f:
        content = json.load(f)
    embeddings = embed([c["text"] for c in content["chunks"]]) #passing Text inside chunks which is inside all the json files
    for i, chunk in enumerate(content["chunks"]): #using enumerate to get the index of each chunk
        chunk['embedding'] = embeddings[i]
        my_list.append(chunk)

df = pd.DataFrame.from_records(my_list) #creating a dataframe from the list of chunks with embeddings
# print(df.head())

#Creating a joblib to file to save all the embeddings at one place
joblib.dump(df,"embeddings.joblib")

