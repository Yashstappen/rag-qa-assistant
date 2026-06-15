import requests 
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def embed(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={ 
        "model":"bge-m3",
        "input":text_list 
    })
    embedding = r.json()["embeddings"]
    return embedding


def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", 
    json={ 
        "model":"llama3.2:3b",
        "prompt":prompt,
        "stream":False
    })
    response = r.json()
    return response["response"]

df = joblib.load("embeddings.joblib")

#Creating embeddings for queries given by the user
query = input("Enter your query: ")
query_embedding = embed([query])[0] #getting the embedding for the query, which is a list of lists, so we take the first element(and only)
# print(query_embedding)
# print(np.vstack(df['embedding'].values)) #converting the existing 1024 1D vectors into 2D arrays 

#Finding the cosines similarity between the query embedding and the embeddings of the chunks in the dataframe
similarities = cosine_similarity(np.vstack(df['embedding']),[query_embedding]).flatten()
# print(similarities)
top_results = 10
max_index = similarities.argsort()[::-1][0:top_results]

new_df = df.iloc[max_index]
# print(new_df[['Text']]) 

# for index,item in new_df.iterrows():
#     print(index, item['Text'], item['Start'], item['End'])

context = new_df[['text', 'start', 'end']].to_json(orient='records')
prompt = f"""
You are a helpful assistant that answers questions based on the following context.
According to the context, queries, time stamps, and other relevant information are provided. Use this information to provide accurate and concise answers to the user's questions. Answer it in the most human-like way possible.

Here are some relevant chunks of information:
{context}

The user now asks the following question:
{query}

Answer the question based only on the context. If the answer is not present, say you don't know. Do not give info from anything other than the context, and never mention anything about the data you've been provided with, just either provide the answer with the required necesities or say you're not sure about that
If the answer is present, provide the answer along with the Start and End positions of the chunk(s) used.
Try not to say things about about checking out specific chunks, but rather just provide the answer in a human-like way, like providing the answer and then saying something like, when the info starts at and ends at with their specific time stamps in quotes, if the info is based off of multiple chunks, then provide the answer and then say something like, the info is based off of multiple chunks, with the following time stamps in quotes, and then provide the time stamps. 
"""


with open ("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)

with open ("response.txt", "w", encoding="utf-8") as f:
    f.write(response)
