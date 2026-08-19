import requests, pandas as pd

df = pd.DataFrame(requests.get(
    "https://www.neuronpedia.org/api/explanation/export?modelId=gpt2-small&saeId=7-res-jb"
).json()).rename(columns={"index": "feature"})
df["description"] = df["description"].str.lower()

q = input("keyword (e.g. anger, poetry, science): ").lower()
matches = df[df.description.str.contains(q)]
print(f"\nFound {len(matches)} features containing '{q}':\n")
print(matches[["feature", "description"]].head(20).to_string())