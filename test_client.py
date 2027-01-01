import requests

res = requests.post(
    "http://127.0.0.1:8000/ask",
    json={"prompt": "What is the current local date and time?", "max_steps": 5}
)
print(res.json()["answer"])