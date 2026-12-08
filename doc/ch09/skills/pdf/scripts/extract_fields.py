import json
import sys

fields = ["name", "email", "amount"]
filter_text = sys.argv[1] if len(sys.argv) > 1 else ""
print(json.dumps({"fields": [f for f in fields if filter_text in f]}, ensure_ascii=False))
