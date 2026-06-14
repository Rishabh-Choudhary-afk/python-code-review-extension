import sys, json

with open("/usershome/cs671_user2/code_review_project/data/labels/raw_labels.jsonl") as f:
    for i, line in enumerate(f):
        if i >= 2:
            break
        row = json.loads(line)
        print(f'=== Example {i+1}: {row["id"]} (source: {row["source"]}) ===')
        print(f'Status: {row["status"]}')
        print(f'Teacher silent: {row["teacher_silent"]}')
        print(f'Raw findings ({len(row["raw_findings"])}):')
        print(json.dumps(row["raw_findings"], indent=2))
        print(f'Valid findings ({len(row["valid_findings"])}):')
        print(json.dumps(row["valid_findings"], indent=2))
        print(f'Validation issues: {row["issues"]}')
        print(f'Code snippet: {row["code"][:200]}')
        print()
