import json, random

random.seed(99)
samples = []

with open('dataset_bigvul.jsonl') as f:
    for line in f:
        s = json.loads(line)
        if s['split'] == 'test' and s['label'] == 1:
            samples.append(s)

random.shuffle(samples)
s = samples[0]

with open('real_vuln.c', 'w') as f:
    f.write(s['code'])

print('CVE:', s['cve_id'])
print('CWE:', s['cwe_ids'])
print('Repo:', s['repo_name'])
print('Chars:', len(s['code']))
print('Saved to real_vuln.c')