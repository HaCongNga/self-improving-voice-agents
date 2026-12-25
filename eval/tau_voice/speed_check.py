"""usage: TAU2_DIR=... speed_check.py URL MODEL
Time a ~3k-token tau-style prompt twice on a server: the second call shows whether the prompt cache works."""
import os, sys, time, requests
url, model = sys.argv[1], sys.argv[2]
pol = open(os.path.join(os.environ['TAU2_DIR'], 'data/tau2/domains/retail/policy.md')).read()  # tau's retail policy
msgs = [{"role": "system", "content": pol + "\n\n" + pol}, {"role": "user", "content": "Hi, I need help with an order."}]
for i in range(2):
    t = time.time()
    r = requests.post(f"{url}/chat/completions", json={"model": model, "messages": msgs, "temperature": 0, "max_tokens": 20,
                      "chat_template_kwargs": {"enable_thinking": False}}, timeout=120).json()
    print(f"call {i+1}: {time.time()-t:.2f} s, prompt {r['usage']['prompt_tokens']} tokens")
