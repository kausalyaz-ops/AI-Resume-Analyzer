"""
Foundation Models Assignment
"""

def estimate_cost(input_tokens, output_tokens, price_in, price_out):
    input_cost = (input_tokens / 1_000_000) * price_in
    output_cost = (output_tokens / 1_000_000) * price_out
    return input_cost + output_cost

models = [
    ['GPT-4.1','OpenAI','Closed','1M','Coding, tool use'],
    ['Claude Sonnet','Anthropic','Closed','1M','Long document analysis'],
    ['Llama 3.1','Meta','Open Weight','128K','Self-hosting'],
    ['Gemini 2.5 Pro','Google','Closed','1M','Multimodal reasoning']
]

print('FOUNDATION MODELS COMPARISON')
for m in models:
    print(m)

monthly_cost = estimate_cost(45000000,12000000,2,8)
print('\nEstimated Monthly Cost = $', monthly_cost)
