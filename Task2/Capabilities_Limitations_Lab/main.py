"""Capabilities and Limitations Lab"""

results=[
['Summarisation','AI automates tasks, improves decisions, and boosts productivity.',5],
['Classification','Technical Support Issue',5],
['Extraction','Name: John Kumar, Company: ABC Technologies',5],
['Translation','இயந்திரக் கற்றல் முன்னறிவிப்புகளை மேம்படுத்துகிறது.',5],
['Code Generation','Factorial function generated correctly',5],
['Knowledge Cutoff','May be outdated for recent events',3],
['Hallucination Test','Invented paper may cause hallucination',1],
['Hallucination with safeguard','I do not know',5],
['Context Length','BLUE-4578 extracted correctly',5],
['Arithmetic','Profit = ₹22,50,000',5],
['Logic Puzzle','Bulb heat method correct',5]
]

print('TEST RESULTS')
for r in results:
    print(r)


def factorial(n):
    if n<=1:
        return 1
    return n*factorial(n-1)

print('Factorial(5)=',factorial(5))
