import numpy as np
import matplotlib.pyplot as plt

print('='*50)
print('SINGLE HEAD SELF ATTENTION')
print('='*50)

np.random.seed(42)
X=np.random.rand(4,4)
Wq=np.random.rand(4,4)
Wk=np.random.rand(4,4)
Wv=np.random.rand(4,4)

Q=X@Wq
K=X@Wk
V=X@Wv

scores=Q@K.T/np.sqrt(K.shape[1])

exp=np.exp(scores-np.max(scores,axis=1,keepdims=True))
attn=exp/exp.sum(axis=1,keepdims=True)

print('Attention Weights:')
print(attn)
print('Row sums:')
print(attn.sum(axis=1))

head_out=attn@V
print(head_out)

print('\nEncoder-only: BERT')
print('Decoder-only: GPT')
