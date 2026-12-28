import numpy as np


def relative_error(a,b):
    diff = a-b
    diff = np.abs(diff)
    max_diff = diff.max()
    
    max_num = max(np.abs(a).max(),np.abs(b).max())
    
    if max_num ==0:
        return 0
    return max_diff / max_num


def numeric_slopes(net,w,X,y, h= 1e-5):
    slopes = np.zeros(w.shape)
    for pos in np.ndindex(w.shape):
        old = w[pos]
        w[pos] = old+h
        right = net.forward(X,y)
        w[pos] = old-h
        left = net.forward(X,y)
        w[pos] = old
        slopes[pos] = (right-left) / (2*h)
    
    return slopes


def gradient_check(net,X,y):
    net.forward(X,y)
    net.backward()
    
    a = net.linear2.dW
    b = numeric_slopes(net,net.linear2.W,X,y)
    e1 = relative_error(a,b)
    
    c = net.linear2.db
    d = numeric_slopes(net,net.linear2.b,X,y)
    e2 = relative_error(c,d)
    
    f = net.linear1.dW
    g = numeric_slopes(net,net.linear1.W,X,y)
    e3 = relative_error(f,g)
    
    h = net.linear1.db
    i = numeric_slopes(net,net.linear1.b,X,y)
    e4 = relative_error(h,i)
    return max(e1,e2,e3,e4)