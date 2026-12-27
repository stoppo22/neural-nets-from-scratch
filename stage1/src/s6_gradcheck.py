import numpy as np

def relative_error(a,b):
    diff = a-b
    diff = np.abs(diff)
    max_diff = diff.max()
    
    max_num = max(np.abs(a).max(),np.abs(b).max())
    
    if max_num ==0:
        return 0
    return max_diff / max_num
    