"""Exact rational signatures of the clock and scalar controls, up to degree four."""
from fractions import Fraction
from itertools import product
from math import factorial,prod


def signature(values):
    words=[w for n in range(5) for w in product((0,1),repeat=n)]
    curve={w:Fraction(not w) for w in words}
    for value in values:
        vector=(1,value)
        segment={w:Fraction(prod(vector[k] for k in w),factorial(len(w))) for w in words}
        curve={w:sum(curve[w[:cut]]*segment[w[cut:]] for cut in range(len(w)+1)) for w in words}
    return curve


def check():
    s=(1,-2,0,2,-1)
    a,b=signature(s),signature(s[::-1])
    assert all(a[w]==b[w] for w in a if len(w)<=3)
    witness=(0,0,0,1)
    assert a[witness]!=b[witness]
    # Every actual vector command in the simulator is a linear image of (1, s_j).
    return {str(w):str(a[w]-b[w]) for w in a if a[w]!=b[w]}


if __name__=='__main__':
    print(check())
