"""Exact coefficient formulas for the certificate of Appendix B (four goods near the pairwise frontier).

For an agent endowed with good k and RRA r_m = R_m for m in S, r_m = 0 otherwise, the per-agent form of the
flow form of the Jacobian, homogenised with sigma = sum_g W_g, is
  G_{k,S}(W) = sigma sum_g W_g z_g y_g - (z.W)(U.y) + sigma c.(W - U),  U = W o (1 - r) + (sum_m r_m W_m) e_k,
and V(W) = sigma sum_g W_g y_g^2 - (y.W)^2.  On a cell y = Y d, z = Z d, c_g = d'C_g d, so G and V are
quadratic in d and in W; their coefficients on the monomials d_j d_l W_g W_h are computed here in exact
rational arithmetic (G_coeffs, V_coeffs), together with the monomial list (keys), the 32 pairs (k, S)
(types), an exact positive-definiteness test (is_pd) and the coefficients of a cross term (cross_coef).
These functions are imported by check_staircase.py, check_box.py, rejection_test.py and form_test.py."""
import itertools
from fractions import Fraction as Fr

def fr(x,den=2**36):
    return Fr(int(round(float(x)*den)),den)

def types(n):
    out=[]
    for k in range(n):
        oth=[m for m in range(n) if m!=k]
        for j in range(len(oth)+1):
            for S in itertools.combinations(oth,j): out.append((k,S))
    return out

def keys(n,m):
    return [(g,h,j,l) for g in range(n) for h in range(g,n) for j in range(m) for l in range(j,m)]

def addmono(D,g,h,j,l,val):
    if val==0: return
    g,h=min(g,h),max(g,h); j,l=min(j,l),max(j,l)
    D[(g,h,j,l)]=D.get((g,h,j,l),0)+val

def G_coeffs(Y,Z,C,R,k,S):
    """Y,Z: lists of lists of Fractions (n x m); C: list of n m x m Fraction matrices; R: Fractions"""
    n=len(Y); m=len(Y[0]); D={}
    r=[Fr(0)]*n
    for mm in S: r[mm]=R[mm]
    # U_g as linear form in W: U_g = W_g(1-r_g) + [g==k] sum_m r_m W_m ; note r_k=0 here (k not in S), value irrelevant? (r_k enters u: W_k(1-r_k) + r_k W_k e_k = W_k) -> independent of r_k
    U=[[Fr(0)]*n for _ in range(n)]  # U[g][h] coefficient of W_h in U_g
    for g in range(n): U[g][g]+=1-r[g]
    for mm in range(n): U[k][mm]+=r[mm]
    # term1: sigma*sum_g W_g z_g y_g = sum_h sum_g W_h W_g z_g y_g
    for h in range(n):
        for g in range(n):
            for j in range(m):
                for l in range(m):
                    addmono(D,h,g,j,l,Z[g][j]*Y[g][l])
    # term2: -(z.W)(U.y) = -sum_g W_g z_g * sum_a y_a U_a = -sum_g sum_a sum_h W_g W_h z_g y_a U[a][h]
    for g in range(n):
        for a in range(n):
            for h in range(n):
                if U[a][h]==0: continue
                for j in range(m):
                    for l in range(m):
                        addmono(D,g,h,j,l,-Z[g][j]*Y[a][l]*U[a][h])
    # term3: sigma*c.(W-U) = sum_h W_h * sum_a c_a (W_a - U_a)
    for h in range(n):
        for a in range(n):
            for b in range(n):
                coefW=(1 if a==b else 0)-U[a][b]
                if coefW==0: continue
                for j in range(m):
                    for l in range(m):
                        addmono(D,h,b,j,l,C[a][j][l]*coefW)
    return D

def V_coeffs(Y):
    n=len(Y); m=len(Y[0]); D={}
    for h in range(n):
        for g in range(n):
            for j in range(m):
                for l in range(m):
                    addmono(D,h,g,j,l,Y[g][j]*Y[g][l])
                    addmono(D,g,h,j,l,-Y[g][j]*Y[h][l])
    return D

def is_pd(M):
    """exact: all leading pivots of symmetric Fraction matrix positive (Gaussian elimination without pivoting)"""
    A=[row[:] for row in M]; n=len(A)
    for i in range(n):
        if A[i][i]<=0: return False
        for r in range(i+1,n):
            f=A[r][i]/A[i][i]
            if f!=0:
                for c in range(i,n): A[r][c]-=f*A[i][c]
    return True


def cross_coef(Pm,S,j0,l0):
    Sl=list(S); D={}
    for a in range(len(Sl)):
        for b in range(len(Sl)):
            # d_j0 d_l0 W_a W_b with coefficient Pm[a][b]  (symmetric form W^T Pm W)
            addmono(D,Sl[a],Sl[b],j0,l0,Pm[a][b])
    return D

