"""Rule 1 of the grafting attack is too lenient: pure damage passes it when the untouched score is noisy. A second reader as the instrument repairs it. Invented data."""
import numpy as np
g=np.random.default_rng(0); n=200000
# pure damage: what the picture shows (t) shrinks by k; each score also has reading noise that the damage does not shrink
for r in (.17,.37,.7,1.):
    m,sd,k=.89,2.27,.29; t=m+sd*np.sqrt(r)*g.normal(size=n); s=t+sd*np.sqrt(1-r)*g.normal(size=n); z=t+sd*g.normal(size=n)*1.2; d=k*t+g.normal(size=n)
    b=np.cov(d,s)[0,1]/s.var(); c=np.cov(d,z)[0,1]/np.cov(s,z)[0,1]; print(f'share of s that is not noise {r:.2f}: a by the rule {d.mean()-b*s.mean():+.2f}, a with a second reader as the instrument {d.mean()-c*s.mean():+.2f}, mean d for s<0 {d[s<0].mean():+.2f}')
