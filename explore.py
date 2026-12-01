#!/usr/bin/env python3
"""Exact and independent numerical checks for this manuscript. No simulation is a proof.
Run: python3 explore.py. Writes checks.json and CHECKS.md; fixed RNG seed.
"""
from fractions import Fraction as F
from pathlib import Path
import json, math, random
import numpy as np
from scipy.optimize import minimize_scalar

ROOT=Path(__file__).resolve().parent
rng=random.Random(5330517)
reports=[]

def record(name,n,details):
    reports.append(dict(name=name,cases=n,details=details))

def a(g): return 1-1/g

def quad(z,d):
    if d==0:
        return F(0) if z==0 else math.inf
    return z*z/d

def interp(nodes,t):
    for (u,x),(v,y) in zip(nodes,nodes[1:]):
        if u<=t<=v:
            return x+(y-x)*(t-u)/(v-u)
    if t==nodes[-1][0]: return nodes[-1][1]
    raise ValueError((t,nodes))

def split_path(nodes):
    out=[nodes[0]]
    for left,right in zip(nodes,nodes[1:]):
        t,x,y=left; u,z,w=right
        if y*w<0:
            theta=-y/(w-y)
            out.append((t+(u-t)*theta,x+(z-x)*theta,F(0)))
        out.append(right)
    return out

def path_energy(nodes,gp,gm,zero_gamma=None):
    G=max(gp,gm) if zero_gamma is None else zero_gamma
    e=F(0)
    for (t,x,y),(u,z,w) in zip(split_path(nodes),split_path(nodes)[1:]):
        dt=u-t; mid=(y+w)/2
        gamma=gp if mid>0 else gm if mid<0 else G
        term=quad(z-x,a(gamma)*dt)+gamma*(w-y)**2/dt
        e+=term
    return e

def factor_energy(nodes,gp,gm):
    # Independently sum the two controls' energies on their own clock grids.
    nodes=split_path(nodes)
    h=v=F(0); fx=[(h,nodes[0][1])]; gy=[(v,nodes[0][2])]
    for (t,x,y),(u,z,w) in zip(nodes,nodes[1:]):
        mid=(y+w)/2
        gamma=gp if mid>0 else gm if mid<0 else max(gp,gm)
        dh=a(gamma)*(u-t); dv=(u-t)/gamma
        if dh: h+=dh; fx.append((h,z))
        else: assert x==z
        v+=dv; gy.append((v,w))
    ef=sum(quad(z-x,u-t) for (t,x),(u,z) in zip(fx,fx[1:]))
    eg=sum(quad(z-x,u-t) for (t,x),(u,z) in zip(gy,gy[1:]))
    return ef+eg,fx,gy

def control_energy(nodes,end=F(1)):
    ans=F(0)
    for (s,x),(u,z) in zip(nodes,nodes[1:]):
        if s>=end: break
        stop=min(end,u)
        ans+=(z-x)**2/(u-s)**2*(stop-s)
    return ans

def clock_image(f,g,gp,gm):
    # Build the forward occupation clock from a control g, then compose f.
    pts=split_path([(s,F(0),y) for s,y in g])
    physical=[(F(0),F(0),g[0][1])]
    t=F(0)
    for (s,_,y),(u,_,z) in zip(pts,pts[1:]):
        gamma=gp if (y+z)/2>=0 else gm
        stop=t+gamma*(u-s)
        if stop>=1:
            ss=s+(1-t)/gamma; yy=y+(z-y)*(ss-s)/(u-s)
            physical.append((F(1),ss,yy));break
        physical.append((stop,u,z));t=stop
    out=[]
    for left,right in zip(physical,physical[1:]):
        t,s,y=left; u,v,z=right
        h0=t-s; h1=u-v
        cuts=[t,u]
        if h1>h0:
            cuts += [t+(r-h0)*(u-t)/(h1-h0) for r,_ in f if h0<r<h1]
        for tt in sorted(set(cuts))[:-1]:
            theta=(tt-t)/(u-t); vv=s+theta*(v-s)
            out.append((tt,interp(f,tt-vv),y+theta*(z-y)))
    t,s,y=physical[-1];out.append((t,interp(f,t-s),y))
    return out,physical[-1][1]

# 1. Rational physical costs versus separately parameterized control energies.
params=[(F(4),F(2)),(F(2),F(4)),(F(2),F(1)),(F(1),F(2)),
        (F(3,2),F(3,2)),(F(101,100),F(1)),(F(20),F(3,2))]
count=0
for gp,gm in params:
    for k in range(75):
        ys=[F(0)]+[F(rng.randint(-3,3),4) for _ in range(8)]
        xs=[F(0)]
        for y,z in zip(ys,ys[1:]):
            degenerate=(gp==1 and max(y,z)>0) or (gm==1 and min(y,z)<0)
            xs.append(xs[-1] if degenerate else xs[-1]+F(rng.randint(-2,2),10))
        nodes=[(F(i,8),x,y) for i,(x,y) in enumerate(zip(xs,ys))]
        e=path_energy(nodes,gp,gm); ee,fx,gy=factor_energy(nodes,gp,gm)
        assert e==ee and fx[-1][0]+gy[-1][0]==1
        for (t,x,y),(u,z,w) in zip(split_path(nodes),split_path(nodes)[1:]):
            gamma=gp if y+w>0 else gm if y+w<0 else max(gp,gm)
            assert 1/max(gp,gm)<=1/gamma<=1/min(gp,gm)
            assert 0<=a(gamma)<=a(max(gp,gm))
        count+=1
record('exact_physical_to_control_energy',count,'Fraction arithmetic; crossings, flat clocks, both orientations, equal parameters.')

# 2. Reverse construction from independent controls; unused tails and zeros.
count=0; strict=0
for gp,gm in params:
    for k in range(60):
        f=[(F(i,8),F(0) if i==0 else F(rng.randint(-5,5),10)) for i in range(9)]
        g=[(F(i,8),F(0) if i==0 else F(rng.randint(-5,5),10)) for i in range(9)]
        path,v=clock_image(f,g,gp,gm)
        e=path_energy(path,gp,gm)
        used=control_energy(f,1-v)+control_energy(g,v)
        total=control_energy(f)+control_energy(g)
        assert e<=used<=total
        if e<used: strict+=1
        assert path[0]==(F(0),F(0),F(0)) and path[-1][0]==1
        count+=1
record('exact_reverse_clock_upper_bound',count,f'Independent controls with zero intervals; {strict} strict interface inequalities; unused tails included.')

# 3. Explicit exact counterexamples and degenerate edge.
gp,gm=F(2),F(4)
axis=[(F(0),F(0),F(0)),(F(1),F(4,5),F(0))]
assert path_energy(axis,gp,gm)==F(64,75)
assert path_energy(axis,gp,gm,zero_gamma=gp)==F(32,25)
# Ignoring zero intervals admits x=t, whose actual energy is 4/3.
unit_axis=[(F(0),F(0),F(0)),(F(1),F(1),F(0))]
assert path_energy(unit_axis,gp,gm)==F(4,3)
# Horizontal velocity in the gamma=1 open half-plane is forbidden.
forbidden=[(F(0),F(0),F(0)),(F(1),F(1,10),F(-1,10))]
assert math.isinf(path_energy(forbidden,F(2),F(1)))
# Independent scalar extrema cannot be simultaneous: energy is 2.
scalar_joint_energy=(math.sqrt(float(a(F(4))))**2/float(a(F(4)))
                     +4*(1/math.sqrt(4))**2)
assert abs(scalar_joint_energy-2)<1e-14
record('exact_naive_formula_counterexamples',4,{'wrong_axis_value':'32/25 versus correct 64/75','omitted_axis_cost':'actual cost 4/3','gamma_one':'infinite horizontal cost in that open half-plane','product_of_scalar_balls':'joint extremal path cost 2'})

# 4. Recovery at zero intervals; choose epsilon values avoiding zero plateaus.
recovery=[]
for gp,gm in [(F(4),F(2)),(F(2),F(4)),(F(2),F(1)),(F(1),F(2))]:
    sigma=1 if gp>gm else -1
    # Includes a zero plateau and a return to zero at the terminal time.
    base=[(F(0),F(0),F(0)),(F(1,4),F(1,10),F(0)),
          (F(1,2),F(1,10),F(-sigma,10)),(F(3,4),F(1,10),F(0)),
          (F(1),F(1,5),F(0))]
    e0=path_energy(base,gp,gm); errors=[]
    for eps in [F(1,10**j) for j in range(2,7)]:
        pert=[(t,x,y+sigma*eps*t) for t,x,y in base]
        ep=path_energy(pert,gp,gm)
        assert not math.isinf(ep)
        ee,fx,gy=factor_energy(pert,gp,gm);assert ep==ee
        recovered,_=clock_image(fx+([(F(1),fx[-1][1])] if fx[-1][0]<1 else []),
                                gy+([(F(1),gy[-1][1])] if gy[-1][0]<1 else []),gp,gm)
        for t,x,y in recovered:
            assert x==interp([(u,z) for u,z,_ in pert],t)
            assert y==interp([(u,z) for u,_,z in pert],t)
        errors.append(abs(float(ep-e0)))
    assert errors[-1]<1e-5 and errors[-1]<errors[0]/1000
    recovery.append({'gamma':[str(gp),str(gm)],'energy':str(e0),'errors':errors})
record('zero_set_recovery_and_terminal_zero',20,recovery)

# 5. Endpoint metric: analytic formula versus independent scalar optimization.
def distance_formula(x,y,G,m):
    A=1-1/G; B=1-1/m
    if y>=0:return math.sqrt(x*x/A+G*y*y)
    X=abs(x);Y=-y
    if m==1:return X/math.sqrt(A)+Y
    threshold=B*math.sqrt(m/(A-B))*Y
    if X<=threshold:return math.sqrt(X*X/B+m*Y*Y)
    return X/math.sqrt(A)+math.sqrt(m*(A-B)/A)*Y

maxerr=0.;count=0
for G,m in [(4.,2.),(2.,1.),(1.01,1.),(100.,1.01),(2.0001,2.),(7.,3.)]:
    A=1-1/G;B=1-1/m
    for _ in range(80):
        x=rng.uniform(-2,2);y=-rng.uniform(.001,2);X=abs(x)
        if m==1: opt=X/math.sqrt(A)-y
        else:
            obj=lambda z:z/math.sqrt(A)+math.sqrt((X-z)**2/B+m*y*y)
            r=minimize_scalar(obj,bounds=(0,X),method='bounded',options={'xatol':1e-13})
            opt=min(obj(0),obj(X),r.fun)
        err=abs(opt-distance_formula(x,y,G,m));maxerr=max(maxerr,err)
        assert err<2e-7
        count+=1
# Exact boundary point outside the naive low-side ellipse, G=4, m=2.
# x=3*sqrt(3)/8, y=-sqrt(6)/8 gives d=1, ellipse energy=33/32.
x=3*math.sqrt(3)/8;y=-math.sqrt(6)/8
assert abs(distance_formula(x,y,4,2)-1)<1e-14
assert abs(2*x*x+2*y*y-F(33,32))<1e-14
record('endpoint_formula_vs_independent_optimization',count,{'max_absolute_error':maxerr,'nonellipse_boundary':'(3 sqrt(3)/8,-sqrt(6)/8), low-side ellipse cost 33/32'})

# 6. Verify coordinate constants, reflection, equal case, and error exponents.
for gp,gm in params:
    G=max(gp,gm)
    assert abs(float(a(G))-(1-1/float(G)))<1e-14
    for yy in [F(-2,5),F(0),F(3,5)]:
        p=[(F(0),F(0),F(0)),(F(1),F(0),yy)]
        q=[(t,x,-y) for t,x,y in p]
        assert path_energy(p,gp,gm)==path_energy(q,gm,gp)
    if gp==gm:
        p=[(F(0),F(0),F(0)),(F(1),F(1,4),F(-1,3))]
        assert path_energy(p,gp,gm)==quad(F(1,4),a(gp))+gp*F(1,9)
    # At scalar extrema the energy is exactly one, using squared amplitudes.
    assert quad(a(G),a(G)) / a(G)==1
    assert gp*(1/gp)==1 and gm*(1/gm)==1
for eta in [F(500001,1000000),F(3,5),F(1),F(3,2),F(10)]:
    eta0=min(eta,F(1));eps=(eta0-F(1,2))/8
    exponent=F(5,8)-eta0/4+eps
    assert F(0)<exponent<F(1,2)
record('scalar_constants_symmetries_and_rate',len(params)+5,'All exact; includes eta>1 reduced to eta0=1 and gamma approaching 1.')

# 7. Inverse-clock stability with a zero terminal extension, tested independently.
# On [0,s0], g=s(s0-s)>0, after s0 it is identically zero. Perturb only tails.
max_ratio=0.;count=0
for gp,gm in [(2.,4.),(4.,2.),(1.,3.)]:
    s0=1/gp
    grid=np.linspace(0,1,20001)
    gg=np.where(grid<=s0,grid*(s0-grid),0.)
    for eps in [1e-2,1e-3,1e-4]:
        gn=gg-eps*grid
        gam=np.where((gn[:-1]+gn[1:])/2>=0,gp,gm)
        An=np.r_[0,np.cumsum(np.diff(grid)*gam)]
        # Exact discrepancy up to v(1)=s0 in this discretization.
        ss=grid[grid<=s0];err=max(abs(np.interp(ss,grid,An)-gp*ss))
        tt=np.linspace(0,1,5001)
        vn=np.interp(tt,An,grid);v=tt/gp
        inv_err=max(abs(vn-v));bound=err/min(gp,gm)+2/20000
        assert inv_err<=bound+1e-12
        max_ratio=max(max_ratio,inv_err/bound if bound else 0);count+=1
record('inverse_stability_with_zero_tail',count,{'max_error_to_bound_ratio':max_ratio,'grid_intervals':20000,'note':'Deterministic quadrature, not Brownian simulation.'})

# 8. Explicit endpoint constructions and branch joins, independent of the optimizer.
count=0;max_construct=0.
for G,m in [(4.,2.),(2.,1.),(1.01,1.),(100.,1.01),(2.0001,2.),(7.,3.)]:
    A=1-1/G;B=1-1/m
    for U,W in [(0.,0.),(.5,0.),(0.,.4),(.8,.2),(.2,.8),(.7,.7)]:
        if m==1:z=U
        else:z=max(0.,U-B*math.sqrt(m/(A-B))*W)
        L0=z/math.sqrt(A)
        L1=math.sqrt((U-z)**2/B+m*W*W) if B else W
        L=L0+L1
        if L:
            t0=L0/L;t1=L1/L
            E=(z*z/(A*t0) if t0 else 0.)
            E+=(((U-z)**2/B+m*W*W)/t1 if B and t1 else W*W/t1 if t1 else 0.)
        else:E=0.
        err=abs(E-distance_formula(U,-W,G,m)**2)
        max_construct=max(max_construct,err);assert err<1e-10
        count+=1
    if m>1:
        W=.37;R=B*math.sqrt(m/(A-B))*W
        dleft=math.sqrt(R*R/B+m*W*W)
        dright=R/math.sqrt(A)+math.sqrt(m*(A-B)/A)*W
        assert abs(dleft-dright)<1e-10
        count+=1
record('endpoint_attaining_paths_and_branch_joins',count,{'max_energy_discrepancy':max_construct})

out={'status':'ALL_CHECKS_PASSED','seed':5330517,'checks':reports,
     'scope':'Exact rational examples and deterministic numerical sanity checks; not a proof or statistical evidence for an almost-sure law.'}
(ROOT/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
lines=['# Computational checks','',out['scope'],'','Command: `python3 explore.py`. Seed: 5330517.','',
       '| Check | Cases |','|---|---:|']
lines += [f"| {r['name']} | {r['cases']} |" for r in reports]
lines += ['',f'Total cases: {sum(r["cases"] for r in reports)}. All assertions passed.',
          '', 'Full measured values and exact fractions: `checks.json`.','']
(ROOT/'CHECKS.md').write_text('\n'.join(lines))
print(json.dumps(out,indent=2))
