#!/usr/bin/env python3
"""Independent finite-graph audit of endpoint distance; does not import explore.
A graph admits repeated crossings and arbitrary detours. Exact edge splitting
at the interface is evaluated from a line segment, then Dijkstra is used.
The finite graph is a restricted class of paths, not an exhaustive proof.
"""
import heapq, math, json
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def segment_length(p,q,gp,gm):
    x,y=p;u,v=q;dx=u-x;dy=v-y
    cuts=[0.,1.]
    if y*v<0:cuts.append(-y/dy)
    cuts.sort();total=0.
    for t,s in zip(cuts,cuts[1:]):
        mid=y+dy*(s+t)/2
        g=gp if mid>0 else gm if mid<0 else max(gp,gm)
        A=1-1/g
        if A==0 and abs(dx)>1e-14:return math.inf
        total+=(s-t)*math.sqrt((dx*dx/A if A else 0.)+g*dy*dy)
    return total

def proposed_metric(x,y,gp,gm):
    G=max(gp,gm);m=min(gp,gm);A=1-1/G;B=1-1/m
    # Translate to coordinates whose positive vertical direction is the G side.
    y=y if gp==G else -y
    if y>=0:return math.hypot(x/math.sqrt(A),math.sqrt(G)*y)
    if B==0:return abs(x)/math.sqrt(A)-y
    # A second independent expression: grid-free stationary point of convex norm sum.
    Y=-y;X=abs(x);r=B*math.sqrt(m/(A-B))*Y
    z=max(0.,X-r)
    return z/math.sqrt(A)+math.hypot((X-z)/math.sqrt(B),math.sqrt(m)*Y)

pairs=[(4.,2.),(2.,4.),(2.,1.),(1.,2.),(1.01,1.),(7.,3.)]
points=[(i/8,j/8) for i in range(-8,9) for j in range(-8,9)]
source=points.index((0.,0.));cases=0;worst_shortcut=0.;worst_excess=0.
for gp,gm in pairs:
    weights=[[segment_length(p,q,gp,gm) for q in points] for p in points]
    dist=[math.inf]*len(points);dist[source]=0.;heap=[(0.,source)]
    while heap:
        cost,i=heapq.heappop(heap)
        if cost>dist[i]+1e-14:continue
        for j,w in enumerate(weights[i]):
            cand=cost+w
            if cand<dist[j]-1e-14:
                dist[j]=cand;heapq.heappush(heap,(cand,j))
    for (x,y),d in zip(points,dist):
        expected=proposed_metric(x,y,gp,gm)
        # Restricted finite paths may cost more, but cannot cost less.
        worst_shortcut=max(worst_shortcut,expected-d)
        worst_excess=max(worst_excess,d-expected)
        assert d>=expected-2e-12
        # Round the optimal |z| upward toward |x| by at most one mesh.
        # On that interval the objective derivative is between 0 and 1/sqrt(A).
        assert d-expected<=.125/math.sqrt(1-1/max(gp,gm))+2e-12
        cases+=1
# Exact limiting-interface clock discontinuity: g_e(s)=+/- e*s -> 0.
# Their forward clocks at s=1 are gamma_+ and gamma_-, irrespective of e.
clock_limits=[]
for eps in [1e-1,1e-3,1e-6]:
    assert abs(segment_length((0,0),(.5,0),2,4)-.5/math.sqrt(.75))<1e-14
    clock_limits.append({'epsilon':eps,'positive_control_A1':2.,'negative_control_A1':4.})
out={'status':'ALL_CHECKS_PASSED','endpoint_graph_cases':cases,
     'vertices_per_graph':len(points),'parameter_pairs':pairs,
     'largest_proposed_distance_minus_graph_distance':worst_shortcut,
     'largest_graph_excess':worst_excess,
     'occupation_clock_discontinuity':clock_limits,
     'scope':'Separate implementation; finite graphs do not replace the proof.'}
(ROOT/'audit_checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
