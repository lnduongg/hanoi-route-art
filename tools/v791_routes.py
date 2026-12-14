"""V7.9.1 ordered contour routing: bounded local directed graph search.

Routes may revisit a real road, but no invented connection is permitted.
The direct-edge raster guides search and remains an independent control.
"""
import math
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from v70_features import WIDTH, HEIGHT, target_raster
from v71_features_routing import world, pixels, raster, valid_chain, particle_chain
from v77_direct import solve as direct_solve, distance, pixel_metrics, objective


def anchors(points, closed, step=14., cap=128):
    q=np.asarray(points,float).reshape(-1,2)
    if len(q)<2: return q
    q=cv2.approxPolyDP(q.astype(np.float32).reshape(-1,1,2),1.2,closed)[:,0].astype(float)
    if closed and not np.array_equal(q[0],q[-1]): q=np.vstack((q,q[0]))
    if len(q)<2: return q
    length=np.linalg.norm(np.diff(q,axis=0),axis=1)
    step=max(step,float(length.sum())/max(cap-1,1))
    parts=[np.linspace(a,b,max(1,math.ceil(l/step))+1)[:-1]
           for a,b,l in zip(q[:-1],q[1:],length) if l>1e-8]
    out=np.vstack(parts+[q[-1:]])
    if len(out)>2*cap:
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(out,axis=0),axis=1))]
        t=np.linspace(0,arc[-1],2*cap)
        out=np.column_stack([np.interp(t,arc,out[:,j]) for j in range(2)])
    return out


def layers_for(roads,q,pixel,radius,choices=4):
    ds,ii=roads.tree.query(q,k=min(48,len(roads.xy)))
    ds=np.asarray(ds).reshape(len(q),-1); ii=np.asarray(ii).reshape(len(q),-1)
    layers=[]
    for d,ids in zip(ds,ii):
        picked=[]
        for err,u in zip(d,ids):
            if err>radius*pixel: break
            u=int(u)
            if all(np.linalg.norm(roads.xy[u]-roads.xy[v])>=1.5*pixel for v in picked):
                picked.append(u)
            if len(picked)>=choices: break
        layers.append(picked)
    return layers


def local_paths(p,src,dst,q,pixel,radius,direct_distance,max_nodes=1800):
    """Search a bounded polyline corridor with positive directed graph arcs."""
    if not src or not dst: return {}
    roads=p.roads; center=(q.min(0)+q.max(0))*.5
    reach=float(np.linalg.norm(q-center,axis=1).max())+radius*pixel
    nodes=np.asarray(roads.tree.query_ball_point(center,reach),dtype=np.int64)
    if not len(nodes): return {}
    xy=roads.xy[nodes]; dev=np.full(len(nodes),np.inf)
    for a,b in zip(q[:-1],q[1:]):
        v=b-a; t=np.clip((xy-a)@v/max(float(v@v),1e-9),0.,1.)
        dev=np.minimum(dev,np.linalg.norm(xy-a-t[:,None]*v,axis=1)/pixel)
    keep=dev<=radius; nodes,dev=nodes[keep],dev[keep]
    if not len(nodes): return {}
    if len(nodes)>max_nodes:
        # Keep all endpoint candidates, then the closest corridor vertices.
        mandatory=np.isin(nodes,list(set(src)|set(dst)))
        order=np.lexsort((nodes,dev,~mandatory))[:max_nodes]
        nodes,dev=nodes[order],dev[order]
    order=np.argsort(nodes); nodes,dev=nodes[order],dev[order]
    lookup={int(u):i for i,u in enumerate(nodes)}
    src=[u for u in src if u in lookup]; dst=[v for v in dst if v in lookup]
    if not src or not dst: return {}
    screen=np.rint(pixels(roads.xy[nodes],p.camera)).astype(int)
    x=np.clip(screen[:,0],0,WIDTH-1); y=np.clip(screen[:,1],0,HEIGHT-1)
    support=np.minimum(direct_distance[y,x],4.)
    sub=roads.matrix[nodes][:,nodes].tocoo()
    positive=sub.data>0
    r,c,w=sub.row[positive],sub.col[positive],sub.data[positive]
    error=(dev[r]+dev[c])*.5; hint=(support[r]+support[c])*.5
    cost=w*(1.+.15*error**2+.08*hint)
    mat=csr_matrix((cost,(r,c)),shape=sub.shape)
    arc=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())
    limit=max(10.*arc+20.*pixel,40.*pixel)
    ds,parents=dijkstra(mat,directed=True,indices=[lookup[u] for u in src],
                        return_predecessors=True,limit=limit)
    out={u:{} for u in src}
    for i,u in enumerate(src):
        for v in dst:
            j=lookup[v]
            if not np.isfinite(ds[i,j]): continue
            chain=[v]; end=lookup[u]
            while j!=end:
                j=int(parents[i,j])
                if j<0: break
                chain.append(int(nodes[j]))
            if j!=end: continue
            chain.reverse()
            length=float(np.linalg.norm(np.diff(roads.xy[chain],axis=0),axis=1).sum())
            if length>3.0*arc+8.*pixel: continue
            out[u][v]=(float(ds[i,lookup[v]]),tuple(chain))
    return out


def ordered_chains(p,q,direct_distance,radius=8.,lookahead=3,choices=4):
    """Layered dynamic program; preserve partial routes if a gap cannot be crossed."""
    pixel=p.camera[2]/WIDTH; roads=p.roads
    layers=layers_for(roads,q,pixel,radius,choices)
    chains=[]; states={}; j=0; searches=0; skipped=0
    def emit():
        if not states: return
        valid=[s for s in states.values() if len(s[1])>=2 and valid_chain(roads,s[1])]
        if valid: chains.append(list(min(valid,key=lambda s:(s[0],-len(s[1])))[1]))
    while j<len(q):
        if not states:
            states={u:(float(np.linalg.norm(roads.xy[u]-q[j])),(u,)) for u in layers[j]}
            if not states: j+=1; continue
        if j==len(q)-1: emit(); break
        next_states={}; advance=0
        for hop in range(1,min(lookahead,len(q)-1-j)+1):
            if not layers[j+hop]: continue
            # First use a tighter corridor, then widen only on failure.
            widths=(max(3.,radius*.65),radius) if hop==1 else (radius,)
            for width in widths:
                trans=local_paths(p,list(states),layers[j+hop],q[j:j+hop+1],pixel,width,direct_distance)
                searches+=1
                for u,(cost,chain) in states.items():
                    for v,(delta,part) in trans.get(u,{}).items():
                        # Positive graph costs discourage unnecessarily long detours.
                        joined=chain+part[1:]
                        penalty=1.4*float(np.linalg.norm(roads.xy[v]-q[j+hop]))
                        value=cost+delta+penalty
                        old=next_states.get(v)
                        if old is None or value<old[0]: next_states[v]=(value,joined)
                if next_states: break
            if next_states: advance=hop; break
        if advance:
            states=next_states; j+=advance; skipped+=advance-1
        else:
            emit(); states={}; j+=1
    return chains,searches,skipped


def reconstruct(p,target,features,max_routes=48,radius=8.,step=14.,lookahead=3,previous=None):
    direct=direct_solve(p,target,radii=(1.25,2.25),bridges=0)
    hint=distance(direct['image']); image=np.zeros((HEIGHT,WIDTH),np.uint8)
    candidates=[]; searches=skipped=0; total_arc=0.
    for f in features:
        points=np.asarray(f.points,float)
        if not len(points): continue
        total_arc+=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
        ref=target_raster([f]); q=anchors(points,f.closed,step)
        if len(q)<2:
            chain=particle_chain(p.roads,world(f.normalized(),p.camera),p.camera[2]/WIDTH)
            if chain: candidates.append((chain,ref))
            continue
        q=world((q-[239.5,179.5])*[1/WIDTH,-1/WIDTH],p.camera)
        # Search both permitted orientations; choose the better local union.
        variants=[]
        for reverse in (False,True):
            chains,n,h=ordered_chains(p,q[::-1] if reverse else q,hint,radius,lookahead)
            searches+=n; skipped+=h
            drawn=raster([p.roads.xy[c] for c in chains],p.camera)
            m=pixel_metrics(ref,drawn)
            v=.65*(m['f1_2px'] or 0.)+.35*(m['f1_4px'] or 0.)
            variants.append((v,-len(chains),chains))
            if v>=.93: break
        best=max(variants,key=lambda v:(v[0],v[1]))[2]
        candidates.extend((c,ref) for c in best)
    # Rank actual drawable routes by supported source pixels, not by edge count.
    ranked=[]
    for chain,ref in candidates:
        if not valid_chain(p.roads,chain): continue
        draw=raster([p.roads.xy[chain]],p.camera)
        if not draw.any(): continue
        m=pixel_metrics(ref,draw)
        supported=(m['coverage_4px'] or 0.)*int(ref.sum())
        rank=supported*(.4+.6*(m['precision_4px'] or 0.))
        ranked.append((rank,len(chain),chain,draw))
    ranked.sort(key=lambda r:(r[0],r[1]),reverse=True)
    cap=min(max_routes,max(6,math.ceil(total_arc/45.)+len(features)))
    chosen=[]; score,_=objective(target,image); used=set(); attempts=0
    for _,_,chain,draw in ranked:
        if len(chosen)>=cap: break
        attempts+=1; trial=image|draw
        if np.array_equal(trial,image): continue
        value,m=objective(target,trial)
        if value<=score+1e-9 or (m['precision_4px'] or 0.)<.65: continue
        chosen.append(chain); image=trial; score=value
    # Merge only exact directed endpoint joins, never synthetic connections.
    changed=True
    while changed:
        changed=False
        for i,a in enumerate(chosen):
            for j,b in enumerate(chosen):
                if i!=j and a[-1]==b[0]:
                    chosen[i]=a+b[1:]; chosen.pop(j); changed=True; break
            if changed: break
    paths=[p.roads.xy[c] for c in chosen]
    if any(not valid_chain(p.roads,c) for c in chosen): raise RuntimeError('Invalid directed route')
    actual=raster(paths,p.camera)
    if not np.array_equal(actual,image) or np.any((actual!=0)&(p.all_roads==0)):
        raise RuntimeError('Route raster differs from actual roads')
    for c in chosen: used.update((min(u,v),max(u,v)) for u,v in zip(c,c[1:]))
    lengths=[float(np.linalg.norm(np.diff(x,axis=0),axis=1).sum()) for x in paths]
    m=pixel_metrics(target.reference,actual,target.reference_distance)
    return dict(chains=chosen,paths=paths,ids=used,image=actual,metrics=m,direct_image=direct['image'],
                direct_metrics=direct['metrics'],feasibility=direct['feasibility'],objective=score,
                route_count=len(chosen),selected_edges=len(used),corridor_edges=0,
                longest_route_edges=max((len(c)-1 for c in chosen),default=0),
                longest_route_m=max(lengths,default=0.),closed_routes=sum(c[0]==c[-1] for c in chosen),
                route_attempts=attempts,anchor_searches=searches,anchors_skipped=skipped,
                invalid_routes=0,length_m=sum(lengths),route_cap=cap)
