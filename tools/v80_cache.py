"""V8 projection cache: identical oriented pixel groups, original V7.7 ranking."""
from collections import OrderedDict
import numpy as np
from v77_direct import distance
from v78_coherence import CoherentProjection

class CachedProjection(CoherentProjection):
    def __init__(self,roads,camera):
        super().__init__(roads,camera)
        self.first=self.ids[self.order[self.offsets[:-1]]]

    def candidates(self,guide,previous,max_radius):
        groups=self.nearby(distance(guide),max_radius)
        if not len(groups):
            return np.empty(0,np.int64),np.empty((0,2,2),np.int32)
        # Exactly reproduce Projection.candidates: minimum retained ID if any,
        # otherwise minimum ID, grouped by identical oriented endpoints.
        best=self.first.copy()
        kept=np.zeros(len(self.groups),bool)
        if previous:
            ids=np.asarray(sorted(previous),dtype=np.int64)
            idx=np.searchsorted(self.ids,ids)
            valid=idx<len(self.ids)
            ids,idx=ids[valid],idx[valid]
            valid=self.ids[idx]==ids
            ids,idx=ids[valid],idx[valid]
            g=self.inverse[idx]
            retained=np.full(len(self.groups),np.iinfo(np.int64).max,np.int64)
            np.minimum.at(retained,g,ids)
            kept=retained!=np.iinfo(np.int64).max
            best[kept]=retained[kept]
        ids=best[groups]
        order=np.lexsort((ids,~kept[groups]))
        return ids[order],self.groups[groups[order]]

    def edge_footprint(self,edge):
        i=int(np.searchsorted(self.ids,edge))
        if i>=len(self.ids) or self.ids[i]!=edge:
            raise ValueError("Edge not in viewport")
        return self.footprint(self.inverse[i])

class Cache:
    def __init__(self,roads,capacity=2):
        self.roads=roads; self.capacity=capacity
        self.items=OrderedDict(); self.builds=0
    def get(self,camera):
        c=tuple(camera)
        if c not in self.items:
            self.items[c]=CachedProjection(self.roads,c); self.builds+=1
        self.items.move_to_end(c)
        while len(self.items)>self.capacity:
            self.items.popitem(last=False)
        return self.items[c]
