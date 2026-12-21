"""Causal class voting. Never invent a box on an empty frame."""
import math
from collections import Counter
class History:
    def __init__(self):
        self.tracks=[]
        self.index=0
    def update(self,boxes):
        self.index+=1
        pool=[track for track in self.tracks if self.index-track[-1][0]<=2]
        self.tracks=[]
        result=[]
        for b in boxes:
            c,l,t,r,d,p=b
            x=(l+r)/2;y=(t+d)/2;s=max(r-l,d-t)
            def distance(h):
                i,u,v,k,_,_=h[-1]
                if max(s,k)>1.65*min(s,k):return 99
                return math.hypot(x-u,y-v)/(max(s,k)*(self.index-i))
            track=min(pool,key=distance,default=None)
            if track and distance(track)<.82:pool.remove(track)
            else:track=[]
            track.append((self.index,x,y,s,c,p))
            track=track[-9:]
            votes=Counter()
            for _,_,_,_,label,score in track:votes[label]+=score
            top=votes.most_common(1)[0][0]
            # Mean detector confidence among observations supporting the winning class.
            avg=votes[top]/sum(item[4]==top for item in track)
            result.append([top,l,t,r,d,avg]);self.tracks.append(track)
        self.tracks.extend(pool)
        return result
