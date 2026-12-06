"""Fixed-gap patch: cross-encoder logits indicate support, not calibrated truth."""
import numpy as np
def fill(six,ids,sim,logits):
    chosen=list(six); trace=[]
    for j in sorted(range(len(logits)),key=lambda j:max(logits[j,i] for i in six)):
        best=max(logits[j,i] for i in chosen)
        if best>=0:continue
        new=max(range(len(ids)),key=lambda i:logits[j,i])
        if logits[j,new]<0 or logits[j,new]-best<1 or new in chosen:continue
        pairs=[]
        for i in chosen:
            if i in six[:2] or i not in six:continue
            for keep in chosen:
                if keep==i or sim[i,keep]<.72:continue
                # Both passages must support the same other question; protect any
                # coverage the donor alone provides across all questions.
                if not any(k!=j and min(logits[k,i],logits[k,keep])>=0 for k in range(len(logits))):continue
                if any(logits[k,i]>=0 and max(logits[k,z] for z in chosen if z!=i)<0 for k in range(len(logits))):continue
                pairs.append((float(sim[i,keep]),six.index(i),i,keep))
        if not pairs:continue
        similarity,_,i,keep=max(pairs);chosen[chosen.index(i)]=new
        trace.append(dict(facet=j,drop=ids[i],duplicate_of=ids[keep],add=ids[new],similarity=similarity,before=float(best),after=float(logits[j,new])))
    return chosen,trace
