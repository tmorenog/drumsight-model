"""Shared box selection and orientation rules."""
import math

NAMES=['Kick','Snare','Rack tom','Floor tom','Hi-hat','Ride','Crash']
COLORS=['#b69bff','#ffca54','#44f3c3','#69adff','#ff8693','#ff9944','#be9bff']
VIEWS=['unknown','front','rear','overhead','side']
THRESHOLD=.60


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda d:(d[2]-d[0])*(d[3]-d[1])
    return inter/max(area(a)+area(b)-inter,1e-9)


def layout(candidates,view,lefty,mirror):
    """A bounded adjustment around a detected snare, never a fabricated box."""
    snare=next((box for score,c,box in candidates if c==1 and score>=.45),None)
    if snare is None or view not in ('front','rear'):
        return candidates
    sign=(-1 if view=='front' else 1)*(-1 if lefty!=mirror else 1)
    result=[]
    for score,c,box in candidates:
        if c in (3,4,5):
            distance=(box[0]+box[2]-snare[0]-snare[2])/2
            direction=sign*(-1 if c==4 else 1)
            score+=.065*math.tanh(distance*direction/.08)
        result.append((min(score,1.),c,box))
    return sorted(result,reverse=True)


def select(candidates,threshold=THRESHOLD):
    chosen=[]
    for score,c,box in candidates:
        if score<threshold:
            break
        if any(iou(box,b)>(.35 if c==k else .65) for _,k,b in chosen):
            continue
        chosen.append((score,c,box))
        if len(chosen)==12:
            break
    return chosen


def kit(result):
    output=[]
    counts={}
    for score,cls,box in result:
        counts[cls]=counts.get(cls,0)+1
        suffix=f' {counts[cls]}' if counts[cls]>1 else ''
        output.append(dict(name=NAMES[cls]+suffix,box=[round(v,6) for v in box],
                           color=COLORS[cls],score=round(score,4)))
    return output
